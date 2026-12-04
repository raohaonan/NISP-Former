"""Generate native binary priors from preprocessed NIfTI scans."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
import multiprocessing
from pathlib import Path
import time

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

from .dataset import Dataset, FRAME_PRIOR_FILE, FRAMES, crop
from .hrf import (fit_voxel_block, hrf_parameters, iterative_wiener_batch, rshrf_modules,
                  threshold_deconvolved)


def scan_timing(scan, image, override):
    time_unit = image.header.get_xyzt_units()[1]
    scale = {"sec": 1, "msec": 1e-3, "usec": 1e-6}.get(time_unit)
    header_tr = float(image.header.get_zooms()[3]) * scale if scale is not None else None
    sidecar = scan.with_name(scan.name.removesuffix(".gz").removesuffix(".nii") + ".json")
    metadata = scan.parent.parent / "acquisition.json" if scan.parent.name == "native" else None
    if override is not None:
        tr_seconds, source = override, "command-line --tr"
    elif sidecar.is_file() and "RepetitionTime" in (scan_meta := json.loads(sidecar.read_text())):
        tr_seconds, source = float(scan_meta["RepetitionTime"]), "BIDS RepetitionTime"
    elif metadata is not None and metadata.is_file():
        acquisition = json.loads(metadata.read_text())
        tr_seconds, source = float(acquisition["tr_seconds"]), acquisition["source"]
    elif header_tr is not None:
        tr_seconds, source = header_tr, "NIfTI header"
    else:
        raise ValueError(f"{scan} has no time unit in its NIfTI header. Specify --tr in seconds.")
    params = hrf_parameters(tr_seconds)
    return {"processing_tr_seconds": tr_seconds, "input_header_tr_seconds": header_tr,
            "tr_source": source, "microtime_seconds": params["dt"],
            "delay_bins": params["lag"].tolist()}


def deconvolve(volume, mask, pool, wiener, block_size, tr_seconds):
    frames, *shape = volume.shape
    flat = volume.reshape(frames, -1)
    indices = np.flatnonzero(mask.ravel())
    series = flat[:, indices].astype(np.float64)
    valid = np.isfinite(series).all(axis=0) & (series.std(axis=0, ddof=1) > 1e-8)
    indices, series = indices[valid], series[:, valid]
    events = np.zeros((frames, flat.shape[1]), dtype=np.uint8)
    valid_count = 0
    for start in range(0, len(indices), block_size):
        stop = min(start + block_size, len(indices))
        starts = list(range(start, stop, 512))
        requests = (series[:, i:min(i + 512, stop)] for i in starts)
        results = pool.map(fit_voxel_block, requests, repeat(True), repeat(tr_seconds))
        fitted = [(filtered, hrf, indices[i + cols]) for i, (_, filtered, hrf, cols)
                  in zip(starts, results, strict=True) if len(cols)]
        if not fitted:
            continue
        y, h, columns = zip(*fitted)
        signal = wiener(np.concatenate(y, axis=1), np.concatenate(h, axis=1))
        binary, keep = threshold_deconvolved(signal, frames)
        events[:, np.concatenate(columns)[keep]] = binary
        valid_count += int(keep.sum())
    if not valid_count:
        raise ValueError("No valid Wiener-deconvolved series inside the brain mask")
    return events.reshape((frames, *shape)), valid_count


def prepare_scan(scan, mask, folder, pool, wiener, block_size, tr_override):
    start = time.perf_counter()
    scan = Path(scan)
    image = nib.load(scan)
    if len(image.shape) != 4 or image.shape[-1] < FRAMES:
        raise ValueError(f"Expected a preprocessed 4D NIfTI with at least {FRAMES} frames")
    timing = scan_timing(scan, image, tr_override)
    tr_seconds = timing["processing_tr_seconds"]
    volume = image.get_fdata(dtype=np.float32).transpose(3, 2, 1, 0)
    mask_on_grid = resample_from_to(mask, (image.shape[:3], image.affine), order=0)
    brain = mask_on_grid.get_fdata().transpose(2, 1, 0) > 0
    # Check the model crop before starting full-volume HRF generation.
    inputs = crop(volume[:FRAMES])
    events, valid = deconvolve(volume, brain, pool, wiener, block_size, tr_seconds)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    output = nib.Nifti1Image(events.transpose(3, 2, 1, 0), image.affine, header)
    output.set_qform(image.get_qform(), code=int(image.header["qform_code"]))
    output.set_sform(image.get_sform(), code=int(image.header["sform_code"]))
    output.header.set_xyzt_units(t="sec")
    output.header.set_zooms((*output.header.get_zooms()[:3], tr_seconds))
    output.header.set_slope_inter(1, 0)
    folder.mkdir(parents=True, exist_ok=True)
    nib.save(output, folder / "event_prior.nii.gz")
    np.save(folder / "fmri.npy", inputs)
    np.save(folder / FRAME_PRIOR_FILE, crop(events[:FRAMES]))
    return {"scan": str(scan), "shape": list(image.shape), "valid_wiener_voxels": valid,
            **timing, "model_frames": FRAMES, "seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scan", type=Path)
    source.add_argument("--native-dir", type=Path, help="Directory of preprocessed <subject>.nii.gz files")
    parser.add_argument("--manifest", type=Path, help="Release split manifest required with --native-dir")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path, help="MNI152 2 mm template brain mask")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tr", type=float, help="Override the time between input frames, in seconds")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--block-size", type=int)
    args = parser.parse_args()
    if bool(args.native_dir) != bool(args.manifest):
        parser.error("--native-dir and --manifest must be specified together")
    args.output.mkdir(parents=True, exist_ok=True)
    mask = nib.load(args.mask)
    rshrf_modules()
    if args.backend == "gpu":
        from .wiener_cuda import WienerCUDA

        wiener = WienerCUDA()
    else:
        wiener = iterative_wiener_batch
    size = args.block_size if args.block_size is not None else (8192 if args.backend == "gpu" else 256)
    if size < 1 or args.workers < 1:
        parser.error("Worker and block sizes must be positive")
    if args.native_dir:
        data = Dataset(args.manifest)
        scans = [(args.native_dir / f"{sid}.nii.gz", args.output / "subjects" / sid)
                 for sid in data.labels]
    else:
        scans = [(args.scan, args.output)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for scan, folder in scans:
            record = prepare_scan(scan, mask, folder, pool, wiener, size, args.tr)
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
