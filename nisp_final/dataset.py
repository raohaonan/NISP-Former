"""Data layout shared by preprocessing, training and inference."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np

FRAMES = 48
SPATIAL_SHAPE = (64, 80, 64)
FRAME_PRIOR_FILE = "frame_prior.npy"


def crop(array):
    shape = array.shape[-3:]
    if any(n < k for n, k in zip(shape, SPATIAL_SHAPE, strict=True)):
        raise ValueError(f"Cannot crop {shape} to {SPATIAL_SHAPE}")
    starts = [(n - k) // 2 for n, k in zip(shape, SPATIAL_SHAPE, strict=True)]
    slices = tuple(slice(i, i + n) for i, n in zip(starts, SPATIAL_SHAPE, strict=True))
    return array[(Ellipsis, *slices)]


class Dataset:
    def __init__(self, manifest, cache=None):
        self.cache = Path(cache) if cache else None
        self.manifest = json.loads(Path(manifest).read_text())
        self.labels = validate_manifest(self.manifest)

    def get_fold(self, number):
        fold = next((f for f in self.manifest["folds"] if f["fold"] == number), None)
        if fold is None:
            raise ValueError(f"Unknown fold {number}")
        return tuple(fold[key] for key in ("train", "validation", "test"))


def validate_manifest(manifest):
    subjects = manifest["subjects"]
    labels = {row["subject"]: row["label"] for row in subjects}
    if (len(labels) != len(subjects) or set(labels.values()) != {0, 1}
            or any(not s or s in {".", ".."} or "/" in s or "\\" in s for s in labels)):
        raise ValueError("Expected unique subject IDs and binary labels")
    folds = manifest["folds"]
    if sorted(fold["fold"] for fold in folds) != list(range(1, 6)):
        raise ValueError("Expected folds numbered 1 through 5")
    tested = set()
    for fold in folds:
        parts = [fold[key] for key in ("train", "validation", "test")]
        members = [s for part in parts for s in part]
        if len(members) != len(labels) or set(members) != set(labels):
            raise ValueError(f"Fold {fold['fold']} must partition the cohort without overlap")
        if any({labels[s] for s in part} != {0, 1} for part in parts):
            raise ValueError(f"Both classes must appear in every partition of fold {fold['fold']}")
        if tested.intersection(fold["test"]):
            raise ValueError("Test subjects cannot recur in another outer fold")
        tested.update(fold["test"])
    return labels


def load_subject(folder):
    folder = Path(folder)
    bold = crop(np.load(folder / "fmri.npy", mmap_mode="r")[:FRAMES])
    frame_prior = folder / FRAME_PRIOR_FILE
    if frame_prior.is_file():
        prior = np.load(frame_prior, mmap_mode="r")
    else:
        # Archived hrf.npy stores a temporally pooled gate. Read the original events.
        image = nib.load(folder / "event_prior.nii.gz")
        if len(image.shape) != 4 or image.shape[-1] < FRAMES:
            raise ValueError(f"Expected a 4D event prior with at least {FRAMES} frames in {folder}")
        prior = crop(np.asarray(image.dataobj[..., :FRAMES]).transpose(3, 2, 1, 0))
    if bold.shape != (FRAMES, *SPATIAL_SHAPE) or prior.shape != bold.shape:
        raise ValueError(f"Incomplete or misaligned BOLD and gate arrays in {folder}")
    return bold, prior
