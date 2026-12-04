"""rsHRF peak detection, HRF fitting, and Wiener deconvolution."""

from pathlib import Path
import sys
from types import ModuleType

import numpy as np
from scipy import signal, stats

FRAMES = 48
ROOT = Path(__file__).resolve().parents[1]

def rshrf_modules():
    # Load the checked-in computational modules without the optional BIDS CLI.
    if "rsHRF" not in sys.modules:
        package = ModuleType("rsHRF")
        package.__path__ = [str(ROOT / "rsHRF-master/rsHRF")]
        sys.modules["rsHRF"] = package


def iterative_wiener_batch(y, h):
    """Apply the spectral updates and selection rule of the checked-in rsHRF."""
    from pywt import wavedec
    from rsHRF.processing.knee import knee_pt

    frames = y.shape[0]
    iterations = 1000
    H = np.fft.fft(h, n=frames, axis=0)
    Y = np.fft.fft(y, axis=0)
    noise_sd = np.median(np.abs(wavedec(np.abs(y), "db2", level=1, axis=0)[-1]), axis=0) / 0.6745
    noise = frames * noise_sd**2
    transfer_power = np.abs(H)**2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        signal_power = ((np.sum((y - y.mean(axis=0))**2, axis=0) - (frames - 1) * noise_sd**2)
                        / np.abs(h).sum(axis=0)**2)
        weighted_signal = H.conj() * Y
        power = np.abs(weighted_signal / (transfer_power + frames * noise / signal_power))**2
        squared_change = np.zeros_like(power)
        # The reference selects an iteration by an index bounded by the number of frequencies.
        history = np.empty((frames + 1, *power.shape))
        history[0] = power
        for iteration in range(1, iterations + 1):
            denominator = transfer_power * power + noise
            updated = power * noise / denominator + np.abs(weighted_signal * power / denominator)**2
            squared_change += (updated - power)**2
            power = updated
            if iteration <= frames:
                history[iteration] = power
        positions = np.ones(y.shape[1], dtype=int)
        for column in np.flatnonzero(np.isfinite(squared_change).all(axis=0)):
            _, knee = knee_pt(squared_change[:, column] / iterations)
            positions[column] = knee + 1
        selected = history[positions, :, np.arange(y.shape[1])].T
        return np.fft.ifft(weighted_signal * selected / (transfer_power * selected + noise), axis=0).real


def hrf_parameters(tr_seconds):
    if not np.isfinite(tr_seconds) or not 0 < tr_seconds < 1 / (2 * 0.08):
        raise ValueError("TR must be positive and have a Nyquist frequency above 0.08 Hz")
    bins_per_tr = 4
    dt = tr_seconds / bins_per_tr
    # Search microtime samples within the 4–8 s delay range, including endpoints.
    first = int(np.ceil(np.nextafter(4 / dt, -np.inf)))
    last = int(np.floor(np.nextafter(8 / dt, np.inf)))
    return {"estimation": "canon2dd", "TD_DD": 1, "order": 3, "TR": tr_seconds,
            "T": bins_per_tr, "T0": 1, "dt": dt, "AR_lag": 1, "len": 24,
            "thr": 1, "localK": 1, "lag": np.arange(first, last + 1),
            "temporal_mask": []}


def fit_voxel_block(bold, fast=False, tr_seconds=2.0):
    rshrf_modules()
    from rsHRF.basis_functions.basis_functions import get_basis_function
    from rsHRF.processing.rest_filter import rest_IdealFilter
    from rsHRF.utils.hrf_estimation import estimate_hrf

    params = hrf_parameters(tr_seconds)
    standardized = stats.zscore(bold, axis=0, ddof=1)
    filtered = rest_IdealFilter(standardized.copy(), params["TR"], (0.01, 0.08))
    basis = get_basis_function(filtered.shape, params)
    if fast:
        from .hrf_fit import fit_delays

        z = stats.zscore(np.nan_to_num(filtered), axis=0, ddof=1)
        full_peaks = np.zeros(filtered.shape, dtype=bool)
        full_peaks[1:-1] = (z[1:-1] > 1) & (z[1:-1] > z[:-2]) & (z[1:-1] > z[2:])
        fitted, fallback = fit_delays(np.ascontiguousarray(filtered.T), np.ascontiguousarray(full_peaks.T),
                                     basis, params["lag"], params["T"])
        for column in np.flatnonzero(fallback):
            beta, _ = estimate_hrf(filtered, column, params, bold.shape[0], basis)
            fitted[:, column] = beta[:basis.shape[1]]
        peaks = full_peaks[:FRAMES]
        columns = np.flatnonzero(full_peaks.any(axis=0))
        fitted = fitted[:, columns]
    else:
        peaks = np.zeros((FRAMES, bold.shape[1]), dtype=bool)
        fitted = np.zeros((basis.shape[1], bold.shape[1]))
        columns = []
        for column in range(bold.shape[1]):
            beta, indices = estimate_hrf(filtered, column, params, bold.shape[0], basis)
            peaks[indices[indices < FRAMES], column] = True
            if indices.size:
                fitted[:, column] = beta[:basis.shape[1]]
                columns.append(column)
        columns = np.asarray(columns, dtype=int)
        fitted = fitted[:, columns]
    if not columns.size:
        return peaks, filtered[:, :0], filtered[:, :0], np.empty(0, dtype=int)
    sampled_hrf = signal.resample_poly(basis @ fitted, 1, params["T"], axis=0)
    valid_hrf = np.isfinite(sampled_hrf).all(axis=0) & (np.linalg.norm(sampled_hrf, axis=0) > 1e-10)
    columns = columns[valid_hrf]
    return peaks, filtered[:, columns], sampled_hrf[:, valid_hrf], columns


def threshold_deconvolved(recovered, output_frames=FRAMES):
    sd = recovered.std(axis=0, ddof=1)
    valid = np.isfinite(recovered).all(axis=0) & (sd > 1e-8)
    valid_series = recovered[:, valid]
    normalized = (valid_series[:output_frames] - valid_series.mean(axis=0)) / (sd[valid] + 1e-8)
    return normalized >= 1, valid
