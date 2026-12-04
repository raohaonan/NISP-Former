"""Compiled AR(1) HRF fitting for the historical two-function rsHRF basis."""

import numpy as np
from numba import njit

from .wiener_cuda import knees


@njit(cache=True)
def regress(x, y, start, rho):
    """Fit two regressors and an intercept. Defer ill-conditioned fits to rsHRF QR."""
    n = len(y) - start
    sx = sz = sy = sxx = sxz = szz = sxy = szy = 0.
    previous_x = previous_z = previous_y = 0.
    if start:
        previous_x, previous_z = x[0]
        previous_y = y[0]
    for t in range(start, len(y)):
        v = x[t, 0] - rho * previous_x
        w = x[t, 1] - rho * previous_z
        a = y[t] - rho * previous_y
        sx += v
        sz += w
        sy += a
        sxx += v * v
        sxz += v * w
        szz += w * w
        sxy += v * a
        szy += w * a
        previous_x, previous_z = x[t]
        previous_y = y[t]
    xx = sxx - sx * sx / n
    xz = sxz - sx * sz / n
    zz = szz - sz * sz / n
    xy = sxy - sx * sy / n
    zy = szy - sz * sy / n
    det = xx * zz - xz * xz
    scale = max(xx, zz)
    if scale <= 1e-15 or det <= 1e-9 * scale * scale or abs(1 - rho) <= 1e-9:
        return 0., 0., 0., False
    b = (zz * xy - xz * zy) / det
    c = (xx * zy - xz * xy) / det
    intercept = (sy - b * sx - c * sz) / (n * (1 - rho))
    return b, c, intercept, True


@njit(cache=True)
def ar_fit(design, y):
    b, c, intercept, valid = regress(design, y, 0, 0.)
    if not valid:
        return 0., 0., 0., False
    n = len(y)
    tol = min(1e-6, max(abs(b), abs(c), abs(intercept)) / 1000.)
    start = 0
    residual = np.empty(n)
    for _ in range(20):
        for t in range(start, n):
            residual[t - start] = y[t] - design[t, 0] * b - design[t, 1] * c - intercept
        cross = energy = 0.
        for t in range(n - 2):
            cross += residual[t] * residual[t + 1]
            energy += residual[t] * residual[t]
        rho = cross / energy if energy > 0. else 0.
        bb, cc, ii, valid = regress(design, y, 1, rho)
        if not valid:
            return 0., 0., 0., False
        difference = max(abs(bb - b), abs(cc - c), abs(ii - intercept))
        b, c, intercept = bb, cc, ii
        start = 1
        if difference < tol:
            break
    for t in range(1, n):
        residual[t - 1] = y[t] - design[t, 0] * b - design[t, 1] * c - intercept
    variance = np.var(residual[:n - 1]) * (n - 1) / (n - 2)
    return variance, b, c, True


@njit(cache=True)
def fit_delays(series, peaks, basis, lags, microtime):
    width, frames = series.shape
    scores = np.zeros((len(lags), width))
    coefficients = np.zeros((width, len(lags), 2))
    fallback = np.zeros(width, dtype=np.bool_)
    design = np.empty((frames, 2))
    for v in range(width):
        if not peaks[v].any():
            continue
        for k, lag in enumerate(lags):
            design[:, :] = 0.
            for event in range(frames):
                onset = event * microtime - lag
                if not peaks[v, event] or onset < 0:
                    continue
                for t in range((onset + microtime - 1) // microtime, frames):
                    offset = t * microtime - onset
                    if offset >= len(basis):
                        break
                    design[t, 0] += basis[offset, 0]
                    design[t, 1] += basis[offset, 1]
            err, b, c, valid = ar_fit(design, series[v])
            if not valid or not np.isfinite(err):
                fallback[v] = True
                break
            scores[k, v] = err
            coefficients[v, k, 0] = b
            coefficients[v, k, 1] = c
    selection = np.minimum(knees(scores), len(lags) - 1)
    beta = np.empty((2, width))
    for v in range(width):
        beta[0, v], beta[1, v] = coefficients[v, selection[v]]
    return beta, fallback
