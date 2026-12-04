"""CUDA backend for the rsHRF iterative Wiener spectral updates."""

import numpy as np
from numba import njit
from pywt import wavedec


@njit(cache=True)
def knees(scores):
    frames, columns = scores.shape
    result = np.ones(columns, dtype=np.int64)
    for j in range(columns):
        y = scores[:, j]
        if not np.isfinite(y).all():
            continue
        prefix_y = np.cumsum(y)
        prefix_xy = np.cumsum(np.arange(1, frames + 1) * y)
        suffix_y = np.cumsum(y[::-1])[::-1]
        suffix_xy = np.cumsum((np.arange(1, frames + 1) * y)[::-1])[::-1]
        best_error = np.inf
        best = 0
        for split in range(1, frames - 1):
            left_n = split + 1
            right_n = frames - split
            left_x = (1 + left_n) / 2
            right_x = (split + 1 + frames) / 2
            left_scale = left_n * (left_n**2 - 1) / 12
            right_scale = right_n * (right_n**2 - 1) / 12
            left_m = (prefix_xy[split] - left_x * prefix_y[split]) / left_scale
            right_m = (suffix_xy[split] - right_x * suffix_y[split]) / right_scale
            error = 0.
            for i in range(left_n):
                error += abs(left_m * (i + 1 - left_x) + prefix_y[split] / left_n - y[i])
            for i in range(split, frames):
                error += abs(right_m * (i + 1 - right_x) + suffix_y[split] / right_n - y[i])
            if error < best_error:
                best_error = error
                best = split
        minimum = np.argmin(y)
        spread = y.max() - y[minimum]
        if spread > 0. and abs(y[best] - y[minimum]) / spread > .5:
            best = minimum
        result[j] = best + 1
    return result


def make_update_kernel(cp):
    return cp.RawKernel(r'''
    extern "C" __global__ void update(
        const double* phh, const double* signal_norm, const double* noise, const double* initial,
        const int cols, const int frames, double* changes, double* history) {
      int index = blockIdx.x * blockDim.x + threadIdx.x;
      int size = cols * frames;
      if (index >= size) return;
      double n = noise[index % cols];
      double h = phh[index];
      double s = signal_norm[index];
      double p = initial[index];
      double d = 0;
      history[index] = p;
      for (int i = 1; i <= 1000; ++i) {
        double denominator = h * p + n;
        double ratio = p / denominator;
        double updated = p * n / denominator + s * ratio * ratio;
        double difference = updated - p;
        d += difference * difference;
        p = updated;
        if (i <= frames) history[i * size + index] = p;
      }
      changes[index] = d / 1000;
    }
    ''', 'update', options=('--fmad=false',))


class WienerCUDA:
    def __init__(self):
        import cupy as cp

        self.cp = cp
        self.update = make_update_kernel(cp)

    def __call__(self, y, h):
        cp = self.cp
        frames, cols = y.shape
        H = cp.fft.fft(cp.asarray(h), n=frames, axis=0)
        Y = cp.fft.fft(cp.asarray(y), axis=0)
        noise_sd = np.median(np.abs(wavedec(np.abs(y), 'db2', level=1, axis=0)[-1]), axis=0) / .6745
        noise = cp.asarray(frames * noise_sd**2)
        signal_power = cp.asarray((np.sum((y - y.mean(axis=0))**2, axis=0) - (frames - 1) * noise_sd**2)
                                  / np.abs(h).sum(axis=0)**2)
        phh = cp.ascontiguousarray(cp.abs(H)**2)
        weighted_signal = H.conj()*Y
        strength = cp.ascontiguousarray(cp.abs(weighted_signal)**2)
        power = cp.ascontiguousarray(cp.abs(weighted_signal / (phh + frames * noise / signal_power))**2)
        changes = cp.empty((frames, cols), dtype=cp.float64)
        history = cp.empty((frames + 1, frames, cols), dtype=cp.float64)
        blocks = (frames * cols + 127) // 128
        self.update((blocks,), (128,), (phh, strength, noise, power, np.int32(cols), np.int32(frames), changes, history))
        positions = cp.asarray(knees(changes.get()))
        selected = history[positions, :, cp.arange(cols)].T
        return cp.fft.ifft(weighted_signal * selected / (phh * selected + noise), axis=0).real.get()
