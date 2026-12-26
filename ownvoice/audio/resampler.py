"""Streaming resamplers: fixed-ratio windowed-sinc and variable-ratio drift correction."""

from __future__ import annotations

import numpy as np


class StreamingResampler:
    """Fixed-ratio streaming resampler backed by voxlock's windowed-sinc bank."""

    def __init__(self, src_sr: int, dst_sr: int) -> None:
        from voxlock.resample import Resampler

        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr)
        self._resampler = Resampler(self.src_sr, self.dst_sr)
        self.half = int(self._resampler.half)

    def push(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._resampler.push(np.asarray(x, np.float32)), dtype=np.float32).reshape(-1)

    def flush(self) -> np.ndarray:
        return np.asarray(self._resampler.flush(), dtype=np.float32).reshape(-1)

    def reset(self) -> None:
        from voxlock.resample import Resampler

        self._resampler = Resampler(self.src_sr, self.dst_sr)


class FractionalResampler:
    """Variable-ratio streaming resampler using Catmull-Rom cubic interpolation.

    `ratio` is output samples per input sample. A ratio of 1.0 is an identity
    (after the one-sample history seed). The ratio is intended to stay close to
    1.0 (a few hundred to a couple thousand ppm) for clock-drift correction.
    """

    def __init__(self, initial_ratio: float = 1.0) -> None:
        self.initial_ratio = float(initial_ratio)
        self.reset()

    def reset(self) -> None:
        # One history sample before the first output position.
        self._buf = np.zeros(1, dtype=np.float32)
        self._pos = 1.0

    def push(self, x: np.ndarray, ratio: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size:
            self._buf = np.concatenate([self._buf, x])
        ratio = self.initial_ratio if ratio is None else float(ratio)
        if ratio <= 0:
            raise ValueError("ratio must be positive")
        step = 1.0 / ratio
        max_pos = len(self._buf) - 3
        if max_pos < self._pos:
            return np.zeros(0, dtype=np.float32)
        n_out = int(np.floor((max_pos - self._pos) / step)) + 1
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        positions = self._pos + np.arange(n_out, dtype=np.float64) * step
        idx = np.floor(positions).astype(np.int64)
        t = (positions - idx).astype(np.float32)
        y0 = self._buf[idx - 1]
        y1 = self._buf[idx]
        y2 = self._buf[idx + 1]
        y3 = self._buf[idx + 2]
        c0 = y1
        c1 = 0.5 * (y2 - y0)
        c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
        c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
        out = ((c3 * t + c2) * t + c1) * t + c0
        self._pos += n_out * step
        drop = int(np.floor(self._pos)) - 1
        if drop > 0:
            self._buf = self._buf[drop:]
            self._pos -= drop
        return out.astype(np.float32, copy=False)

    def flush(self, ratio: float | None = None) -> np.ndarray:
        """Flush the held-back tail as if silence followed."""
        out = self.push(np.zeros(4, dtype=np.float32), ratio=ratio)
        self.reset()
        return out
