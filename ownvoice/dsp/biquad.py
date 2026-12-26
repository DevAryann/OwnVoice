"""Biquad filters and RBJ cookbook coefficient helpers."""

from __future__ import annotations

import math

import numpy as np


def _normalize(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> tuple[float, float, float, float, float]:
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def highpass_coeffs(sr: int, cutoff_hz: float, q: float = 0.70710678) -> tuple[float, float, float, float, float]:
    w0 = 2.0 * math.pi * cutoff_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = (1.0 + cos_w0) / 2.0
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return _normalize(b0, b1, b2, a0, a1, a2)


def peaking_coeffs(sr: int, freq_hz: float, gain_db: float, q: float = 1.0) -> tuple[float, float, float, float, float]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return _normalize(b0, b1, b2, a0, a1, a2)


def low_shelf_coeffs(sr: int, freq_hz: float, gain_db: float, slope: float = 1.0) -> tuple[float, float, float, float, float]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    sqrt_a = math.sqrt(a)
    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
    a2 = (a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha
    return _normalize(b0, b1, b2, a0, a1, a2)


def high_shelf_coeffs(sr: int, freq_hz: float, gain_db: float, slope: float = 1.0) -> tuple[float, float, float, float, float]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    sqrt_a = math.sqrt(a)
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha
    return _normalize(b0, b1, b2, a0, a1, a2)


def magnitude_response(
    coeffs: tuple[float, float, float, float, float],
    sr: int,
    freqs: np.ndarray,
) -> np.ndarray:
    """Magnitude response |H(e^{jw})| for a biquad at the given frequencies."""
    b0, b1, b2, a1, a2 = coeffs
    freqs = np.asarray(freqs, dtype=np.float64)
    z = np.exp(-1j * 2.0 * np.pi * freqs / sr)
    num = b0 + b1 * z + b2 * z * z
    den = 1.0 + a1 * z + a2 * z * z
    return np.abs(num / den)


class Biquad:
    """Transposed direct-form II biquad with streaming state."""

    def __init__(self, coeffs: tuple[float, float, float, float, float]) -> None:
        self.b0, self.b1, self.b2, self.a1, self.a2 = coeffs
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        y = np.empty_like(x)
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        z1, z2 = self.z1, self.z2
        for i in range(x.size):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        self.z1, self.z2 = z1, z2
        return y


class HighPassFilter:
    def __init__(self, sr: int, cutoff_hz: float, q: float = 0.70710678) -> None:
        self.sr = int(sr)
        self.cutoff_hz = float(cutoff_hz)
        self.q = float(q)
        self._biquad = Biquad(highpass_coeffs(self.sr, self.cutoff_hz, self.q))

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        return self._biquad.process(block)

    def reset(self) -> None:
        self._biquad.reset()


class PeakingEQ:
    def __init__(self, sr: int, freq_hz: float, gain_db: float, q: float = 1.0) -> None:
        self.sr = int(sr)
        self.freq_hz = float(freq_hz)
        self.gain_db = float(gain_db)
        self.q = float(q)
        self._biquad = Biquad(peaking_coeffs(self.sr, self.freq_hz, self.gain_db, self.q))

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        return self._biquad.process(block)

    def reset(self) -> None:
        self._biquad.reset()


class LowShelf:
    def __init__(self, sr: int, freq_hz: float, gain_db: float, slope: float = 1.0) -> None:
        self.sr = int(sr)
        self.freq_hz = float(freq_hz)
        self.gain_db = float(gain_db)
        self.slope = float(slope)
        self._biquad = Biquad(low_shelf_coeffs(self.sr, self.freq_hz, self.gain_db, self.slope))

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        return self._biquad.process(block)

    def reset(self) -> None:
        self._biquad.reset()


class HighShelf:
    def __init__(self, sr: int, freq_hz: float, gain_db: float, slope: float = 1.0) -> None:
        self.sr = int(sr)
        self.freq_hz = float(freq_hz)
        self.gain_db = float(gain_db)
        self.slope = float(slope)
        self._biquad = Biquad(high_shelf_coeffs(self.sr, self.freq_hz, self.gain_db, self.slope))

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        return self._biquad.process(block)

    def reset(self) -> None:
        self._biquad.reset()
