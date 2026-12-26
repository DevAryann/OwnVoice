"""Pipeline health state and fail-closed mute gate."""

from __future__ import annotations

import threading

import numpy as np


class PipelineHealth:
    """Thread-safe health flag shared by workers and the render callback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._healthy = True
        self._reason = "ok"

    def set_unhealthy(self, reason: str) -> None:
        with self._lock:
            if self._healthy:
                self._healthy = False
                self._reason = reason

    def set_healthy(self) -> None:
        with self._lock:
            self._healthy = True
            self._reason = "ok"

    def is_healthy(self) -> bool:
        with self._lock:
            return self._healthy

    def reason(self) -> str:
        with self._lock:
            return self._reason


class MuteGate:
    """Fade-in/fade-out gate; outputs silence when unhealthy or not ready."""

    def __init__(self, sr: int, fade_ms: float) -> None:
        self.sr = int(sr)
        self.fade_samples = max(1, int(round(self.sr * max(0.0, fade_ms) / 1000.0)))
        self.gain = 0.0

    def reset(self) -> None:
        self.gain = 0.0

    def process(self, mono: np.ndarray, healthy: bool) -> np.ndarray:
        mono = np.asarray(mono, dtype=np.float32).reshape(-1)
        target = 1.0 if healthy else 0.0
        if self.gain == target:
            if target == 0.0:
                return np.zeros_like(mono)
            return mono
        n = mono.size
        if n == 0:
            return mono
        step = 1.0 / self.fade_samples
        ramp = np.arange(1, n + 1, dtype=np.float32) * step
        if target > self.gain:
            gains = np.minimum(target, self.gain + ramp)
        else:
            gains = np.maximum(target, self.gain - ramp)
        self.gain = float(gains[-1])
        return (mono * gains).astype(np.float32, copy=False)
