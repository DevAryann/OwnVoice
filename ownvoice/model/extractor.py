"""Extractor interface and VoxLock implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

SR = 16000


class Extractor(Protocol):
    def start(self, enrollment: np.ndarray) -> None: ...
    def push(self, samples_16k: np.ndarray) -> np.ndarray: ...
    def flush(self) -> np.ndarray: ...
    def reset(self) -> None: ...


def load_enrollment(path: Path | str, min_seconds: float = 3.0) -> np.ndarray:
    """Load an enrollment WAV as 16 kHz mono float32 and validate its length."""
    import voxlock

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Enrollment file not found: {path}")
    sample = np.asarray(voxlock.load_audio(str(path)), dtype=np.float32).reshape(-1)
    if sample.size < int(round(min_seconds * SR)):
        raise ValueError(
            f"Enrollment sample must be at least {min_seconds:g} seconds; "
            f"got {sample.size / SR:.2f} s."
        )
    return sample


class VoxLockExtractor:
    """Streaming VoxLock extractor preserving the package's STFT/LSTM semantics."""

    def __init__(self, precision: str = "int8", threads: int = 3) -> None:
        self.precision = precision
        self.threads = int(threads)
        self._model = None
        self._stream = None
        self._enrollment: np.ndarray | None = None

    def load(self) -> None:
        if self._model is None:
            import voxlock

            self._model = voxlock.VoxLock(precision=self.precision, threads=self.threads)

    def start(self, enrollment: np.ndarray) -> None:
        self.load()
        self._enrollment = np.asarray(enrollment, dtype=np.float32).reshape(-1)
        assert self._model is not None
        self._stream = self._model.stream(self._enrollment)

    def push(self, samples_16k: np.ndarray) -> np.ndarray:
        if self._stream is None:
            raise RuntimeError("Extractor has not been started.")
        x = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        y = self._stream.push(x)
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def flush(self) -> np.ndarray:
        if self._stream is None:
            return np.zeros(0, dtype=np.float32)
        y = self._stream.flush()
        return np.asarray(y, dtype=np.float32).reshape(-1)

    def reset(self) -> None:
        if self._enrollment is None:
            raise RuntimeError("Extractor has no enrollment to reset with.")
        self.start(self._enrollment)

    def warmup(self, duration_ms: float, block_samples: int = 640) -> None:
        """Prime STFT/LSTM state and fixed delay with silence; output is discarded."""
        if self._stream is None:
            raise RuntimeError("Extractor has not been started.")
        n_samples = int(round(SR * max(0.0, duration_ms) / 1000.0))
        zeros = np.zeros(block_samples, dtype=np.float32)
        remaining = n_samples
        while remaining > 0:
            n = min(block_samples, remaining)
            self.push(zeros[:n])
            remaining -= n
