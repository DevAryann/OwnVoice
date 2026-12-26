"""Bounded thread-safe ring buffer for mono float audio."""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    """Bounded mono ring buffer with non-blocking read/write and xrun counters."""

    def __init__(self, capacity_samples: int, dtype: np.dtype = np.float32) -> None:
        if capacity_samples < 1:
            raise ValueError("capacity_samples must be positive")
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=dtype)
        self._read = 0
        self._write = 0
        self._size = 0
        self._lock = threading.Lock()
        self.overruns = 0
        self.underruns = 0
        self.dropped_samples = 0
        self.underrun_samples = 0

    def available(self) -> int:
        with self._lock:
            return self._size

    def free(self) -> int:
        with self._lock:
            return self.capacity - self._size

    def write(self, samples: np.ndarray, drop_oldest: bool = False) -> int:
        """Write samples; returns the number of samples actually written."""
        samples = np.asarray(samples, dtype=self._buf.dtype).reshape(-1)
        original_n = samples.size
        if original_n == 0:
            return 0
        with self._lock:
            dropped = 0
            if original_n > self.capacity:
                dropped += original_n - self.capacity
                if drop_oldest:
                    samples = samples[-self.capacity :]
                else:
                    samples = samples[: self.capacity]
            n = samples.size
            free = self.capacity - self._size
            if n > free:
                need = n - free
                if drop_oldest:
                    # Discard the oldest `need` samples from the ring.
                    self._read = (self._read + need) % self.capacity
                    self._size -= need
                    dropped += need
                else:
                    # Keep the oldest data and drop the newest samples.
                    samples = samples[:free]
                    n = free
                    dropped += need
            if n == 0:
                self.overruns += 1
                self.dropped_samples += dropped
                return 0
            first = min(n, self.capacity - self._write)
            self._buf[self._write : self._write + first] = samples[:first]
            if first < n:
                self._buf[: n - first] = samples[first:]
            self._write = (self._write + n) % self.capacity
            self._size += n
            if dropped > 0:
                self.overruns += 1
                self.dropped_samples += dropped
            return n

    def read_into(self, out: np.ndarray) -> int:
        """Fill `out` with available samples; returns the number of samples read."""
        out = np.asarray(out)
        n_req = out.size
        if n_req == 0:
            return 0
        with self._lock:
            n = min(n_req, self._size)
            if n > 0:
                first = min(n, self.capacity - self._read)
                out[:first] = self._buf[self._read : self._read + first]
                if first < n:
                    out[first:n] = self._buf[: n - first]
                self._read = (self._read + n) % self.capacity
                self._size -= n
            if n < n_req:
                self.underruns += 1
                self.underrun_samples += n_req - n
            return n

    def read_available(self, max_samples: int) -> np.ndarray:
        with self._lock:
            n = min(int(max_samples), self._size)
            if n <= 0:
                return np.zeros(0, dtype=self._buf.dtype)
            out = np.empty(n, dtype=self._buf.dtype)
            first = min(n, self.capacity - self._read)
            out[:first] = self._buf[self._read : self._read + first]
            if first < n:
                out[first:] = self._buf[: n - first]
            self._read = (self._read + n) % self.capacity
            self._size -= n
            return out

    def clear(self) -> None:
        with self._lock:
            self._read = 0
            self._write = 0
            self._size = 0

    def reset_counters(self) -> None:
        with self._lock:
            self.overruns = 0
            self.underruns = 0
            self.dropped_samples = 0
            self.underrun_samples = 0
