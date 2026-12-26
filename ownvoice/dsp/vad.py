"""Lightweight speech-activity detector for AGC/makeup gating."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SpeechActivity:
    active: bool
    frame_db: float
    noise_floor_db: float
    threshold_db: float


class SpeechActivityDetector:
    """Frame-RMS speech detector with adaptive non-speech noise floor and hysteresis."""

    def __init__(
        self,
        sr: int,
        margin_db: float = 10.0,
        hysteresis_db: float = 3.0,
        frame_ms: float = 10.0,
        noise_window_s: float = 5.0,
        noise_percentile: float = 5.0,
        absolute_threshold_dbfs: float = -55.0,
        initial_noise_floor_db: float = -80.0,
    ) -> None:
        self.sr = int(sr)
        self.margin_db = float(margin_db)
        self.hysteresis_db = float(hysteresis_db)
        self.frame_samples = max(1, int(round(self.sr * frame_ms / 1000.0)))
        self.noise_window_s = float(noise_window_s)
        self.noise_percentile = float(noise_percentile)
        self.absolute_threshold_dbfs = float(absolute_threshold_dbfs)
        self.initial_noise_floor_db = float(initial_noise_floor_db)
        self._history_len = max(1, int(round(self.noise_window_s * 1000.0 / frame_ms)))
        self._history: deque[float] = deque(maxlen=self._history_len)
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self.noise_floor_db = self.initial_noise_floor_db
        self.active = False

    def process(self, block: np.ndarray, sr: int | None = None) -> SpeechActivity:
        sr = self.sr if sr is None else int(sr)
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            threshold = max(
                self.absolute_threshold_dbfs, self.noise_floor_db + self.margin_db
            )
            return SpeechActivity(
                active=self.active,
                frame_db=self.noise_floor_db,
                noise_floor_db=self.noise_floor_db,
                threshold_db=threshold,
            )
        if x.size <= self.frame_samples:
            frames = [x]
        else:
            frames = [x[i : i + self.frame_samples] for i in range(0, x.size, self.frame_samples)]
        any_active = False
        last_db = self.noise_floor_db
        last_threshold = max(
            self.absolute_threshold_dbfs, self.noise_floor_db + self.margin_db
        )
        for frame in frames:
            if frame.size == 0:
                continue
            power = float(np.mean(frame.astype(np.float64) ** 2))
            db = 10.0 * math.log10(power + 1e-20)
            threshold = max(
                self.absolute_threshold_dbfs, self.noise_floor_db + self.margin_db
            )
            if not self.active and db > threshold + self.hysteresis_db / 2.0:
                self.active = True
            elif self.active and db < threshold - self.hysteresis_db / 2.0:
                self.active = False
            # Only non-speech frames inform the residual noise floor.
            if not self.active and db > -90.0:
                self._history.append(db)
                if self._history:
                    self.noise_floor_db = float(
                        np.percentile(self._history, self.noise_percentile)
                    )
            any_active = any_active or self.active
            last_db = db
            last_threshold = threshold
        return SpeechActivity(
            active=any_active,
            frame_db=last_db,
            noise_floor_db=self.noise_floor_db,
            threshold_db=last_threshold,
        )
