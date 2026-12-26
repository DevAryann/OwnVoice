"""Downward expander (soft gate) with adaptive noise-floor threshold."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ownvoice.config import ExpanderConfig
from ownvoice.dsp.vad import SpeechActivityDetector


class DownwardExpander:
    """Soft downward expander; never hard-zeros (bounded max attenuation)."""

    def __init__(self, sr: int, config: ExpanderConfig) -> None:
        self.sr = int(sr)
        self.config = config
        self.frame_samples = max(1, int(round(sr * config.frame_ms / 1000.0)))
        self._history_len = max(
            1, int(round(config.noise_floor_window_s * 1000.0 / config.frame_ms))
        )
        self._history: deque[float] = deque(maxlen=self._history_len)
        self._attack_tau = max(1e-4, config.attack_ms / 1000.0)
        self._release_tau = max(1e-4, config.release_ms / 1000.0)
        self.vad = SpeechActivityDetector(
            sr,
            margin_db=config.vad_margin_db,
            hysteresis_db=config.vad_hysteresis_db,
            noise_window_s=config.vad_noise_window_s,
            noise_percentile=config.vad_noise_percentile,
            absolute_threshold_dbfs=config.vad_absolute_threshold_dbfs,
        )
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self.vad.reset()
        self.gated = False
        self.gain_db = 0.0
        self.noise_floor_db = -80.0

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        sr = self.sr if sr is None else int(sr)
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        if x.size <= self.frame_samples:
            frames = [x]
        else:
            frames = [x[i : i + self.frame_samples] for i in range(0, x.size, self.frame_samples)]
        out_frames: list[np.ndarray] = []
        for frame in frames:
            if frame.size == 0:
                continue
            power = float(np.mean(frame.astype(np.float64) ** 2))
            frame_db = 10.0 * math.log10(power + 1e-20)
            activity = self.vad.process(frame, sr)
            # Only non-speech frames inform the residual noise floor.
            if not activity.active and frame_db > -90.0:
                self._history.append(frame_db)
            if self._history:
                self.noise_floor_db = float(np.percentile(self._history, 10.0))
            else:
                self.noise_floor_db = -80.0
            if self.config.fixed_threshold_dbfs is not None:
                threshold = float(self.config.fixed_threshold_dbfs)
            else:
                threshold = self.noise_floor_db + self.config.threshold_above_floor_db
            open_threshold = threshold + self.config.hysteresis_db / 2.0
            close_threshold = threshold - self.config.hysteresis_db / 2.0
            if not self.gated and frame_db >= open_threshold:
                self.gated = True
            elif self.gated and frame_db <= close_threshold:
                self.gated = False
            if self.gated or frame_db >= threshold:
                target_gain_db = 0.0
            else:
                target_gain_db = max(
                    -self.config.max_attenuation_db,
                    (self.config.ratio - 1.0) * (frame_db - threshold),
                )
            dt = frame.size / float(sr)
            tau = self._attack_tau if target_gain_db < self.gain_db else self._release_tau
            alpha = math.exp(-dt / tau)
            self.gain_db = target_gain_db + (self.gain_db - target_gain_db) * alpha
            gain = 10.0 ** (self.gain_db / 20.0)
            out_frames.append((frame * gain).astype(np.float32, copy=False))
        if not out_frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out_frames)

    @property
    def gain_reduction_db(self) -> float:
        return -self.gain_db
