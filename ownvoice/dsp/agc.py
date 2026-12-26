"""Makeup gain and speech-gated slow AGC."""

from __future__ import annotations

import math

import numpy as np

from ownvoice.config import AgcConfig, MakeupConfig
from ownvoice.dsp.vad import SpeechActivityDetector


class MakeupGain:
    """Fixed makeup gain, optionally auto-calibrated from speech-active RMS."""

    def __init__(self, sr: int, config: MakeupConfig) -> None:
        self.sr = int(sr)
        self.config = config
        self.vad = SpeechActivityDetector(
            sr,
            margin_db=config.vad_margin_db,
            hysteresis_db=config.vad_hysteresis_db,
            noise_window_s=config.vad_noise_window_s,
            noise_percentile=config.vad_noise_percentile,
            absolute_threshold_dbfs=config.vad_absolute_threshold_dbfs,
        )
        self._smoothing_tau = max(0.0, config.smoothing_ms / 1000.0)
        self._calibration_samples = max(1, int(round(config.calibration_speech_s * sr)))
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.gain_db = float(self.config.gain_db)
        self.target_gain_db = float(self.config.gain_db)
        self.calibrated = not self.config.auto_calibrate
        self._speech_energy = 0.0
        self._speech_samples = 0

    def calibrate_from_signal(self, signal: np.ndarray, sr: int) -> bool:
        """Set the fixed makeup gain from a known speech signal (e.g. enrollment)."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return False
        vad = SpeechActivityDetector(
            sr,
            margin_db=self.config.vad_margin_db,
            hysteresis_db=self.config.vad_hysteresis_db,
            noise_window_s=self.config.vad_noise_window_s,
            noise_percentile=self.config.vad_noise_percentile,
            absolute_threshold_dbfs=self.config.vad_absolute_threshold_dbfs,
        )
        frame = max(1, int(round(sr * 0.01)))
        energy = 0.0
        samples = 0
        for start in range(0, x.size, frame):
            blk = x[start : start + frame]
            activity = vad.process(blk, sr)
            if activity.active:
                energy += float(np.sum(blk.astype(np.float64) ** 2))
                samples += blk.size
        if samples <= 0:
            return False
        rms_db = 10.0 * math.log10(energy / samples + 1e-20)
        target = self.config.target_speech_rms_dbfs - rms_db
        self.target_gain_db = max(
            self.config.min_gain_db, min(self.config.max_gain_db, target)
        )
        self.gain_db = self.target_gain_db
        self.calibrated = True
        return True

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        sr = self.sr if sr is None else int(sr)
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        activity = self.vad.process(x, sr)
        if self.config.auto_calibrate and not self.calibrated:
            if activity.active:
                self._speech_energy += float(np.sum(x.astype(np.float64) ** 2))
                self._speech_samples += x.size
                if self._speech_samples >= self._calibration_samples:
                    rms_db = 10.0 * math.log10(
                        self._speech_energy / self._speech_samples + 1e-20
                    )
                    target = self.config.target_speech_rms_dbfs - rms_db
                    self.target_gain_db = max(
                        self.config.min_gain_db,
                        min(self.config.max_gain_db, target),
                    )
                    self.calibrated = True
        if self._smoothing_tau <= 0.0:
            self.gain_db = self.target_gain_db
        else:
            dt = x.size / float(sr)
            alpha = math.exp(-dt / self._smoothing_tau)
            self.gain_db = self.target_gain_db + (self.gain_db - self.target_gain_db) * alpha
        gain = 10.0 ** (self.gain_db / 20.0)
        return (x * gain).astype(np.float32, copy=False)

    @property
    def gain_reduction_db(self) -> float:
        return 0.0


class SpeechGatedAGC:
    """Slow AGC that updates only on speech-active frames and freezes in pauses."""

    def __init__(self, sr: int, config: AgcConfig) -> None:
        self.sr = int(sr)
        self.config = config
        self.vad = SpeechActivityDetector(
            sr,
            margin_db=config.vad_margin_db,
            hysteresis_db=config.vad_hysteresis_db,
            noise_window_s=config.vad_noise_window_s,
            noise_percentile=config.vad_noise_percentile,
            absolute_threshold_dbfs=config.vad_absolute_threshold_dbfs,
        )
        self._window_tau = max(1e-3, config.window_ms / 1000.0)
        self._attack_tau = max(1e-3, config.attack_ms / 1000.0)
        self._release_tau = max(1e-3, config.release_ms / 1000.0)
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.gain_db = 0.0
        self._speech_power_ema: float | None = None

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        sr = self.sr if sr is None else int(sr)
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        activity = self.vad.process(x, sr)
        if activity.active:
            power = float(np.mean(x.astype(np.float64) ** 2))
            dt = x.size / float(sr)
            if self._speech_power_ema is None:
                self._speech_power_ema = power
            else:
                alpha = math.exp(-dt / self._window_tau)
                self._speech_power_ema = (
                    alpha * self._speech_power_ema + (1.0 - alpha) * power
                )
            speech_rms_db = 10.0 * math.log10(self._speech_power_ema + 1e-20)
            desired = self.config.target_speech_rms_dbfs - speech_rms_db
            desired = max(
                -self.config.max_correction_db,
                min(self.config.max_correction_db, desired),
            )
            tau = self._attack_tau if desired < self.gain_db else self._release_tau
            alpha = math.exp(-dt / tau)
            self.gain_db = desired + (self.gain_db - desired) * alpha
        gain = 10.0 ** (self.gain_db / 20.0)
        return (x * gain).astype(np.float32, copy=False)

    @property
    def gain_reduction_db(self) -> float:
        return -self.gain_db
