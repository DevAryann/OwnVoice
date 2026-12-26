from __future__ import annotations

import math
import unittest

import numpy as np

from ownvoice.config import (
    AgcConfig,
    AppConfig,
    ExpanderConfig,
    LimiterConfig,
    MakeupConfig,
)
from ownvoice.dsp.agc import MakeupGain, SpeechGatedAGC
from ownvoice.dsp.biquad import (
    HighPassFilter,
    HighShelf,
    PeakingEQ,
    high_shelf_coeffs,
    highpass_coeffs,
    magnitude_response,
    peaking_coeffs,
)
from ownvoice.dsp.chain import build_dsp_chain
from ownvoice.dsp.expander import DownwardExpander
from ownvoice.dsp.limiter import LookaheadLimiter
from ownvoice.eval.metrics import peak_dbfs, rms_dbfs, speech_stats, true_peak_dbtp

SR = 48000


def _sine(freq: float, seconds: float, amplitude: float = 0.5, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _speech_like(
    seconds: float,
    level_dbfs: float = -30.0,
    noise_dbfs: float = -70.0,
    pauses: bool = True,
    sr: int = SR,
    seed: int = 0,
    modulate: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    carrier = (
        0.6 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 880.0 * t)
    )
    if modulate:
        carrier = carrier * (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.0 * t))
    carrier = carrier / max(float(np.sqrt(np.mean(carrier**2))), 1e-9)
    carrier *= 10.0 ** (level_dbfs / 20.0)
    if pauses:
        env = np.zeros(n, dtype=np.float32)
        period = int(0.75 * sr)
        on = int(0.5 * sr)
        for start in range(0, n, period):
            env[start : start + on] = 1.0
        carrier *= env
    noise = rng.standard_normal(n).astype(np.float32) * 10.0 ** (noise_dbfs / 20.0)
    return (carrier + noise).astype(np.float32)


def _process_blocks(processor, x: np.ndarray, block: int = 480, sr: int = SR) -> np.ndarray:
    chunks = []
    for start in range(0, x.size, block):
        chunks.append(processor.process(x[start : start + block], sr))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


class BiquadTests(unittest.TestCase):
    def test_frequency_responses(self) -> None:
        hp = highpass_coeffs(SR, 80.0)
        self.assertAlmostEqual(float(magnitude_response(hp, SR, np.array([80.0]))[0]), 0.7071, places=2)
        self.assertAlmostEqual(float(magnitude_response(hp, SR, np.array([1000.0]))[0]), 1.0, places=2)

        pk = peaking_coeffs(SR, 3200.0, 3.0, 0.9)
        self.assertAlmostEqual(
            float(magnitude_response(pk, SR, np.array([3200.0]))[0]),
            10.0 ** (3.0 / 20.0),
            places=2,
        )
        self.assertAlmostEqual(float(magnitude_response(pk, SR, np.array([100.0]))[0]), 1.0, places=2)

        hs = high_shelf_coeffs(SR, 6000.0, 1.0)
        self.assertAlmostEqual(
            float(magnitude_response(hs, SR, np.array([12000.0]))[0]),
            10.0 ** (1.0 / 20.0),
            places=2,
        )
        self.assertAlmostEqual(float(magnitude_response(hs, SR, np.array([100.0]))[0]), 1.0, places=2)

    def test_hpf_attenuates_low_frequency(self) -> None:
        low = _sine(30.0, 1.0, 0.5)
        high = _sine(1000.0, 1.0, 0.5)
        hpf = HighPassFilter(SR, 80.0)
        y_low = _process_blocks(hpf, low)
        hpf.reset()
        y_high = _process_blocks(hpf, high)
        # Skip startup transient.
        low_att = rms_dbfs(y_low[SR // 4 :]) - rms_dbfs(low[SR // 4 :])
        high_att = rms_dbfs(y_high[SR // 4 :]) - rms_dbfs(high[SR // 4 :])
        self.assertLess(low_att, -10.0)
        self.assertGreater(high_att, -1.0)

    def test_peaking_and_shelf_processors(self) -> None:
        x = _sine(3200.0, 0.5, 0.2)
        y = _process_blocks(PeakingEQ(SR, 3200.0, 3.0, 0.9), x)
        self.assertGreater(rms_dbfs(y[SR // 10 :]), rms_dbfs(x[SR // 10 :]) + 2.0)
        y2 = _process_blocks(HighShelf(SR, 6000.0, 1.0), _sine(12000.0, 0.5, 0.2))
        self.assertGreater(rms_dbfs(y2[SR // 10 :]), rms_dbfs(_sine(12000.0, 0.5, 0.2)[SR // 10 :]) + 0.5)


class MakeupAndAgcTests(unittest.TestCase):
    def test_makeup_gain_calibrates_to_target(self) -> None:
        cfg = MakeupConfig(
            auto_calibrate=True,
            target_speech_rms_dbfs=-20.0,
            min_gain_db=-6.0,
            max_gain_db=15.0,
            calibration_speech_s=0.5,
            smoothing_ms=0.0,
        )
        makeup = MakeupGain(SR, cfg)
        x = _speech_like(2.0, level_dbfs=-30.0, noise_dbfs=-80.0, pauses=False)
        y = _process_blocks(makeup, x)
        self.assertTrue(makeup.calibrated)
        self.assertAlmostEqual(makeup.gain_db, 10.0, delta=1.0)
        stats = speech_stats(y[SR // 2 :], SR)
        self.assertAlmostEqual(stats["speech_active_rms_dbfs"], -20.0, delta=2.0)

    def test_makeup_gain_calibrates_from_signal(self) -> None:
        cfg = MakeupConfig(
            auto_calibrate=True,
            target_speech_rms_dbfs=-20.0,
            min_gain_db=-6.0,
            max_gain_db=15.0,
            calibration_speech_s=2.0,
            smoothing_ms=0.0,
        )
        makeup = MakeupGain(SR, cfg)
        x = _speech_like(2.0, level_dbfs=-30.0, noise_dbfs=-80.0, pauses=False)
        self.assertTrue(makeup.calibrate_from_signal(x, SR))
        self.assertTrue(makeup.calibrated)
        self.assertAlmostEqual(makeup.gain_db, 10.0, delta=1.0)

    def test_agc_freezes_in_pauses_and_adjusts(self) -> None:
        cfg = AgcConfig(
            target_speech_rms_dbfs=-20.0,
            max_correction_db=6.0,
            attack_ms=50.0,
            release_ms=200.0,
            window_ms=200.0,
        )
        agc = SpeechGatedAGC(SR, cfg)
        loud = _speech_like(1.0, level_dbfs=-10.0, noise_dbfs=-80.0, pauses=False)
        silence = np.zeros(SR, dtype=np.float32)
        quiet = _speech_like(1.0, level_dbfs=-30.0, noise_dbfs=-80.0, pauses=False, seed=1)
        _process_blocks(agc, loud)
        gain_after_loud = agc.gain_db
        self.assertLess(gain_after_loud, -1.0)
        _process_blocks(agc, silence)
        self.assertAlmostEqual(agc.gain_db, gain_after_loud, places=6)
        _process_blocks(agc, quiet)
        self.assertGreater(agc.gain_db, gain_after_loud)
        self.assertLessEqual(agc.gain_db, cfg.max_correction_db + 1e-6)
        self.assertGreaterEqual(agc.gain_db, -cfg.max_correction_db - 1e-6)


class ExpanderTests(unittest.TestCase):
    def test_expander_attenuates_noise_and_opens_for_speech(self) -> None:
        cfg = ExpanderConfig(
            threshold_above_floor_db=8.0,
            ratio=2.0,
            attack_ms=5.0,
            release_ms=50.0,
            hysteresis_db=2.5,
            max_attenuation_db=15.0,
            noise_floor_window_s=1.0,
            frame_ms=10.0,
        )
        exp = DownwardExpander(SR, cfg)
        rng = np.random.default_rng(2)
        noise = (rng.standard_normal(SR).astype(np.float32) * 10.0 ** (-60.0 / 20.0))
        y_noise = _process_blocks(exp, noise)
        self.assertLess(exp.gain_db, -1.0)
        self.assertGreaterEqual(exp.gain_db, -cfg.max_attenuation_db - 1e-6)
        self.assertLess(rms_dbfs(y_noise[SR // 2 :]), rms_dbfs(noise[SR // 2 :]) - 1.0)

        speech = _sine(440.0, 1.0, 10.0 ** (-20.0 / 20.0) * math.sqrt(2.0))
        y_speech = _process_blocks(exp, speech)
        self.assertGreater(exp.gain_db, -1.0)
        self.assertAlmostEqual(
            rms_dbfs(y_speech[SR // 2 :]),
            rms_dbfs(speech[SR // 2 :]),
            delta=1.5,
        )


class LimiterTests(unittest.TestCase):
    def test_limiter_ceiling_and_true_peak(self) -> None:
        cfg = LimiterConfig(ceiling_dbtp=-1.5, lookahead_ms=3.0, release_ms=100.0)
        limiter = LookaheadLimiter(SR, cfg)
        x = _sine(1000.0, 0.5, 1.0)
        y = _process_blocks(limiter, x)
        self.assertFalse(np.any(np.isnan(y)))
        self.assertLessEqual(peak_dbfs(y), -1.5 + 0.05)
        self.assertLessEqual(true_peak_dbtp(y, SR), -1.0)
        self.assertGreater(limiter.gain_reduction_db, 0.5)


class DspChainTests(unittest.TestCase):
    def test_default_chain_level_and_ceiling(self) -> None:
        config = AppConfig()
        chain = build_dsp_chain(config.dsp, SR)
        self.assertGreater(len(chain.processors), 0)
        x = _speech_like(5.0, level_dbfs=-35.0, noise_dbfs=-75.0, pauses=False)
        y = _process_blocks(chain, x)
        self.assertEqual(y.size, x.size)
        self.assertFalse(np.any(np.isnan(y)))
        self.assertLessEqual(true_peak_dbtp(y, SR), -1.0)
        stats = speech_stats(y[2 * SR :], SR)
        self.assertAlmostEqual(stats["speech_active_rms_dbfs"], -20.0, delta=3.0)
        self.assertGreater(rms_dbfs(y), -60.0)

    def test_chain_level_stability_across_input_levels(self) -> None:
        config = AppConfig()
        config.dsp.makeup.calibration_speech_s = 1.0
        for level in (-40.0, -30.0, -20.0):
            chain = build_dsp_chain(config.dsp, SR)
            x = _speech_like(
                5.0,
                level_dbfs=level,
                noise_dbfs=-80.0,
                pauses=True,
                modulate=False,
            )
            y = _process_blocks(chain, x)
            stats = speech_stats(y[2 * SR :], SR)
            self.assertAlmostEqual(
                stats["speech_active_rms_dbfs"],
                -20.0,
                delta=3.0,
                msg=f"input level {level} dBFS",
            )
            self.assertLessEqual(true_peak_dbtp(y, SR), -1.0)

    def test_chain_can_be_disabled(self) -> None:
        config = AppConfig()
        config.dsp.enabled = False
        chain = build_dsp_chain(config.dsp, SR)
        self.assertEqual(chain.processors, [])
        x = _sine(440.0, 0.1, 0.2)
        y = chain.process(x, SR)
        np.testing.assert_array_equal(y, x)


if __name__ == "__main__":
    unittest.main()
