from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ownvoice.audio.resampler import StreamingResampler
from ownvoice.audio.wav import read_wav_mono, write_wav_mono
from ownvoice.config import AppConfig
from ownvoice.pipeline.offline import run_offline, run_offline_file


def _make_enrollment(seconds: float = 3.0, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    am = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    x = (
        0.20 * np.sin(2 * np.pi * 220.0 * t)
        + 0.10 * np.sin(2 * np.pi * 440.0 * t)
        + 0.05 * np.sin(2 * np.pi * 880.0 * t)
    ) * am
    return (x / max(np.max(np.abs(x)), 1e-6) * 0.5).astype(np.float32)


def _make_test_48k(seconds: float = 2.0, sr: int = 48000) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    am = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    x = (
        0.20 * np.sin(2 * np.pi * 220.0 * t)
        + 0.10 * np.sin(2 * np.pi * 440.0 * t)
        + 0.05 * np.sin(2 * np.pi * 880.0 * t)
        + 0.01 * rng.standard_normal(t.size).astype(np.float32)
    ) * am
    return (x / max(np.max(np.abs(x)), 1e-6) * 0.5).astype(np.float32)


class GoldenParityTests(unittest.TestCase):
    def test_model_path_matches_direct_voxlock(self) -> None:
        import voxlock

        config = AppConfig()
        config.dsp.enabled = False  # golden parity is for the model path, before DSP
        enrollment = _make_enrollment()
        input_48k = _make_test_48k()
        result = run_offline(input_48k, enrollment, config)

        model = voxlock.VoxLock(
            precision=config.model.precision,
            threads=config.model.threads,
        )
        stream = model.stream(enrollment)
        ref_chunks: list[np.ndarray] = []
        x16 = result.input_16k
        bs = result.block_size_16k
        for i in range(0, x16.size, bs):
            ref_chunks.append(
                np.asarray(stream.push(x16[i : i + bs]), dtype=np.float32).reshape(-1)
            )
        ref_chunks.append(np.asarray(stream.flush(), dtype=np.float32).reshape(-1))
        y_ref = np.concatenate(ref_chunks)

        self.assertEqual(result.model_16k.size, y_ref.size)
        np.testing.assert_allclose(result.model_16k, y_ref, atol=1e-5, rtol=1e-4)

        # The 48 kHz output must match the same 16k->48k resampler applied to y_ref.
        up = StreamingResampler(16000, 48000)
        out_ref = np.concatenate([up.push(y_ref), up.flush()])
        self.assertEqual(result.output_48k.size, out_ref.size)
        np.testing.assert_allclose(result.output_48k, out_ref, atol=1e-5, rtol=1e-4)

        self.assertEqual(result.output_48k_aligned.size, input_48k.size)
        self.assertFalse(np.any(np.isnan(result.output_48k_aligned)))
        self.assertGreater(float(np.sqrt(np.mean(result.output_48k_aligned**2))), 1e-4)

    def test_offline_file_roundtrip(self) -> None:
        config = AppConfig()
        enrollment = _make_enrollment()
        input_48k = _make_test_48k(seconds=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_path = tmp_path / "in.wav"
            out_path = tmp_path / "out.wav"
            sample_path = tmp_path / "sample.wav"
            write_wav_mono(in_path, input_48k, 48000)
            write_wav_mono(sample_path, enrollment, 16000)
            result = run_offline_file(in_path, out_path, sample_path, config)
            self.assertTrue(out_path.exists())
            y, sr = read_wav_mono(out_path)
            self.assertEqual(sr, 48000)
            self.assertEqual(y.size, input_48k.size)
            self.assertEqual(result.output_48k_aligned.size, input_48k.size)


if __name__ == "__main__":
    unittest.main()
