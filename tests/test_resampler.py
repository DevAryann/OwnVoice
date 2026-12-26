from __future__ import annotations

import unittest

import numpy as np

from ownvoice.audio.resampler import FractionalResampler, StreamingResampler
from ownvoice.audio.ring import RingBuffer


class StreamingResamplerTests(unittest.TestCase):
    def test_48k_16k_48k_roundtrip(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        x = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

        down = StreamingResampler(48000, 16000)
        x16 = np.concatenate([down.push(x), down.flush()])
        self.assertLessEqual(abs(x16.size - 16000), 16)

        up = StreamingResampler(16000, 48000)
        y = np.concatenate([up.push(x16), up.flush()])
        self.assertLessEqual(abs(y.size - 48000), 32)

        n = min(x.size, y.size)
        # Skip edges affected by filter startup/flush.
        a = x[2000 : n - 2000]
        b = y[2000 : n - 2000]
        corr = float(np.corrcoef(a, b)[0, 1])
        self.assertGreater(corr, 0.99)
        rms_ratio_db = 20.0 * np.log10(
            (np.sqrt(np.mean(b * b)) + 1e-12) / (np.sqrt(np.mean(a * a)) + 1e-12)
        )
        self.assertLess(abs(rms_ratio_db), 1.0)


class FractionalResamplerTests(unittest.TestCase):
    def test_ratio_one_is_identity(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal(4800).astype(np.float32) * 0.1
        r = FractionalResampler()
        y = np.concatenate([r.push(x[:2400], 1.0), r.push(x[2400:], 1.0), r.flush(1.0)])
        self.assertGreaterEqual(y.size, x.size)
        np.testing.assert_allclose(y[: x.size], x, atol=1e-5, rtol=1e-4)

    def test_ratio_above_one_produces_more_samples(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        x = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        r = FractionalResampler()
        y = np.concatenate([r.push(x, 1.001), r.flush(1.001)])
        self.assertFalse(np.any(np.isnan(y)))
        self.assertGreater(y.size, x.size)
        self.assertLess(abs(y.size - int(x.size * 1.001)), 16)
        rms = float(np.sqrt(np.mean(y * y)))
        self.assertGreater(rms, 0.2)


class RingBufferTests(unittest.TestCase):
    def test_basic_write_read(self) -> None:
        ring = RingBuffer(10)
        self.assertEqual(ring.write(np.arange(4, dtype=np.float32)), 4)
        self.assertEqual(ring.available(), 4)
        out = np.zeros(4, dtype=np.float32)
        self.assertEqual(ring.read_into(out), 4)
        np.testing.assert_array_equal(out, np.arange(4, dtype=np.float32))
        self.assertEqual(ring.available(), 0)

    def test_drop_newest_on_overflow(self) -> None:
        ring = RingBuffer(10)
        ring.write(np.arange(8, dtype=np.float32))
        written = ring.write(np.arange(100, 105, dtype=np.float32), drop_oldest=False)
        self.assertEqual(written, 2)
        self.assertEqual(ring.overruns, 1)
        self.assertEqual(ring.dropped_samples, 3)
        out = np.zeros(10, dtype=np.float32)
        ring.read_into(out)
        np.testing.assert_array_equal(out, np.array([0, 1, 2, 3, 4, 5, 6, 7, 100, 101], dtype=np.float32))

    def test_drop_oldest_on_overflow(self) -> None:
        ring = RingBuffer(10)
        ring.write(np.arange(8, dtype=np.float32))
        written = ring.write(np.arange(100, 105, dtype=np.float32), drop_oldest=True)
        self.assertEqual(written, 5)
        self.assertEqual(ring.overruns, 1)
        self.assertEqual(ring.dropped_samples, 3)
        out = np.zeros(10, dtype=np.float32)
        ring.read_into(out)
        np.testing.assert_array_equal(out, np.array([3, 4, 5, 6, 7, 100, 101, 102, 103, 104], dtype=np.float32))

    def test_underflow_counted(self) -> None:
        ring = RingBuffer(10)
        ring.write(np.arange(3, dtype=np.float32))
        out = np.zeros(5, dtype=np.float32)
        got = ring.read_into(out)
        self.assertEqual(got, 3)
        self.assertEqual(ring.underruns, 1)
        self.assertEqual(ring.underrun_samples, 2)
        np.testing.assert_array_equal(out[:3], np.arange(3, dtype=np.float32))
        np.testing.assert_array_equal(out[3:], np.zeros(2, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
