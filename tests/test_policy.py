from __future__ import annotations

import queue
import threading
import time
import unittest

import numpy as np

from ownvoice.model.worker import ModelWorker
from ownvoice.pipeline.health import MuteGate, PipelineHealth
from ownvoice.pipeline.metrics import RuntimeMetrics
from ownvoice.pipeline.types import AudioBlock


class FakeExtractor:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.pushed: list[np.ndarray] = []

    def start(self, enrollment: np.ndarray) -> None:
        pass

    def push(self, samples_16k: np.ndarray) -> np.ndarray:
        if self.fail:
            raise RuntimeError("boom")
        self.pushed.append(np.asarray(samples_16k, dtype=np.float32).copy())
        return np.zeros_like(samples_16k)

    def flush(self) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def reset(self) -> None:
        pass


class HealthAndGateTests(unittest.TestCase):
    def test_health_transitions(self) -> None:
        health = PipelineHealth()
        self.assertTrue(health.is_healthy())
        health.set_unhealthy("test failure")
        self.assertFalse(health.is_healthy())
        self.assertEqual(health.reason(), "test failure")
        health.set_healthy()
        self.assertTrue(health.is_healthy())

    def test_mute_gate_fade_in_and_out(self) -> None:
        gate = MuteGate(48000, fade_ms=10.0)
        ones = np.ones(480, dtype=np.float32)
        out = gate.process(ones, healthy=True)
        self.assertAlmostEqual(float(out[0]), 1.0 / 480.0, places=5)
        self.assertAlmostEqual(float(out[-1]), 1.0, places=5)
        self.assertAlmostEqual(gate.gain, 1.0, places=5)
        out2 = gate.process(ones, healthy=True)
        np.testing.assert_allclose(out2, ones, atol=1e-6)

        out3 = gate.process(ones, healthy=False)
        self.assertLess(float(out3[-1]), 1.0)
        self.assertAlmostEqual(gate.gain, 0.0, places=5)
        out4 = gate.process(ones, healthy=False)
        np.testing.assert_array_equal(out4, np.zeros_like(ones))


class ModelWorkerTests(unittest.TestCase):
    def _make_worker(self, extractor: FakeExtractor):
        in_q: queue.Queue[AudioBlock] = queue.Queue(maxsize=8)
        out_q: queue.Queue[AudioBlock] = queue.Queue(maxsize=8)
        metrics = RuntimeMetrics()
        health = PipelineHealth()
        stop = threading.Event()
        worker = ModelWorker(
            extractor=extractor,
            input_queue=in_q,
            output_queue=out_q,
            metrics=metrics,
            health=health,
            block_samples=640,
            block_budget_s=0.04,
            jitter_blocks=2,
            stop_event=stop,
        )
        return worker, in_q, out_q, metrics, health, stop

    def test_exception_marks_unhealthy(self) -> None:
        worker, in_q, out_q, metrics, health, stop = self._make_worker(FakeExtractor(fail=True))
        worker.start()
        in_q.put(AudioBlock(np.zeros(640, np.float32), 16000, 0, time.time_ns()))
        deadline = time.time() + 2.0
        while health.is_healthy() and time.time() < deadline:
            time.sleep(0.01)
        stop.set()
        worker.join(timeout=2.0)
        self.assertFalse(health.is_healthy())
        self.assertIn("model worker error", health.reason())
        self.assertEqual(metrics.model_errors, 1)

    def test_sequence_gap_inserts_silence(self) -> None:
        extractor = FakeExtractor()
        worker, in_q, out_q, metrics, health, stop = self._make_worker(extractor)
        worker.start()
        in_q.put(AudioBlock(np.ones(640, np.float32), 16000, 0, time.time_ns()))
        in_q.put(AudioBlock(np.ones(640, np.float32), 16000, 2, time.time_ns()))
        deadline = time.time() + 2.0
        while out_q.qsize() < 3 and time.time() < deadline:
            time.sleep(0.01)
        stop.set()
        worker.join(timeout=2.0)
        self.assertTrue(health.is_healthy())
        self.assertEqual(metrics.model_gap_blocks, 1)
        self.assertEqual(len(extractor.pushed), 3)
        # The gap block (second push) must be silence.
        np.testing.assert_array_equal(extractor.pushed[1], np.zeros(640, np.float32))
        seqs = []
        while not out_q.empty():
            seqs.append(out_q.get().seq)
        self.assertEqual(seqs, [0, 1, 2])

    def test_late_block_dropped(self) -> None:
        extractor = FakeExtractor()
        worker, in_q, out_q, metrics, health, stop = self._make_worker(extractor)
        worker.start()
        in_q.put(AudioBlock(np.ones(640, np.float32), 16000, 1, time.time_ns()))
        in_q.put(AudioBlock(np.ones(640, np.float32), 16000, 0, time.time_ns()))
        deadline = time.time() + 2.0
        while out_q.qsize() < 1 and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        stop.set()
        worker.join(timeout=2.0)
        self.assertEqual(metrics.model_late_blocks, 1)
        self.assertEqual(len(extractor.pushed), 1)


if __name__ == "__main__":
    unittest.main()
