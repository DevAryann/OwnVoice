from __future__ import annotations

import unittest

import numpy as np

from ownvoice.config import AppConfig
from ownvoice.pipeline.live import LivePipeline


class LiveRenderPolicyTests(unittest.TestCase):
    def _make_pipeline(self) -> LivePipeline:
        config = AppConfig()
        config.policy.fade_ms = 10.0
        return LivePipeline(config)

    def test_muted_before_ready(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.output_ring.write(np.ones(480, dtype=np.float32))
        out = np.ones((480, 2), dtype=np.float32)
        pipeline._render_callback(out, 480, None, None)
        np.testing.assert_array_equal(out, np.zeros((480, 2), dtype=np.float32))
        # The ring must not be drained while muted before ready.
        self.assertEqual(pipeline.output_ring.available(), 480)

    def test_fades_in_when_ready_and_healthy(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.ready_event.set()
        pipeline.output_ring.write(np.ones(480, dtype=np.float32))
        out = np.zeros((480, 2), dtype=np.float32)
        pipeline._render_callback(out, 480, None, None)
        self.assertGreater(float(out[-1, 0]), 0.9)
        self.assertLess(float(out[0, 0]), 0.1)

    def test_fails_closed_when_unhealthy(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.ready_event.set()
        pipeline.output_ring.write(np.ones(480 * 4, dtype=np.float32))
        out = np.zeros((480, 2), dtype=np.float32)
        pipeline._render_callback(out, 480, None, None)  # ramp in
        self.assertGreater(float(out[-1, 0]), 0.9)

        pipeline.health.set_unhealthy("simulated worker crash")
        for _ in range(4):
            out = np.zeros((480, 2), dtype=np.float32)
            pipeline._render_callback(out, 480, None, None)
        np.testing.assert_array_equal(out, np.zeros((480, 2), dtype=np.float32))

    def test_fades_out_on_stop(self) -> None:
        pipeline = self._make_pipeline()
        pipeline.ready_event.set()
        pipeline.output_ring.write(np.ones(480 * 4, dtype=np.float32))
        out = np.zeros((480, 2), dtype=np.float32)
        pipeline._render_callback(out, 480, None, None)
        self.assertGreater(float(out[-1, 0]), 0.9)

        pipeline.stop_event.set()
        for _ in range(4):
            out = np.zeros((480, 2), dtype=np.float32)
            pipeline._render_callback(out, 480, None, None)
        np.testing.assert_array_equal(out, np.zeros((480, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
