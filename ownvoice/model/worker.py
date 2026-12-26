"""Dedicated model worker thread with sequence-gap handling and deadline tracking."""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from ownvoice.model.extractor import Extractor
from ownvoice.pipeline.health import PipelineHealth
from ownvoice.pipeline.metrics import RuntimeMetrics
from ownvoice.pipeline.types import AudioBlock

SR = 16000


class ModelWorker:
    def __init__(
        self,
        extractor: Extractor,
        input_queue: queue.Queue[AudioBlock],
        output_queue: queue.Queue[AudioBlock],
        metrics: RuntimeMetrics,
        health: PipelineHealth,
        block_samples: int = 640,
        block_budget_s: float = 0.04,
        jitter_blocks: int = 2,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.extractor = extractor
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.metrics = metrics
        self.health = health
        self.block_samples = int(block_samples)
        self.block_budget_s = float(block_budget_s)
        self.jitter_blocks = int(jitter_blocks)
        self.stop_event = stop_event or threading.Event()
        self._expected_seq: int | None = None
        self._pending_out = np.zeros(0, dtype=np.float32)
        self._out_seq = 0
        self._consecutive_severe = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="model-worker", daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _push_output_block(self, samples: np.ndarray) -> None:
        block = AudioBlock(
            samples=np.asarray(samples, dtype=np.float32).reshape(-1),
            sample_rate=SR,
            seq=self._out_seq,
            timestamp_ns=time.time_ns(),
        )
        self._out_seq += 1
        try:
            self.output_queue.put(block, timeout=0.1)
        except queue.Full:
            self.metrics.record_model_output_dropped()
            self.health.set_unhealthy("model output queue full")
            self.stop_event.set()
            raise

    def _emit_output(self, y16: np.ndarray) -> None:
        if y16.size:
            self._pending_out = np.concatenate([self._pending_out, y16])
        while self._pending_out.size >= self.block_samples:
            blk = self._pending_out[: self.block_samples].copy()
            self._pending_out = self._pending_out[self.block_samples :]
            self._push_output_block(blk)

    def _process_input(self, samples: np.ndarray) -> None:
        t0 = time.perf_counter()
        y = self.extractor.push(samples)
        dt = time.perf_counter() - t0
        audio_s = samples.size / float(SR)
        severe_s = self.block_budget_s * (1.0 + self.jitter_blocks)
        self.metrics.record_model_block(dt, self.block_budget_s, audio_s, severe_s)
        if dt > severe_s:
            self._consecutive_severe += 1
            if self._consecutive_severe > 3:
                self.health.set_unhealthy("repeated severe model deadline misses")
                self.stop_event.set()
        else:
            self._consecutive_severe = 0
        self._emit_output(y)

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    block = self.input_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if self._expected_seq is None:
                    self._expected_seq = block.seq
                if block.seq < self._expected_seq:
                    self.metrics.record_model_late()
                    continue
                if block.seq > self._expected_seq:
                    gap = block.seq - self._expected_seq
                    self.metrics.record_model_gap(gap)
                    zeros = np.zeros(self.block_samples, dtype=np.float32)
                    for _ in range(gap):
                        self._process_input(zeros)
                        if self.stop_event.is_set():
                            break
                    if self.stop_event.is_set():
                        break
                self._process_input(block.samples)
                self._expected_seq = block.seq + 1
        except Exception as exc:  # noqa: BLE001 - fail closed on any worker error
            self.metrics.record_model_error()
            self.health.set_unhealthy(f"model worker error: {exc}")
            self.stop_event.set()

    def flush(self) -> None:
        """Flush the extractor tail into the output queue (used on graceful stop)."""
        y = self.extractor.flush()
        if y.size:
            self._pending_out = np.concatenate([self._pending_out, y])
        while self._pending_out.size >= self.block_samples:
            blk = self._pending_out[: self.block_samples].copy()
            self._pending_out = self._pending_out[self.block_samples :]
            self._push_output_block(blk)
        if self._pending_out.size:
            blk = self._pending_out.copy()
            self._pending_out = np.zeros(0, dtype=np.float32)
            self._push_output_block(blk)
