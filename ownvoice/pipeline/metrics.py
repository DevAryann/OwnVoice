"""Thread-safe runtime metrics for the live pipeline."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import numpy as np


class RuntimeMetrics:
    def __init__(self, max_samples: int = 200000) -> None:
        self._lock = threading.Lock()
        self._model_block_times_ms: deque[float] = deque(maxlen=max_samples)
        self._start_time = time.perf_counter()
        self.reset()

    def start(self) -> None:
        with self._lock:
            self._start_time = time.perf_counter()

    def reset(self) -> None:
        with self._lock:
            self._model_block_times_ms.clear()
            self._start_time = time.perf_counter()
            self.model_wall_s = 0.0
            self.model_audio_s = 0.0
            self.model_blocks = 0
            self.model_deadline_misses = 0
            self.model_severe_misses = 0
            self.model_gap_blocks = 0
            self.model_late_blocks = 0
            self.model_errors = 0
            self.capture_blocks = 0
            self.capture_frames = 0
            self.capture_dropped_samples = 0
            self._capture_dropped_pending = 0
            self.capture_status_events = 0
            self.output_frames = 0
            self.model_input_dropped = 0
            self.model_output_dropped = 0
            self.output_underruns = 0
            self.output_underrun_samples = 0
            self.output_overruns = 0
            self.output_dropped_samples = 0
            self.output_status_events = 0
            self.drift_correction_ppm = 0.0
            self.drift_hard_insert_samples = 0
            self.drift_hard_drop_samples = 0
            self.output_ring_fill_ms = 0.0
            self.dsp_gain_reduction_db = 0.0

    # Capture ---------------------------------------------------------------
    def record_capture_block(self, n_samples: int) -> None:
        with self._lock:
            self.capture_blocks += 1

    def record_capture_frames(self, n_frames: int) -> None:
        with self._lock:
            self.capture_frames += int(n_frames)

    def record_output_frames(self, n_frames: int) -> None:
        with self._lock:
            self.output_frames += int(n_frames)

    def record_capture_dropped(self, n_samples: int) -> None:
        with self._lock:
            self.capture_dropped_samples += int(n_samples)
            self._capture_dropped_pending += int(n_samples)

    def take_capture_dropped(self) -> int:
        with self._lock:
            n = self._capture_dropped_pending
            self._capture_dropped_pending = 0
            return n

    def record_capture_status(self) -> None:
        with self._lock:
            self.capture_status_events += 1

    # Model -----------------------------------------------------------------
    def record_model_block(
        self,
        dt_s: float,
        budget_s: float,
        audio_s: float,
        severe_s: float | None = None,
    ) -> None:
        with self._lock:
            self._model_block_times_ms.append(dt_s * 1000.0)
            self.model_wall_s += dt_s
            self.model_audio_s += audio_s
            self.model_blocks += 1
            if dt_s > budget_s:
                self.model_deadline_misses += 1
            if severe_s is not None and dt_s > severe_s:
                self.model_severe_misses += 1

    def record_model_gap(self, n_blocks: int = 1) -> None:
        with self._lock:
            self.model_gap_blocks += int(n_blocks)

    def record_model_late(self) -> None:
        with self._lock:
            self.model_late_blocks += 1

    def record_model_error(self) -> None:
        with self._lock:
            self.model_errors += 1

    def record_model_input_dropped(self) -> None:
        with self._lock:
            self.model_input_dropped += 1

    def record_model_output_dropped(self) -> None:
        with self._lock:
            self.model_output_dropped += 1

    # Output ----------------------------------------------------------------
    def record_output_underrun(self, missing_samples: int) -> None:
        with self._lock:
            self.output_underruns += 1
            self.output_underrun_samples += int(missing_samples)

    def record_output_overrun(self, dropped_samples: int) -> None:
        with self._lock:
            self.output_overruns += 1
            self.output_dropped_samples += int(dropped_samples)

    def record_output_status(self) -> None:
        with self._lock:
            self.output_status_events += 1

    def record_drift(
        self,
        correction_ppm: float,
        fill_ms: float,
        hard_insert_samples: int = 0,
        hard_drop_samples: int = 0,
    ) -> None:
        with self._lock:
            self.drift_correction_ppm = float(correction_ppm)
            self.output_ring_fill_ms = float(fill_ms)
            self.drift_hard_insert_samples += int(hard_insert_samples)
            self.drift_hard_drop_samples += int(hard_drop_samples)

    def record_dsp_gain_reduction(self, db: float) -> None:
        with self._lock:
            self.dsp_gain_reduction_db = float(db)

    # Reporting -------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            times = np.asarray(self._model_block_times_ms, dtype=np.float64)
            if times.size:
                p50, p95, p99 = np.percentile(times, [50, 95, 99])
                max_ms = float(np.max(times))
            else:
                p50 = p95 = p99 = max_ms = 0.0
            rtf = self.model_wall_s / self.model_audio_s if self.model_audio_s > 0 else 0.0
            elapsed = time.perf_counter() - self._start_time
            return {
                "elapsed_s": elapsed,
                "capture_frames": self.capture_frames,
                "output_frames": self.output_frames,
                "capture_rate_hz": self.capture_frames / elapsed if elapsed > 0 else 0.0,
                "output_rate_hz": self.output_frames / elapsed if elapsed > 0 else 0.0,
                "model_blocks": self.model_blocks,
                "model_rtf": rtf,
                "model_p50_ms": float(p50),
                "model_p95_ms": float(p95),
                "model_p99_ms": float(p99),
                "model_max_ms": max_ms,
                "model_deadline_misses": self.model_deadline_misses,
                "model_severe_misses": self.model_severe_misses,
                "model_gap_blocks": self.model_gap_blocks,
                "model_late_blocks": self.model_late_blocks,
                "model_errors": self.model_errors,
                "capture_blocks": self.capture_blocks,
                "capture_dropped_samples": self.capture_dropped_samples,
                "capture_status_events": self.capture_status_events,
                "model_input_dropped": self.model_input_dropped,
                "model_output_dropped": self.model_output_dropped,
                "output_underruns": self.output_underruns,
                "output_underrun_samples": self.output_underrun_samples,
                "output_overruns": self.output_overruns,
                "output_dropped_samples": self.output_dropped_samples,
                "output_status_events": self.output_status_events,
                "drift_correction_ppm": self.drift_correction_ppm,
                "drift_hard_insert_samples": self.drift_hard_insert_samples,
                "drift_hard_drop_samples": self.drift_hard_drop_samples,
                "output_ring_fill_ms": self.output_ring_fill_ms,
                "dsp_gain_reduction_db": self.dsp_gain_reduction_db,
            }

    def format_summary(self) -> str:
        s = self.snapshot()
        return (
            f"elapsed={s['elapsed_s']:.1f}s blocks={s['model_blocks']} "
            f"in={s['capture_rate_hz']:.1f}Hz out={s['output_rate_hz']:.1f}Hz "
            f"rtf={s['model_rtf']:.3f} p50={s['model_p50_ms']:.1f}ms "
            f"p95={s['model_p95_ms']:.1f}ms p99={s['model_p99_ms']:.1f}ms "
            f"max={s['model_max_ms']:.1f}ms misses={s['model_deadline_misses']} "
            f"gaps={s['model_gap_blocks']} late={s['model_late_blocks']} "
            f"cap_drop={s['capture_dropped_samples']} "
            f"out_underruns={s['output_underruns']} "
            f"out_overruns={s['output_overruns']} "
            f"fill={s['output_ring_fill_ms']:.1f}ms "
            f"drift={s['drift_correction_ppm']:+.0f}ppm "
            f"gr={s['dsp_gain_reduction_db']:.1f}dB "
            f"hard_ins={s['drift_hard_insert_samples']} "
            f"hard_drop={s['drift_hard_drop_samples']}"
        )
