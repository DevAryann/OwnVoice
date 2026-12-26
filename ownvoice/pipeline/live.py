"""Live 48 kHz WASAPI pipeline: capture -> resample -> VoxLock worker -> DSP -> drift -> render."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

from ownvoice.audio.devices import describe_device, resolve_device
from ownvoice.audio.resampler import FractionalResampler, StreamingResampler
from ownvoice.audio.ring import RingBuffer
from ownvoice.config import AppConfig, validate_config
from ownvoice.dsp.agc import MakeupGain
from ownvoice.dsp.chain import build_dsp_chain
from ownvoice.model.extractor import VoxLockExtractor, load_enrollment
from ownvoice.model.worker import ModelWorker
from ownvoice.pipeline.health import MuteGate, PipelineHealth
from ownvoice.pipeline.metrics import RuntimeMetrics
from ownvoice.pipeline.types import AudioBlock

SR_48K = 48000
SR_16K = 16000


class LivePipeline:
    def __init__(
        self,
        config: AppConfig,
        enrollment_path: Path | str | None = None,
        metrics: RuntimeMetrics | None = None,
    ) -> None:
        validate_config(config)
        self.config = config
        self.enrollment_path = Path(enrollment_path or config.model.enrollment)
        self.metrics = metrics or RuntimeMetrics()
        self.health = PipelineHealth()
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()

        self.block_samples_16 = int(round(SR_16K * config.audio.block_ms / 1000.0))
        self.block_budget_s = self.block_samples_16 / float(SR_16K)
        self.capture_blocksize = max(1, int(round(SR_48K * config.audio.capture_blocksize_ms / 1000.0)))
        self.output_blocksize = max(1, int(round(SR_48K * config.audio.output_blocksize_ms / 1000.0)))
        self.ring_capacity = max(1, int(round(SR_48K * config.audio.output_ring_ms / 1000.0)))

        self.capture_queue: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=config.audio.capture_queue_blocks
        )
        self.model_input_queue: queue.Queue[AudioBlock] = queue.Queue(
            maxsize=config.audio.model_input_queue_blocks
        )
        self.model_output_queue: queue.Queue[AudioBlock] = queue.Queue(
            maxsize=config.audio.model_output_queue_blocks
        )
        self.output_ring = RingBuffer(self.ring_capacity)
        self.mute_gate = MuteGate(SR_48K, config.policy.fade_ms)

        self._extractor: VoxLockExtractor | None = None
        self._enrollment: np.ndarray | None = None
        self._model_worker: ModelWorker | None = None
        self._capture_thread: threading.Thread | None = None
        self._feeder_thread: threading.Thread | None = None
        self._input_stream: sd.InputStream | None = None
        self._output_stream: sd.OutputStream | None = None
        self._in_index: int | None = None
        self._out_index: int | None = None
        self._out_channels = 2

    # ------------------------------------------------------------------
    # Audio callbacks (must stay lightweight and non-blocking)
    # ------------------------------------------------------------------
    def _capture_callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self.metrics.record_capture_status()
        self.metrics.record_capture_frames(frames)
        if indata.shape[1] == 1:
            mono = indata[:, 0].copy()
        else:
            mono = indata.mean(axis=1).astype(np.float32)
        try:
            self.capture_queue.put_nowait(mono)
        except queue.Full:
            self.metrics.record_capture_dropped(mono.size)

    def _render_callback(self, outdata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self.metrics.record_output_status()
        self.metrics.record_output_frames(frames)
        if self.stop_event.is_set():
            if self.mute_gate.gain > 0.0:
                mono = np.zeros(frames, dtype=np.float32)
                self.output_ring.read_into(mono)
                mono = self.mute_gate.process(mono, False)
            else:
                mono = np.zeros(frames, dtype=np.float32)
            outdata[:] = mono[:, None]
            return
        if not self.ready_event.is_set():
            mono = np.zeros(frames, dtype=np.float32)
            mono = self.mute_gate.process(mono, False)
            outdata[:] = mono[:, None]
            return
        if not self.health.is_healthy():
            if self.mute_gate.gain > 0.0:
                mono = np.zeros(frames, dtype=np.float32)
                got = self.output_ring.read_into(mono)
                if got < frames:
                    self.metrics.record_output_underrun(frames - got)
                mono = self.mute_gate.process(mono, False)
            else:
                mono = np.zeros(frames, dtype=np.float32)
            outdata[:] = mono[:, None]
            return
        mono = np.zeros(frames, dtype=np.float32)
        got = self.output_ring.read_into(mono)
        if got < frames:
            self.metrics.record_output_underrun(frames - got)
        mono = self.mute_gate.process(mono, True)
        outdata[:] = mono[:, None]

    # ------------------------------------------------------------------
    # Worker threads
    # ------------------------------------------------------------------
    def _capture_worker(self) -> None:
        r48_16 = StreamingResampler(SR_48K, SR_16K)
        pending_16 = np.zeros(0, dtype=np.float32)
        seq = 0
        block_samples = self.block_samples_16
        try:
            while not self.stop_event.is_set():
                try:
                    block48 = self.capture_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.metrics.record_capture_block(block48.size)
                dropped = self.metrics.take_capture_dropped()
                if dropped:
                    x16 = r48_16.push(np.zeros(dropped, dtype=np.float32))
                    pending_16 = np.concatenate([pending_16, x16])
                x16 = r48_16.push(block48)
                pending_16 = np.concatenate([pending_16, x16])
                while pending_16.size >= block_samples:
                    blk = pending_16[:block_samples].copy()
                    pending_16 = pending_16[block_samples:]
                    audio_block = AudioBlock(
                        samples=blk,
                        sample_rate=SR_16K,
                        seq=seq,
                        timestamp_ns=time.time_ns(),
                    )
                    seq += 1
                    try:
                        self.model_input_queue.put(audio_block, timeout=0.1)
                    except queue.Full:
                        self.metrics.record_model_input_dropped()
        except Exception as exc:  # noqa: BLE001 - fail closed
            self.health.set_unhealthy(f"capture worker error: {exc}")
            self.stop_event.set()

    def _feeder_worker(self) -> None:
        r16_48 = StreamingResampler(SR_16K, SR_48K)
        drift_resampler = FractionalResampler()
        dsp_chain = build_dsp_chain(self.config.dsp, SR_48K)
        if self._enrollment is not None:
            for processor in dsp_chain.processors:
                if isinstance(processor, MakeupGain):
                    processor.calibrate_from_signal(self._enrollment, SR_16K)
        expected_seq: int | None = None
        drift_integral = 0.0
        current_ratio = 1.0
        current_correction_ppm = 0.0
        last_drift_time = time.perf_counter()
        drift_cfg = self.config.drift
        update_interval_s = drift_cfg.update_interval_ms / 1000.0
        target_fill_ms = drift_cfg.target_fill_ms
        target_fill_samples = int(round(target_fill_ms * SR_48K / 1000.0))
        block_samples = self.block_samples_16
        block_48_samples = int(round(block_samples * SR_48K / SR_16K))
        low_samples = drift_cfg.hard_low_ms * SR_48K / 1000.0
        high_samples = drift_cfg.hard_high_ms * SR_48K / 1000.0
        ring = self.output_ring
        first_output_written = False

        # Prefill the ring so the first real block lands near the target fill
        # instead of triggering startup hard-inserts or PI windup.
        prefill = max(0, target_fill_samples - block_48_samples)
        if prefill:
            ring.write(np.zeros(prefill, dtype=np.float32))

        def process_16k(y16: np.ndarray) -> None:
            nonlocal drift_integral, current_ratio, current_correction_ppm, last_drift_time
            nonlocal first_output_written
            y48 = r16_48.push(y16)
            if y48.size == 0:
                return
            y48 = dsp_chain.process(y48, SR_48K)
            self.metrics.record_dsp_gain_reduction(dsp_chain.gain_reduction_db)
            if drift_cfg.enabled:
                y48 = drift_resampler.push(y48, ratio=current_ratio)
                fill_samples = ring.available()
                hard_insert = 0
                hard_drop = 0
                if fill_samples < low_samples:
                    hard_insert = int(round(low_samples - fill_samples))
                    if hard_insert > 0:
                        y48 = np.concatenate([np.zeros(hard_insert, dtype=np.float32), y48])
                elif fill_samples > high_samples:
                    hard_drop = int(round(fill_samples - high_samples))
                    if hard_drop > 0:
                        if hard_drop >= y48.size:
                            y48 = np.zeros(0, dtype=np.float32)
                        else:
                            y48 = y48[hard_drop:]
                if y48.size:
                    written = ring.write(y48, drop_oldest=True)
                    if written < y48.size:
                        self.metrics.record_output_overrun(y48.size - written)
                # Update the PI controller from the post-write fill so the
                # controller targets the actual ring level, not one block low.
                now = time.perf_counter()
                if now - last_drift_time >= update_interval_s:
                    dt = max(1e-6, now - last_drift_time)
                    last_drift_time = now
                    fill_ms = ring.available() / SR_48K * 1000.0
                    error_ms = target_fill_ms - fill_ms
                    drift_integral += error_ms * dt
                    max_integral = drift_cfg.max_correction_ppm / max(
                        drift_cfg.ki_ppm_per_ms_s, 1e-9
                    )
                    drift_integral = max(-max_integral, min(max_integral, drift_integral))
                    correction = (
                        drift_cfg.kp_ppm_per_ms * error_ms
                        + drift_cfg.ki_ppm_per_ms_s * drift_integral
                    )
                    current_correction_ppm = max(
                        -drift_cfg.max_correction_ppm,
                        min(drift_cfg.max_correction_ppm, correction),
                    )
                    current_ratio = 1.0 + current_correction_ppm * 1e-6
                self.metrics.record_drift(
                    current_correction_ppm,
                    ring.available() / SR_48K * 1000.0,
                    hard_insert,
                    hard_drop,
                )
            else:
                if y48.size:
                    written = ring.write(y48, drop_oldest=True)
                    if written < y48.size:
                        self.metrics.record_output_overrun(y48.size - written)
                self.metrics.record_drift(0.0, ring.available() / SR_48K * 1000.0)
            if y48.size:
                first_output_written = True
            if not self.ready_event.is_set() and first_output_written:
                self.ready_event.set()

        try:
            while not self.stop_event.is_set():
                try:
                    block = self.model_output_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if expected_seq is None:
                    expected_seq = block.seq
                if block.seq < expected_seq:
                    self.metrics.record_model_late()
                    continue
                if block.seq > expected_seq:
                    gap = block.seq - expected_seq
                    self.metrics.record_model_gap(gap)
                    zeros = np.zeros(block_samples, dtype=np.float32)
                    for _ in range(gap):
                        process_16k(zeros)
                        if self.stop_event.is_set():
                            break
                    if self.stop_event.is_set():
                        break
                process_16k(block.samples)
                expected_seq = block.seq + 1
        except Exception as exc:  # noqa: BLE001 - fail closed
            self.health.set_unhealthy(f"feeder worker error: {exc}")
            self.stop_event.set()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _start(self) -> None:
        self._in_index = resolve_device(self.config.audio.input_device, "input")
        self._out_index = resolve_device(self.config.audio.output_device, "output")
        out_dev = sd.query_devices(self._out_index)
        self._out_channels = 2 if out_dev["max_output_channels"] >= 2 else 1

        print(f"Microphone: {describe_device(self._in_index)}")
        print(f"Output:     {describe_device(self._out_index)} ({self._out_channels} ch)")
        print(
            f"Model:      VoxLock {self.config.model.precision}, "
            f"{self.config.model.threads} threads, block {self.config.audio.block_ms:g} ms"
        )
        print(f"Enrollment: {self.enrollment_path}")

        enrollment = load_enrollment(self.enrollment_path)
        self._enrollment = enrollment
        self._extractor = VoxLockExtractor(
            precision=self.config.model.precision,
            threads=self.config.model.threads,
        )
        self._extractor.start(enrollment)
        if self.config.model.warmup_ms > 0:
            print(f"Warming up model for {self.config.model.warmup_ms:g} ms...")
            self._extractor.warmup(
                self.config.model.warmup_ms,
                block_samples=self.block_samples_16,
            )

        self._model_worker = ModelWorker(
            extractor=self._extractor,
            input_queue=self.model_input_queue,
            output_queue=self.model_output_queue,
            metrics=self.metrics,
            health=self.health,
            block_samples=self.block_samples_16,
            block_budget_s=self.block_budget_s,
            jitter_blocks=self.config.policy.jitter_blocks,
            stop_event=self.stop_event,
        )

        self._model_worker.start()
        self._capture_thread = threading.Thread(
            target=self._capture_worker, name="capture-worker", daemon=True
        )
        self._feeder_thread = threading.Thread(
            target=self._feeder_worker, name="feeder-worker", daemon=True
        )
        self._capture_thread.start()
        self._feeder_thread.start()

        self._output_stream = sd.OutputStream(
            device=self._out_index,
            channels=self._out_channels,
            samplerate=SR_48K,
            blocksize=self.output_blocksize,
            dtype="float32",
            latency="low",
            callback=self._render_callback,
        )
        self._input_stream = sd.InputStream(
            device=self._in_index,
            channels=1,
            samplerate=SR_48K,
            blocksize=self.capture_blocksize,
            dtype="float32",
            latency="low",
            callback=self._capture_callback,
        )
        self._output_stream.start()
        self._input_stream.start()
        self.metrics.start()
        print("Model ready. Ctrl+C to stop.", flush=True)
        print("Running. Speak normally; other voices should disappear from the virtual mic.", flush=True)

    def _stop(self) -> None:
        self.stop_event.set()
        # Let the mute gate fade out before closing the output stream.
        if self.config.policy.fade_ms > 0:
            time.sleep(min(0.1, self.config.policy.fade_ms / 1000.0 + 0.02))
        for stream in (self._input_stream, self._output_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._feeder_thread is not None:
            self._feeder_thread.join(timeout=2.0)
        if self._model_worker is not None:
            self._model_worker.join(timeout=2.0)

    def run(self, duration_s: float | None = None) -> RuntimeMetrics:
        self._start()
        start_time = time.perf_counter()
        last_log = start_time
        log_interval = self.config.metrics.log_interval_s
        try:
            while not self.stop_event.is_set():
                now = time.perf_counter()
                if duration_s is not None and now - start_time >= duration_s:
                    break
                if not self.health.is_healthy():
                    print(f"Pipeline unhealthy: {self.health.reason()}", flush=True)
                    break
                if (
                    self._model_worker is None
                    or not self._model_worker.is_alive()
                    or self._capture_thread is None
                    or not self._capture_thread.is_alive()
                    or self._feeder_thread is None
                    or not self._feeder_thread.is_alive()
                ):
                    self.health.set_unhealthy("worker thread exited")
                    print(f"Pipeline unhealthy: {self.health.reason()}", flush=True)
                    break
                if self.config.metrics.enabled and now - last_log >= log_interval:
                    print(f"[metrics] {self.metrics.format_summary()}", flush=True)
                    last_log = now
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
        finally:
            if self.config.metrics.enabled:
                print(f"[metrics final] {self.metrics.format_summary()}", flush=True)
            self._stop()
        return self.metrics
