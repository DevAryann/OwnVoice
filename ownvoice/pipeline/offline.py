"""File-based offline pipeline mode (same resampling/model/DSP path as live)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ownvoice.audio.resampler import StreamingResampler
from ownvoice.audio.wav import read_wav_mono, write_wav_mono
from ownvoice.config import AppConfig, load_config, validate_config
from ownvoice.dsp.chain import build_dsp_chain
from ownvoice.model.extractor import VoxLockExtractor, load_enrollment

SR_48K = 48000
SR_16K = 16000


@dataclass
class OfflineResult:
    input_48k: np.ndarray
    input_16k: np.ndarray
    model_16k: np.ndarray
    output_48k: np.ndarray
    output_48k_aligned: np.ndarray
    block_size_16k: int
    config: AppConfig
    dsp_gain_reduction_db: np.ndarray
    dsp_stage_gain_reduction_db: dict[str, np.ndarray]


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size >= n:
        return x[:n].copy()
    return np.pad(x, (0, n - x.size))


def run_offline(
    input_48k: np.ndarray,
    enrollment_16k: np.ndarray,
    config: AppConfig,
    extractor: VoxLockExtractor | None = None,
    warmup: bool = False,
) -> OfflineResult:
    """Run the pipeline offline on 48 kHz mono audio.

    The model path uses the same 40 ms block boundaries as the live worker.
    Drift control is disabled offline; DSP is the configured chain (pass-through
    in P1a).
    """
    validate_config(config)
    input_48k = np.asarray(input_48k, dtype=np.float32).reshape(-1)
    enrollment_16k = np.asarray(enrollment_16k, dtype=np.float32).reshape(-1)

    block_samples = int(round(SR_16K * config.audio.block_ms / 1000.0))
    capture_block = max(1, int(round(SR_48K * config.audio.capture_blocksize_ms / 1000.0)))

    if extractor is None:
        extractor = VoxLockExtractor(
            precision=config.model.precision,
            threads=config.model.threads,
        )
    extractor.start(enrollment_16k)
    if warmup and config.model.warmup_ms > 0:
        extractor.warmup(config.model.warmup_ms, block_samples=block_samples)

    r48_16 = StreamingResampler(SR_48K, SR_16K)
    r16_48 = StreamingResampler(SR_16K, SR_48K)
    dsp_chain = build_dsp_chain(config.dsp, SR_48K)

    pending_16 = np.zeros(0, dtype=np.float32)
    input_16_chunks: list[np.ndarray] = []
    model_16_chunks: list[np.ndarray] = []
    output_48_chunks: list[np.ndarray] = []
    gain_reduction_trace: list[float] = []
    stage_traces: dict[str, list[float]] = {}

    def apply_dsp(y48: np.ndarray) -> np.ndarray:
        y = dsp_chain.process(y48, SR_48K)
        gain_reduction_trace.append(float(dsp_chain.gain_reduction_db))
        for name, value in dsp_chain.stage_gain_reduction_db().items():
            stage_traces.setdefault(name, []).append(float(value))
        return y

    def feed_16k(x16: np.ndarray) -> None:
        nonlocal pending_16
        x16 = np.asarray(x16, dtype=np.float32).reshape(-1)
        if x16.size == 0:
            return
        input_16_chunks.append(x16)
        pending_16 = np.concatenate([pending_16, x16])
        while pending_16.size >= block_samples:
            blk = pending_16[:block_samples].copy()
            pending_16 = pending_16[block_samples:]
            y16 = extractor.push(blk)
            model_16_chunks.append(y16)
            y48 = r16_48.push(y16)
            y48 = apply_dsp(y48)
            output_48_chunks.append(y48)

    for start in range(0, input_48k.size, capture_block):
        chunk = input_48k[start : start + capture_block]
        feed_16k(r48_16.push(chunk))

    feed_16k(r48_16.flush())

    if pending_16.size:
        blk = pending_16.copy()
        pending_16 = np.zeros(0, dtype=np.float32)
        input_16_chunks.append(blk)
        y16 = extractor.push(blk)
        model_16_chunks.append(y16)
        y48 = r16_48.push(y16)
        y48 = apply_dsp(y48)
        output_48_chunks.append(y48)

    y16_tail = extractor.flush()
    model_16_chunks.append(y16_tail)
    y48_tail = r16_48.push(y16_tail)
    y48_tail = apply_dsp(y48_tail)
    output_48_chunks.append(y48_tail)
    y48_flush = r16_48.flush()
    y48_flush = apply_dsp(y48_flush)
    output_48_chunks.append(y48_flush)

    input_16k = np.concatenate(input_16_chunks) if input_16_chunks else np.zeros(0, np.float32)
    model_16k = np.concatenate(model_16_chunks) if model_16_chunks else np.zeros(0, np.float32)
    output_48k = np.concatenate(output_48_chunks) if output_48_chunks else np.zeros(0, np.float32)
    output_48k_aligned = _fit_length(output_48k, input_48k.size)
    dsp_gain_reduction_db = np.asarray(gain_reduction_trace, dtype=np.float32)
    dsp_stage_gain_reduction_db = {
        name: np.asarray(values, dtype=np.float32) for name, values in stage_traces.items()
    }

    return OfflineResult(
        input_48k=input_48k,
        input_16k=input_16k,
        model_16k=model_16k,
        output_48k=output_48k,
        output_48k_aligned=output_48k_aligned,
        block_size_16k=block_samples,
        config=config,
        dsp_gain_reduction_db=dsp_gain_reduction_db,
        dsp_stage_gain_reduction_db=dsp_stage_gain_reduction_db,
    )


def run_offline_file(
    input_path: Path | str,
    output_path: Path | str | None,
    enrollment_path: Path | str,
    config: AppConfig,
) -> OfflineResult:
    x, sr = read_wav_mono(input_path)
    if sr != SR_48K:
        r = StreamingResampler(sr, SR_48K)
        x = np.concatenate([r.push(x), r.flush()]).astype(np.float32)
    enrollment = load_enrollment(enrollment_path)
    result = run_offline(x, enrollment, config)
    if output_path is not None:
        write_wav_mono(output_path, result.output_48k_aligned, SR_48K)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OwnVoice pipeline offline on a WAV file.")
    parser.add_argument("--input", type=Path, required=True, help="Input WAV (mono, 16-bit PCM)")
    parser.add_argument("--output", type=Path, required=True, help="Output WAV (48 kHz mono)")
    parser.add_argument("--sample", type=Path, default=None, help="Enrollment WAV (default: config model.enrollment)")
    parser.add_argument("--config", type=Path, default=None, help="Config TOML (default: built-in defaults)")
    parser.add_argument("--threads", type=int, default=None, help="Override model threads")
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default=None)
    parser.add_argument("--no-dsp", action="store_true", help="Disable the DSP chain (VoxLock-only output)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.threads is not None:
        config.model.threads = args.threads
    if args.precision is not None:
        config.model.precision = args.precision
    if args.no_dsp:
        config.dsp.enabled = False
    validate_config(config)

    sample = args.sample if args.sample is not None else Path(config.model.enrollment)
    result = run_offline_file(args.input, args.output, sample, config)
    print(
        f"Offline pipeline complete: input={result.input_48k.size} samples, "
        f"model_16k={result.model_16k.size}, output_48k={result.output_48k_aligned.size}, "
        f"block={result.block_size_16k} samples"
    )
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
