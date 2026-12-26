"""P0: measure VoxLock per-block processing time (p50/p95/p99), not just average RTF.

Runs the streaming model on 16 kHz blocks and reports wall/CPU time per block,
RTF, deadline misses against the block budget, and tail percentiles.

Usage:
    python tools/bench_latency.py --seconds 30
    python tools/bench_latency.py --minutes 30 --threads 2 --block-ms 40
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
SR = 16000


def load_test_audio(path: Path | None, sample: np.ndarray) -> np.ndarray:
    if path is None:
        return np.asarray(sample, dtype=np.float32).reshape(-1)
    import voxlock

    audio = np.asarray(voxlock.load_audio(str(path)), dtype=np.float32).reshape(-1)
    if audio.size == 0:
        raise SystemExit(f"Audio file is empty: {path}")
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark VoxLock per-block latency.")
    parser.add_argument("--minutes", type=float, default=1.0, help="Timed run length in minutes (default 1)")
    parser.add_argument("--seconds", type=float, default=None, help="Override run length in seconds")
    parser.add_argument("--threads", type=int, default=2, help="ONNX Runtime CPU threads (default 2)")
    parser.add_argument("--block-ms", type=float, default=40.0, help="Block size in ms at 16 kHz (default 40)")
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default="int8")
    parser.add_argument("--sample", type=Path, default=HERE / "voice.wav", help="Enrollment WAV")
    parser.add_argument("--audio", type=Path, default=None, help="Optional test audio WAV (default: loop enrollment sample)")
    parser.add_argument("--warmup-seconds", type=float, default=1.0, help="Warm-up audio before timing (default 1 s)")
    parser.add_argument("--out-dir", type=Path, default=Path("test-output/bench"))
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    if not args.sample.exists():
        raise SystemExit(f"Enrollment file not found: {args.sample}\nRun: python enroll.py")
    if args.threads < 1:
        raise SystemExit("--threads must be at least 1.")

    duration_s = args.seconds if args.seconds is not None else args.minutes * 60.0
    if duration_s <= 0:
        raise SystemExit("Run length must be positive.")

    block_samples = int(round(SR * args.block_ms / 1000.0))
    if block_samples < 1:
        raise SystemExit("--block-ms is too small.")
    block_budget_s = block_samples / SR

    import voxlock

    t_load0 = time.perf_counter()
    sample = np.asarray(voxlock.load_audio(str(args.sample)), dtype=np.float32).reshape(-1)
    if sample.size < 3 * SR:
        raise SystemExit("The enrollment sample must be at least 3 seconds.")
    model = voxlock.VoxLock(precision=args.precision, threads=args.threads)
    t_load = time.perf_counter() - t_load0

    t_enroll0 = time.perf_counter()
    stream = model.stream(sample)
    t_enroll = time.perf_counter() - t_enroll0

    audio = load_test_audio(args.audio, sample)
    pos = 0

    def next_block() -> np.ndarray:
        nonlocal pos
        if audio.size >= block_samples:
            if pos + block_samples <= audio.size:
                block = audio[pos : pos + block_samples]
                pos += block_samples
                if pos >= audio.size:
                    pos = 0
                return block
            # Wrap across the end of the audio.
            first = audio[pos:]
            need = block_samples - first.size
            block = np.concatenate([first, audio[:need]])
            pos = need
            return block
        # Very short audio: tile it.
        reps = int(np.ceil(block_samples / audio.size))
        tiled = np.tile(audio, reps)
        return tiled[:block_samples]

    # Warm-up (not timed).
    warmup_blocks = int(round(args.warmup_seconds / block_budget_s))
    for _ in range(warmup_blocks):
        stream.push(next_block())

    n_blocks = int(round(duration_s / block_budget_s))
    wall_ms = np.empty(n_blocks, dtype=np.float64)
    cpu_ms = np.empty(n_blocks, dtype=np.float64)

    print(
        f"Benchmarking {n_blocks} blocks ({n_blocks * block_budget_s:.1f} s audio) "
        f"at {args.block_ms:g} ms, {args.precision}, {args.threads} threads..."
    )
    t_start = time.perf_counter()
    for i in range(n_blocks):
        block = next_block()
        w0 = time.perf_counter()
        c0 = time.process_time()
        stream.push(block)
        c1 = time.process_time()
        w1 = time.perf_counter()
        wall_ms[i] = (w1 - w0) * 1000.0
        cpu_ms[i] = (c1 - c0) * 1000.0
    elapsed = time.perf_counter() - t_start

    audio_seconds = n_blocks * block_budget_s
    total_wall = float(np.sum(wall_ms)) / 1000.0
    total_cpu = float(np.sum(cpu_ms)) / 1000.0
    rtf = total_wall / audio_seconds
    cpu_rtf = total_cpu / audio_seconds
    p50, p95, p99 = np.percentile(wall_ms, [50, 95, 99])
    missed = int(np.sum(wall_ms > block_budget_s * 1000.0))
    missed_2x = int(np.sum(wall_ms > 2.0 * block_budget_s * 1000.0))

    print()
    print("VoxLock latency benchmark")
    print(f"  model load:        {t_load:.2f} s")
    print(f"  enrollment:        {t_enroll:.3f} s")
    print(f"  blocks:            {n_blocks} ({audio_seconds:.1f} s audio)")
    print(f"  wall elapsed:      {elapsed:.2f} s")
    print(f"  RTF (wall):        {rtf:.3f}")
    print(f"  RTF (CPU):         {cpu_rtf:.3f}")
    print(f"  block time p50:    {p50:.2f} ms")
    print(f"  block time p95:    {p95:.2f} ms")
    print(f"  block time p99:    {p99:.2f} ms")
    print(f"  block time max:    {float(np.max(wall_ms)):.2f} ms")
    print(f"  block budget:      {block_budget_s * 1000.0:.2f} ms")
    print(f"  missed deadlines:  {missed} ({100.0 * missed / n_blocks:.2f}%)")
    print(f"  >2x budget:        {missed_2x} ({100.0 * missed_2x / n_blocks:.2f}%)")

    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        csv_path = args.out_dir / f"bench_{stamp}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["block", "wall_ms", "cpu_ms"])
            for i in range(n_blocks):
                writer.writerow([i, f"{wall_ms[i]:.4f}", f"{cpu_ms[i]:.4f}"])
        common.save_json(
            args.out_dir / f"bench_{stamp}.json",
            {
                "precision": args.precision,
                "threads": args.threads,
                "block_ms": args.block_ms,
                "block_samples": block_samples,
                "n_blocks": n_blocks,
                "audio_seconds": audio_seconds,
                "model_load_s": t_load,
                "enrollment_s": t_enroll,
                "rtf_wall": rtf,
                "rtf_cpu": cpu_rtf,
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "p99_ms": float(p99),
                "max_ms": float(np.max(wall_ms)),
                "block_budget_ms": block_budget_s * 1000.0,
                "missed_deadlines": missed,
                "missed_deadlines_pct": 100.0 * missed / n_blocks,
                "over_2x_budget": missed_2x,
            },
        )
        print(f"  saved:             {csv_path}")
        print(f"  saved:             {args.out_dir / f'bench_{stamp}.json'}")


if __name__ == "__main__":
    main()
