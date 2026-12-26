"""P0: measure input/output endpoint clock drift and project queue growth.

Opens the microphone input and CABLE Input output at 48 kHz using callbacks,
runs both for the requested duration, and compares the effective sample rates
of the two device clocks. Also projects how fast an unmanaged output queue
would grow or shrink.

Usage:
    python tools/soak_drift.py --seconds 30
    python tools/soak_drift.py --minutes 60
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure endpoint clock drift over a soak run.")
    parser.add_argument("--minutes", type=float, default=1.0, help="Run length in minutes (default 1)")
    parser.add_argument("--seconds", type=float, default=None, help="Override run length in seconds")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--block-ms", type=float, default=10.0, help="Block size in ms (default 10)")
    parser.add_argument("--in", dest="in_device", default=None, help="Microphone device (default: system default)")
    parser.add_argument("--out", default=common.CABLE_INPUT_NAME, help="Output device (default CABLE Input)")
    parser.add_argument("--out-dir", type=Path, default=Path("test-output/soak"))
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--list", action="store_true", help="List devices and exit")
    args = parser.parse_args()

    if args.list:
        common.list_devices()
        return

    duration_s = args.seconds if args.seconds is not None else args.minutes * 60.0
    if duration_s <= 0:
        raise SystemExit("Run length must be positive.")

    in_index = common.resolve_device(args.in_device, "input")
    out_index = common.resolve_device(args.out, "output")
    print(f"Input:  {common.describe_device(in_index)}")
    print(f"Output: {common.describe_device(out_index)}")

    out_dev = common.sd.query_devices(out_index)
    out_channels = 2 if out_dev["max_output_channels"] >= 2 else 1
    blocksize = max(1, int(round(args.sr * args.block_ms / 1000.0)))

    results: dict[str, dict] = {
        "input": {"frames": 0, "first": None, "last": None, "xruns": 0, "error": None},
        "output": {"frames": 0, "first": None, "last": None, "xruns": 0, "error": None},
    }

    def input_callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
        now = time.perf_counter()
        r = results["input"]
        if r["first"] is None:
            r["first"] = now
        r["last"] = now
        r["frames"] += frames
        if status:
            r["xruns"] += 1

    def output_callback(outdata, frames, time_info, status) -> None:  # noqa: ANN001
        now = time.perf_counter()
        r = results["output"]
        if r["first"] is None:
            r["first"] = now
        r["last"] = now
        r["frames"] += frames
        outdata.fill(0)
        if status:
            r["xruns"] += 1

    in_stream = None
    out_stream = None
    try:
        in_stream = common.sd.InputStream(
            device=in_index,
            channels=1,
            samplerate=args.sr,
            blocksize=blocksize,
            dtype="float32",
            latency="low",
            callback=input_callback,
        )
        out_stream = common.sd.OutputStream(
            device=out_index,
            channels=out_channels,
            samplerate=args.sr,
            blocksize=blocksize,
            dtype="float32",
            latency="low",
            callback=output_callback,
        )
        print(f"Running {duration_s:g} s soak (block {args.block_ms:g} ms)...")
        in_stream.start()
        out_stream.start()
        time.sleep(duration_s)
    except BaseException as exc:  # noqa: BLE001
        results["input"]["error"] = repr(exc)
        raise
    finally:
        for stream in (in_stream, out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

    for name in ("input", "output"):
        r = results[name]
        if r["first"] is None or r["last"] is None or r["last"] <= r["first"]:
            raise SystemExit(f"{name} stream produced no callbacks.")

    in_frames = results["input"]["frames"]
    out_frames = results["output"]["frames"]
    in_elapsed = results["input"]["last"] - results["input"]["first"]
    out_elapsed = results["output"]["last"] - results["output"]["first"]
    in_rate = in_frames / in_elapsed
    out_rate = out_frames / out_elapsed
    drift_ppm = (in_rate - out_rate) / out_rate * 1e6
    in_ppm = (in_rate - args.sr) / args.sr * 1e6
    out_ppm = (out_rate - args.sr) / args.sr * 1e6
    queue_rate = in_rate - out_rate  # samples/s added to an unmanaged queue
    queue_ms_per_min = queue_rate / args.sr * 1000.0 * 60.0
    queue_ms_per_hour = queue_ms_per_min * 60.0

    print()
    print("Clock drift soak result")
    print(f"  input frames:      {in_frames} in {in_elapsed:.2f} s -> {in_rate:.3f} Hz ({in_ppm:+.1f} ppm)")
    print(f"  output frames:     {out_frames} in {out_elapsed:.2f} s -> {out_rate:.3f} Hz ({out_ppm:+.1f} ppm)")
    print(f"  input xruns:       {results['input']['xruns']}")
    print(f"  output xruns:      {results['output']['xruns']}")
    print(f"  relative drift:    {drift_ppm:+.1f} ppm (input vs output)")
    print(f"  queue growth:      {queue_rate:+.2f} samples/s")
    print(f"  projected growth:  {queue_ms_per_min:+.2f} ms/min, {queue_ms_per_hour:+.1f} ms/hour")

    if not args.no_save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        common.save_json(
            args.out_dir / f"soak_{stamp}.json",
            {
                "input_device": common.describe_device(in_index),
                "output_device": common.describe_device(out_index),
                "sample_rate": args.sr,
                "duration_s": duration_s,
                "block_ms": args.block_ms,
                "input_frames": in_frames,
                "input_elapsed_s": in_elapsed,
                "input_rate_hz": in_rate,
                "input_ppm": in_ppm,
                "input_xruns": results["input"]["xruns"],
                "output_frames": out_frames,
                "output_elapsed_s": out_elapsed,
                "output_rate_hz": out_rate,
                "output_ppm": out_ppm,
                "output_xruns": results["output"]["xruns"],
                "relative_drift_ppm": drift_ppm,
                "queue_growth_samples_per_s": queue_rate,
                "queue_growth_ms_per_min": queue_ms_per_min,
                "queue_growth_ms_per_hour": queue_ms_per_hour,
            },
        )
        print(f"  saved:             {args.out_dir / f'soak_{stamp}.json'}")


if __name__ == "__main__":
    main()
