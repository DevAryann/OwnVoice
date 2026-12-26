"""P0: verify the VB-CABLE loopback route at 48 kHz.

Plays a known white-noise test signal into CABLE Input and records CABLE Output
simultaneously, then reports level, correlation, and loopback latency.

Usage:
    python tools/loopback_test.py
    python tools/loopback_test.py --seconds 3 --save-dir test-output/loopback_test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify VB-CABLE loopback at 48 kHz.")
    parser.add_argument("--seconds", type=float, default=2.0, help="Test signal duration (default 2 s)")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--out", default=common.CABLE_INPUT_NAME, help="Playback device (default CABLE Input)")
    parser.add_argument("--in", dest="in_device", default=common.CABLE_OUTPUT_NAME, help="Capture device (default CABLE Output)")
    parser.add_argument("--save-dir", type=Path, default=Path("test-output/loopback_test"))
    parser.add_argument("--no-save", action="store_true", help="Do not write WAV/JSON files")
    parser.add_argument("--list", action="store_true", help="List devices and exit")
    args = parser.parse_args()

    if args.list:
        common.list_devices()
        return

    out_index = common.resolve_device(args.out, "output")
    in_index = common.resolve_device(args.in_device, "input")
    print(f"Playback: {common.describe_device(out_index)}")
    print(f"Capture:  {common.describe_device(in_index)}")

    out_dev = common.sd.query_devices(out_index)
    in_dev = common.sd.query_devices(in_index)
    out_channels = 2 if out_dev["max_output_channels"] >= 2 else 1
    in_channels = 2 if in_dev["max_input_channels"] >= 2 else 1

    rng = np.random.default_rng(0)
    n = int(round(args.seconds * args.sr))
    signal = rng.standard_normal(n).astype(np.float32)
    signal *= 0.1 / max(common.rms(signal), 1e-12)  # -20 dBFS RMS

    print(f"Playing {args.seconds:g} s of white noise at -20 dBFS RMS...")
    t0 = time.perf_counter()
    recorded, stats = common.play_and_record(
        signal,
        out_device=out_index,
        in_device=in_index,
        sr=args.sr,
        out_channels=out_channels,
        in_channels=in_channels,
        tail_seconds=1.0,
    )
    elapsed = time.perf_counter() - t0
    rec_mono = common.to_mono(recorded)

    delay = common.estimate_delay(signal, rec_mono, args.sr, max_lag_s=1.0)
    # The recorded buffer starts when the reader starts; the writer starts later.
    # Subtract that known start offset to report the actual loopback latency.
    start_offset_ms = stats.get("start_offset_s", 0.0) * 1000.0
    loopback_lag_ms = delay["lag_ms"] - start_offset_ms
    loopback_lag_samples = int(round(loopback_lag_ms * args.sr / 1000.0))

    # Measure level over the aligned signal region, excluding the tail silence.
    lag_samples = delay["lag_samples"]
    if lag_samples >= 0:
        aligned = rec_mono[lag_samples : lag_samples + signal.size]
    else:
        aligned = rec_mono[: max(0, signal.size + lag_samples)]
    if aligned.size == 0:
        aligned = rec_mono
    rec_rms = common.rms_dbfs(aligned)
    rec_peak = common.peak_dbfs(aligned)
    rec_tp = common.true_peak_dbtp(aligned, args.sr)

    passed = (
        rec_rms > -60.0
        and abs(delay["correlation"]) > 0.5
        and abs(loopback_lag_ms) < 500.0
    )

    print()
    print("VB-CABLE loopback result")
    print(f"  recorded frames:   {stats['frames']} ({stats['frames'] / args.sr:.2f} s)")
    print(f"  overflowed blocks: {stats['overflowed']}")
    print(f"  received RMS:      {rec_rms:.2f} dBFS")
    print(f"  received peak:     {rec_peak:.2f} dBFS")
    print(f"  received true peak:{rec_tp:.2f} dBTP")
    print(f"  correlation:       {delay['correlation']:.4f}")
    print(f"  raw lag:           {delay['lag_ms']:.2f} ms (includes {start_offset_ms:.2f} ms start offset)")
    print(f"  loopback lag:      {loopback_lag_ms:.2f} ms ({loopback_lag_samples} samples)")
    print(f"  wall time:         {elapsed:.2f} s")
    print(f"  RESULT:            {'PASS' if passed else 'FAIL'}")

    if not args.no_save:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        common.write_wav(args.save_dir / "played.wav", signal, args.sr)
        common.write_wav(args.save_dir / "recorded.wav", recorded, args.sr)
        common.save_json(
            args.save_dir / "report.json",
            {
                "playback_device": common.describe_device(out_index),
                "capture_device": common.describe_device(in_index),
                "sample_rate": args.sr,
                "seconds": args.seconds,
                "received_rms_dbfs": rec_rms,
                "received_peak_dbfs": rec_peak,
                "received_true_peak_dbtp": rec_tp,
                "correlation": delay["correlation"],
                "raw_lag_ms": delay["lag_ms"],
                "raw_lag_samples": delay["lag_samples"],
                "start_offset_ms": start_offset_ms,
                "lag_ms": loopback_lag_ms,
                "lag_samples": loopback_lag_samples,
                "overflowed_blocks": stats["overflowed"],
                "passed": passed,
            },
        )
        print(f"  saved:             {args.save_dir}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
