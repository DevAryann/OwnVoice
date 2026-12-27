"""Record a clean 48 kHz raw microphone WAV for offline evaluation.

This records the raw microphone directly (no VoxLock, no DSP, no gain) and
writes a 16-bit PCM WAV plus a JSON sidecar with level/device metadata.

Usage:
    python tools/record_raw.py --seconds 30 --out test-output/raw/raw.wav
    python tools/record_raw.py --seconds 60 --out test-output/raw/raw_far.wav --note "1.5 m, quiet room"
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
    parser = argparse.ArgumentParser(description="Record a clean 48 kHz raw microphone WAV.")
    parser.add_argument("--out", type=Path, default=Path("test-output/raw/raw.wav"), help="Output WAV path")
    parser.add_argument("--seconds", type=float, default=30.0, help="Recording length (default 30 s)")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--device", default=None, help="Microphone name or index (default: system default)")
    parser.add_argument("--countdown", type=float, default=3.0, help="Countdown before recording (default 3 s)")
    parser.add_argument(
        "--warmup",
        type=float,
        default=0.5,
        help="Discard this many seconds after opening the mic to skip startup transients (default 0.5 s)",
    )
    parser.add_argument("--note", default="", help="Optional note stored in the JSON sidecar")
    parser.add_argument("--list", action="store_true", help="List input devices and exit")
    args = parser.parse_args()

    if args.list:
        common.list_devices()
        return
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive.")

    index = common.resolve_device(args.device, "input")
    dev = common.sd.query_devices(index)
    print(f"Microphone: {common.describe_device(index)}")
    print(f"Output:     {args.out}")
    print()
    print("Recording tips:")
    print("  - Use the same mic, room, and distance you will use for live calls.")
    print("  - Stay silent for the first ~2 seconds (room tone) and last ~2 seconds.")
    print("  - Speak normally; do not whisper or shout. Read a fixed passage.")
    print("  - Target peak around -6 to -3 dBFS, RMS around -25 to -18 dBFS.")
    print("  - Disable app/Windows noise suppression or AGC on the mic if possible.")
    print()

    blocksize = max(1, int(round(args.sr * 0.01)))  # 10 ms
    chunks: list[np.ndarray] = []
    start = time.perf_counter()
    last_report = start
    try:
        with common.sd.InputStream(
            device=index,
            channels=1,
            samplerate=args.sr,
            blocksize=blocksize,
            dtype="float32",
            latency="low",
        ) as stream:
            if args.warmup > 0:
                print("Warming up microphone...", flush=True)
                common.discard_warmup(stream, args.sr, blocksize, args.warmup)
            for count in range(int(args.countdown), 0, -1):
                print(f"Starting in {count}...", flush=True)
                time.sleep(1.0)
            print("Recording. Speak normally. Ctrl+C to stop early.", flush=True)
            start = time.perf_counter()
            last_report = start
            while True:
                elapsed = time.perf_counter() - start
                if elapsed >= args.seconds:
                    break
                block, overflowed = stream.read(blocksize)
                mono = np.asarray(block[:, 0], dtype=np.float32).copy()
                chunks.append(mono)
                if overflowed:
                    print("Input overflow: audio may have been dropped.", file=sys.stderr)
                now = time.perf_counter()
                if now - last_report >= 1.0:
                    recent = np.concatenate(chunks[-100:]) if chunks else mono
                    print(
                        f"  {now - start:5.1f}s / {args.seconds:g}s  "
                        f"level {common.rms_dbfs(recent):6.1f} dBFS RMS, "
                        f"peak {common.peak_dbfs(recent):6.1f} dBFS",
                        flush=True,
                    )
                    last_report = now
    except common.sd.PortAudioError as exc:
        print(f"\nAudio device error: {exc}", file=sys.stderr)
        print(
            "The microphone may have been disconnected, taken by another app, "
            "or the audio service restarted.",
            file=sys.stderr,
        )
        print(
            "Check the mic connection, close apps using it, or run --list "
            "and pass --device <name>.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("\nStopped early.", flush=True)

    if not chunks:
        raise SystemExit("No audio was recorded.")
    recording = np.concatenate(chunks).astype(np.float32)
    duration = recording.size / args.sr
    rms_db = common.rms_dbfs(recording)
    peak_db = common.peak_dbfs(recording)
    true_peak_db = common.true_peak_dbtp(recording, args.sr)
    clipped = int(np.sum(np.abs(recording) >= 0.999))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    common.write_wav(args.out, recording, args.sr)
    common.save_json(
        args.out.with_suffix(".json"),
        {
            "file": str(args.out),
            "device": common.describe_device(index),
            "sample_rate": args.sr,
            "channels": 1,
            "duration_s": duration,
            "rms_dbfs": rms_db,
            "peak_dbfs": peak_db,
            "true_peak_dbtp": true_peak_db,
            "clipped_samples": clipped,
            "note": args.note,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    )

    print()
    print("Recording complete")
    print(f"  file:        {args.out}")
    print(f"  duration:    {duration:.2f} s")
    print(f"  RMS:         {rms_db:.2f} dBFS")
    print(f"  peak:        {peak_db:.2f} dBFS")
    print(f"  true peak:   {true_peak_db:.2f} dBTP")
    print(f"  clipped:     {clipped} samples")
    print(f"  sidecar:     {args.out.with_suffix('.json')}")

    if clipped > 0 or peak_db > -1.0:
        print("WARNING: recording is too hot / clipping. Lower mic gain and re-record.")
    elif peak_db < -12.0 or rms_db < -40.0:
        print("WARNING: recording is very quiet. Raise mic gain or move closer and re-record.")
    elif rms_db > -15.0:
        print("WARNING: recording is very loud. Lower mic gain slightly.")
    else:
        print("Levels look good for evaluation.")


if __name__ == "__main__":
    main()
