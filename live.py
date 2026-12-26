"""Route your microphone through VoxLock target-speaker extraction to a virtual microphone.

Run:
    python live.py                           # -> VB-CABLE ("CABLE Input")
    python live.py --out "Speakers"          # test on your speakers (use headphones)
    python live.py --list                    # list output devices
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import voxlock

HERE = Path(__file__).resolve().parent
SR = 16000
BLOCK = 640  # 40 ms


def list_outputs() -> None:
    print("Output devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api = sd.query_hostapis(dev["hostapi"])["name"]
            print(f"  [{i:2d}] {dev['name']}  ({api})")


def resolve_device(query: str | None, kind: str) -> int:
    """Find an input or output device by index or name substring."""
    devices = sd.query_devices()
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"

    if query is None:
        if kind == "output":
            raise SystemExit("No output device was selected.")
        index = sd.default.device[0]
        if index is None or index < 0:
            raise SystemExit("No default input device. Run with --list and pass --in.")
        return int(index)

    if query.isdigit():
        index = int(query)
        if devices[index][channels_key] < 1:
            raise SystemExit(f"Device {index} is not an {kind} device.")
        return index

    api_order = {"MME": 0, "Windows DirectSound": 1, "Windows WASAPI": 2}
    matches = [
        (i, dev)
        for i, dev in enumerate(devices)
        if dev[channels_key] > 0 and query.lower() in dev["name"].lower()
    ]
    if not matches:
        label = "input" if kind == "input" else "output"
        raise SystemExit(f'No {label} device name contains "{query}". Run with --list.')
    # Prefer MME/DirectSound because they let PortAudio handle sample-rate and mono/stereo conversion.
    matches.sort(
        key=lambda item: (
            api_order.get(sd.query_hostapis(item[1]["hostapi"])["name"], 9),
            item[0],
        )
    )
    return matches[0][0]


def speakers(mono: np.ndarray, channels: int) -> np.ndarray:
    """Turn a mono block into the channel layout the output stream expects."""
    mono = np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)
    return np.repeat(mono[:, None], channels, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live own-voice-only virtual microphone using VoxLock.")
    parser.add_argument("--in", dest="in_device", help="Microphone name or index (default: system default)")
    parser.add_argument(
        "--out",
        dest="out_device",
        default="CABLE Input",
        help='Output device name or index (default: "CABLE Input" from VB-CABLE)',
    )
    parser.add_argument("--sample", type=Path, default=HERE / "voice.wav", help="Enrollment WAV from enroll.py")
    parser.add_argument("--threads", type=int, default=3, help="ONNX Runtime CPU threads (default: 3)")
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default="int8")
    parser.add_argument("--list", action="store_true", help="List output devices and exit")
    args = parser.parse_args()

    if args.list:
        list_outputs()
        return

    if not args.sample.exists():
        raise SystemExit(f"Enrollment file not found: {args.sample}\nRun: python enroll.py")
    if args.threads < 1:
        raise SystemExit("--threads must be at least 1.")

    sample = voxlock.load_audio(str(args.sample))
    if len(sample) < 3 * SR:
        raise SystemExit("The enrollment sample must be at least 3 seconds; 8-12 seconds is recommended.")

    in_index = resolve_device(args.in_device, "input")
    out_index = resolve_device(args.out_device, "output")
    in_dev = sd.query_devices(in_index)
    out_dev = sd.query_devices(out_index)
    out_channels = 1 if out_dev["max_output_channels"] == 1 else 2

    print(f"Microphone: [{in_index}] {in_dev['name']}")
    print(f"Output:     [{out_index}] {out_dev['name']} ({out_channels} ch)")
    print("Loading VoxLock (the first run downloads about 74 MB)...", flush=True)

    model = voxlock.VoxLock(precision=args.precision, threads=args.threads)
    stream = model.stream(sample)
    print("Model ready. Ctrl+C to stop.", flush=True)

    pending = np.zeros(0, dtype=np.float32)
    try:
        with (
            sd.InputStream(
                device=in_index,
                channels=1,
                samplerate=SR,
                blocksize=BLOCK,
                dtype="float32",
                latency="low",
            ) as mic,
            sd.OutputStream(
                device=out_index,
                channels=out_channels,
                samplerate=SR,
                blocksize=BLOCK,
                dtype="float32",
                latency="low",
            ) as out,
        ):
            print("Running. Speak normally; other voices should disappear from the virtual mic.", flush=True)
            try:
                while True:
                    block, overflowed = mic.read(BLOCK)
                    if overflowed:
                        print("Input overflow: audio may have been dropped.", file=sys.stderr)
                    x = np.asarray(block[:, 0], dtype=np.float32)
                    y = np.asarray(stream.push(x), dtype=np.float32).reshape(-1)
                    if y.size:
                        pending = np.concatenate([pending, y])
                    while pending.size >= BLOCK:
                        out.write(speakers(pending[:BLOCK], out_channels))
                        pending = pending[BLOCK:]
            except KeyboardInterrupt:
                pass

            # Drain the model and write what it still holds while the output is open.
            try:
                tail = np.asarray(stream.flush(), dtype=np.float32).reshape(-1)
                if tail.size:
                    pending = np.concatenate([pending, tail])
                while pending.size >= BLOCK:
                    out.write(speakers(pending[:BLOCK], out_channels))
                    pending = pending[BLOCK:]
                if pending.size:
                    padded = np.pad(pending, (0, BLOCK - pending.size))
                    out.write(speakers(padded, out_channels))
            except Exception as flush_exc:
                print(f"\nCould not flush the last audio block: {flush_exc}", file=sys.stderr)
    except Exception as exc:
        print(f"\nAudio error: {exc}", file=sys.stderr)
        print("Check that VB-CABLE is installed and that the selected devices are available.", file=sys.stderr)
        print("Use --list to see device names, or --out Speakers to test without VB-CABLE.", file=sys.stderr)
        raise SystemExit(1) from exc

    print("\nStopped.")


if __name__ == "__main__":
    main()
