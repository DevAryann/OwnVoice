"""Record the voice sample VoxLock uses to recognize you.

Usage:
    python enroll.py
    python enroll.py --list
    python enroll.py --device "Microphone Array" --seconds 10
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 16000
HERE = Path(__file__).resolve().parent


def list_inputs() -> None:
    print("Input devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            api = sd.query_hostapis(dev["hostapi"])["name"]
            print(f"  [{i:2d}] {dev['name']}  ({api})")


def resolve_input(query: str | None) -> int:
    devices = sd.query_devices()
    if query is None:
        index = sd.default.device[0]
        if index is None or index < 0:
            raise SystemExit("No default input device found. Run with --list, then pass --device.")
        return int(index)

    if query.isdigit():
        index = int(query)
        if devices[index]["max_input_channels"] < 1:
            raise SystemExit(f"Device {index} is not an input device.")
        return index

    api_order = {"MME": 0, "Windows DirectSound": 1, "Windows WASAPI": 2}
    matches = [
        (i, dev)
        for i, dev in enumerate(devices)
        if dev["max_input_channels"] > 0 and query.lower() in dev["name"].lower()
    ]
    if not matches:
        raise SystemExit(f'No input device name contains "{query}". Run with --list.')
    matches.sort(
        key=lambda item: (
            api_order.get(sd.query_hostapis(item[1]["hostapi"])["name"], 9),
            item[0],
        )
    )
    return matches[0][0]


def write_wav(path: Path, samples: np.ndarray) -> None:
    """Write mono 16 kHz float audio as a 16-bit PCM WAV."""
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a clean voice sample.")
    parser.add_argument("--device", help="Input device name or index (default: system default microphone)")
    parser.add_argument("--seconds", type=float, default=10.0, help="Recording length (default: 10)")
    parser.add_argument("--out", type=Path, default=HERE / "voice.wav", help="Output WAV path")
    parser.add_argument("--list", action="store_true", help="List input devices and exit")
    args = parser.parse_args()

    if args.list:
        list_inputs()
        return

    if not 4.0 <= args.seconds <= 60.0:
        raise SystemExit("--seconds must be between 4 and 60.")
    if args.seconds < 6.0:
        print("Note: 8-12 seconds gives VoxLock better material to choose your clearest 3 seconds.")

    index = resolve_input(args.device)
    dev = sd.query_devices(index)
    print(f"Input: [{index}] {dev['name']}")

    for count in (3, 2, 1):
        print(f"Starting in {count}...")
        time.sleep(1)

    print(f"Recording {args.seconds:g} seconds. Speak normally, at your usual distance from the mic.")
    print("Read something aloud; don't whisper, shout, or move around.")
    try:
        recording = sd.rec(
            int(round(args.seconds * SR)),
            samplerate=SR,
            channels=1,
            dtype="float32",
            device=index,
        )
        sd.wait()
    except Exception as exc:
        raise SystemExit(f"Could not record audio: {exc}") from exc

    samples = np.asarray(recording, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(samples**2)))
    peak = float(np.max(np.abs(samples)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_wav(args.out, samples)

    print(f"Saved: {args.out}")
    print(f"Level: RMS {rms:.3f}, peak {peak:.3f}")
    if rms < 0.01 or peak < 0.05:
        print("WARNING: the recording is very quiet. Pick a closer mic or raise input volume and re-record.")
    if peak > 0.99:
        print("WARNING: the recording clipped. Lower input volume or move back slightly and re-record.")
    print("Next: python live.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
