"""P0: record raw microphone and virtual-microphone output simultaneously.

Optionally launches the current `live.py` pipeline as a subprocess, then records
the raw mic and CABLE Output for the same interval and compares level, noise
floor, high-band content, and estimated delay.

Usage:
    python tools/loopback_capture.py --seconds 10 --pipeline
    python tools/loopback_capture.py --seconds 10          # pipeline already running
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def launch_pipeline(args: argparse.Namespace) -> tuple[subprocess.Popen, threading.Event, list[str]]:
    cmd = [
        sys.executable,
        str(HERE / "live.py"),
        "--out",
        common.CABLE_INPUT_NAME,
        "--sample",
        str(args.sample),
        "--threads",
        str(args.threads),
        "--precision",
        args.precision,
    ]
    if args.in_device is not None:
        cmd.extend(["--in", args.in_device])
    print("Launching pipeline:", " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    ready = threading.Event()
    lines: list[str] = []

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip())
            print(f"[live] {line.rstrip()}", flush=True)
            if "Model ready" in line:
                ready.set()

    threading.Thread(target=reader, daemon=True).start()
    return proc, ready, lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Record raw mic and virtual mic output simultaneously.")
    parser.add_argument("--seconds", type=float, default=10.0, help="Recording duration (default 10 s)")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--in", dest="in_device", default=None, help="Microphone device (default: system default)")
    parser.add_argument("--out", dest="out_device", default=common.CABLE_OUTPUT_NAME, help="Virtual mic capture device (default CABLE Output)")
    parser.add_argument("--pipeline", action="store_true", help="Launch live.py as a subprocess")
    parser.add_argument("--sample", type=Path, default=HERE / "voice.wav", help="Enrollment WAV for live.py")
    parser.add_argument("--threads", type=int, default=3, help="ONNX threads for live.py (default 3)")
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default="int8")
    parser.add_argument("--play-wav", type=Path, default=None, help="Optional WAV to play through speakers during capture")
    parser.add_argument("--play-device", default=None, help="Playback device for --play-wav (default: system default)")
    parser.add_argument("--play-gain-db", type=float, default=0.0, help="Gain applied to --play-wav (default 0 dB)")
    parser.add_argument("--play-seconds", type=float, default=None, help="Trim --play-wav to this many seconds")
    parser.add_argument("--save-dir", type=Path, default=Path("test-output/loopback_capture"))
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--list", action="store_true", help="List devices and exit")
    args = parser.parse_args()

    if args.list:
        common.list_devices()
        return

    mic_index = common.resolve_device(args.in_device, "input")
    cable_out_index = common.resolve_device(args.out_device, "input")
    print(f"Raw mic:      {common.describe_device(mic_index)}")
    print(f"Virtual mic:  {common.describe_device(cable_out_index)}")

    proc: subprocess.Popen | None = None
    ready: threading.Event | None = None
    lines: list[str] = []
    if args.pipeline:
        if not args.sample.exists():
            raise SystemExit(f"Enrollment file not found: {args.sample}\nRun: python enroll.py")
        proc, ready, lines = launch_pipeline(args)
        print("Waiting for pipeline to become ready...")
        deadline = time.time() + 90.0
        while not ready.is_set() and time.time() < deadline:
            if proc.poll() is not None:
                raise SystemExit("Pipeline exited before becoming ready:\n" + "\n".join(lines))
            time.sleep(0.1)
        if not ready.is_set():
            proc.terminate()
            raise SystemExit("Timed out waiting for pipeline to become ready.")
        time.sleep(0.5)

    play_thread: threading.Thread | None = None
    try:
        if args.play_wav is not None:
            if not args.play_wav.exists():
                raise SystemExit(f"Playback WAV not found: {args.play_wav}")
            play_signal, play_sr = common.read_wav(args.play_wav)
            if args.play_seconds is not None:
                play_signal = play_signal[: int(round(args.play_seconds * play_sr))]
            play_signal = play_signal * (10.0 ** (args.play_gain_db / 20.0))
            play_signal = common.resample_to(play_signal, play_sr, args.sr)
            play_index = common.resolve_device(args.play_device, "output")
            print(f"Playback:     {common.describe_device(play_index)} ({args.play_wav.name})")

            def play_worker() -> None:
                time.sleep(0.3)
                stereo = np.repeat(play_signal[:, None], 2, axis=1)
                common.sd.play(stereo, args.sr, device=play_index, blocking=True)

            play_thread = threading.Thread(target=play_worker, daemon=True)
            play_thread.start()

        print(f"Recording raw mic and CABLE Output for {args.seconds:g} s...")
        recordings, stats = common.record_streams(
            [mic_index, cable_out_index],
            seconds=args.seconds,
            sr=args.sr,
            channels=[1, 2],
        )
    finally:
        if play_thread is not None:
            common.sd.stop()
            play_thread.join(timeout=2.0)
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    raw = common.to_mono(recordings[0])
    processed = common.to_mono(recordings[1])

    raw_stats = common.speech_stats(raw, args.sr)
    proc_stats = common.speech_stats(processed, args.sr)
    raw_spec = common.spectrum_stats(raw, args.sr)
    proc_spec = common.spectrum_stats(processed, args.sr)
    wave_delay = common.estimate_delay(raw, processed, args.sr, max_lag_s=2.0)
    env_delay = common.envelope_delay(raw, processed, args.sr, frame_ms=10.0, max_lag_s=2.0)

    print()
    print("Raw mic vs virtual mic comparison")
    print(f"  {'metric':<28} {'raw mic':>14} {'virtual mic':>14}")
    rows = [
        ("overall RMS (dBFS)", raw_stats["overall_rms_dbfs"], proc_stats["overall_rms_dbfs"]),
        ("speech-active RMS (dBFS)", raw_stats["speech_active_rms_dbfs"], proc_stats["speech_active_rms_dbfs"]),
        ("noise floor (dBFS)", raw_stats["noise_floor_dbfs"], proc_stats["noise_floor_dbfs"]),
        ("active fraction", raw_stats["active_fraction"], proc_stats["active_fraction"]),
        ("peak (dBFS)", raw_stats["peak_dbfs"], proc_stats["peak_dbfs"]),
        ("true peak (dBTP)", raw_stats["true_peak_dbtp"], proc_stats["true_peak_dbtp"]),
        ("crest factor (dB)", raw_stats["crest_factor_db"], proc_stats["crest_factor_db"]),
        ("spectral centroid (Hz)", raw_spec["centroid_hz"], proc_spec["centroid_hz"]),
        ("high-band ratio (dB)", raw_spec["high_band_ratio_db"], proc_spec["high_band_ratio_db"]),
    ]
    for label, a, b in rows:
        print(f"  {label:<28} {a:>14.3f} {b:>14.3f}")
    print()
    print(f"  waveform delay:  {wave_delay['lag_ms']:+.2f} ms (corr {wave_delay['correlation']:.4f})")
    print(f"  envelope delay:  {env_delay['lag_ms']:+.2f} ms (corr {env_delay['correlation']:.4f})")
    print(f"  raw overflowed:  {stats[0]['overflowed']} blocks")
    print(f"  virt overflowed: {stats[1]['overflowed']} blocks")

    if not args.no_save:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        common.write_wav(args.save_dir / "raw_mic.wav", raw, args.sr)
        common.write_wav(args.save_dir / "virtual_mic.wav", processed, args.sr)
        common.save_json(
            args.save_dir / "report.json",
            {
                "raw_device": common.describe_device(mic_index),
                "virtual_device": common.describe_device(cable_out_index),
                "sample_rate": args.sr,
                "seconds": args.seconds,
                "pipeline_launched": bool(args.pipeline),
                "raw": {**raw_stats, **raw_spec},
                "virtual": {**proc_stats, **proc_spec},
                "waveform_delay": wave_delay,
                "envelope_delay": env_delay,
                "overflowed_blocks": [stats[0]["overflowed"], stats[1]["overflowed"]],
            },
        )
        print(f"  saved:           {args.save_dir}")


if __name__ == "__main__":
    main()
