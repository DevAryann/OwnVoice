"""Check microphone quality before recording the test set.

Records a short sample (after a warm-up discard) and reports level, DC offset,
low-frequency rumble, high-frequency/near-Nyquist energy, speech activity, and
warnings with suggested fixes.

Usage:
    python tools/check_mic.py
    python tools/check_mic.py --seconds 5 --device "Microphone Array"
    python tools/check_mic.py --list
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _band_energies_db(x: np.ndarray, sr: int) -> dict[str, float]:
    nfft = 8192
    if x.size < nfft:
        x = np.pad(x, (0, nfft - x.size))
    hop = nfft // 2
    window = np.hanning(nfft)
    power = np.zeros(nfft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, x.size - nfft + 1, hop):
        spec = np.fft.rfft(x[start : start + nfft].astype(np.float64) * window)
        power += spec.real**2 + spec.imag**2
        count += 1
    if count == 0:
        spec = np.fft.rfft(x[:nfft].astype(np.float64) * window)
        power = spec.real**2 + spec.imag**2
        count = 1
    power /= count
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    total = float(np.sum(power)) + 1e-30
    nyq = sr / 2.0
    bands = [
        ("0-80", 0.0, min(80.0, nyq)),
        ("80-300", 80.0, min(300.0, nyq)),
        ("300-8000", 300.0, min(8000.0, nyq)),
        ("8000-16000", 8000.0, min(16000.0, nyq)),
        ("16000-22000", 16000.0, min(22000.0, nyq)),
        ("22000-nyquist", 22000.0, nyq),
    ]
    out: dict[str, float] = {}
    for label, lo, hi in bands:
        if hi <= lo:
            continue
        energy = float(np.sum(power[(freqs >= lo) & (freqs < hi)]))
        out[label] = 10.0 * math.log10(energy / total + 1e-30)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Check microphone quality before recording.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Sample length (default 3 s)")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--device", default=None, help="Microphone name or index (default: system default)")
    parser.add_argument("--warmup", type=float, default=0.5, help="Warm-up discard seconds (default 0.5 s)")
    parser.add_argument("--out", type=Path, default=Path("test-output/mic_check/check.wav"))
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--list", action="store_true", help="List input devices and exit")
    args = parser.parse_args()

    if args.list:
        common.list_devices()
        return
    if args.seconds <= 0:
        raise SystemExit("--seconds must be positive.")

    index = common.resolve_device(args.device, "input")
    print(f"Microphone: {common.describe_device(index)}")
    print(f"Sample rate: {args.sr} Hz")
    print("Stay silent for the first second, then say a sentence normally.")
    print()

    blocksize = max(1, int(round(args.sr * 0.01)))
    chunks: list[np.ndarray] = []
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
            print("Recording check sample...", flush=True)
            start = time.perf_counter()
            while time.perf_counter() - start < args.seconds:
                block, overflowed = stream.read(blocksize)
                chunks.append(np.asarray(block[:, 0], dtype=np.float32).copy())
                if overflowed:
                    print("Input overflow: audio may have been dropped.", file=sys.stderr)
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
        print("\nStopped.", flush=True)

    if not chunks:
        raise SystemExit("No audio was recorded.")
    x = np.concatenate(chunks).astype(np.float32)
    duration = x.size / args.sr
    rms_db = common.rms_dbfs(x)
    peak_db = common.peak_dbfs(x)
    true_peak_db = common.true_peak_dbtp(x, args.sr)
    clipped = int(np.sum(np.abs(x) >= 0.999))
    dc = float(np.mean(x))
    nyquist = float(np.mean(x * ((-1.0) ** np.arange(x.size))))
    stats = common.speech_stats(x, args.sr)
    spec = common.spectrum_stats(x, args.sr)
    bands = _band_energies_db(x, args.sr)

    # Startup transient check: first 0.5 s vs the rest.
    first_n = min(x.size, int(0.5 * args.sr))
    first_rms = common.rms_dbfs(x[:first_n])
    rest_rms = common.rms_dbfs(x[first_n:]) if x.size > first_n else first_rms
    startup_transient = first_rms > rest_rms + 10.0

    print()
    print("Microphone check result")
    print(f"  duration:          {duration:.2f} s")
    print(f"  RMS:               {rms_db:.2f} dBFS")
    print(f"  peak:              {peak_db:.2f} dBFS")
    print(f"  true peak:         {true_peak_db:.2f} dBTP")
    print(f"  clipped samples:   {clipped}")
    print(f"  DC offset:         {dc:+.6f}")
    print(f"  Nyquist component: {nyquist:+.6f}")
    print(f"  speech-active RMS: {stats['speech_active_rms_dbfs']:.2f} dBFS")
    print(f"  noise floor:       {stats['noise_floor_dbfs']:.2f} dBFS")
    print(f"  active fraction:   {stats['active_fraction']:.2f}")
    print(f"  digital silence:   {stats['digital_silence_fraction']:.2f}")
    print(f"  spectral centroid: {spec['centroid_hz']:.0f} Hz")
    print(f"  high-band (>=8k):  {spec['high_band_ratio_db']:.2f} dB")
    print("  band energy ratios (dB relative to total):")
    for label, value in bands.items():
        print(f"    {label:<16} {value:7.2f}")

    warnings: list[str] = []
    if clipped > 0 or peak_db > -1.0:
        warnings.append("too hot / clipping - lower mic gain")
    elif rms_db < -45.0:
        warnings.append("very quiet - raise mic gain or move closer")
    if abs(dc) > 0.001:
        warnings.append("DC offset detected - check mic/driver or disable audio enhancements")
    if bands.get("22000-nyquist", -240.0) > -20.0:
        warnings.append(
            "strong near-Nyquist energy (22-24 kHz) - likely driver/mic issue or high-frequency noise"
        )
    if spec["high_band_ratio_db"] > -10.0:
        warnings.append("most energy is above 8 kHz - high-frequency noise or driver artifact")
    if bands.get("0-80", -240.0) > -10.0:
        warnings.append("strong low-frequency rumble/DC - move mic away from desk/vents")
    if stats["digital_silence_fraction"] > 0.5:
        warnings.append("large digital-silence fraction - mic may have a noise gate")
    if startup_transient:
        warnings.append(
            f"startup transient detected (first 0.5 s {first_rms:.1f} dBFS vs rest {rest_rms:.1f} dBFS)"
        )

    print()
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
        print()
        print("Suggested checks:")
        print("  - Disable Windows audio enhancements / Realtek Audio Console effects / FxSound / Nahimic.")
        print("  - Sound Control Panel -> Recording -> Microphone -> Properties -> Advanced:")
        print("    uncheck exclusive mode and disable AGC/noise suppression if present.")
        print("  - Try another microphone or USB port; check for nearby high-frequency noise.")
        print("  - Run with --device <name> to test a different input.")
    else:
        print("No major issues detected. Levels and spectrum look usable.")

    if not args.no_save:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        common.write_wav(args.out, x, args.sr)
        common.save_json(
            args.out.with_suffix(".json"),
            {
                "file": str(args.out),
                "device": common.describe_device(index),
                "sample_rate": args.sr,
                "duration_s": duration,
                "rms_dbfs": rms_db,
                "peak_dbfs": peak_db,
                "true_peak_dbtp": true_peak_db,
                "clipped_samples": clipped,
                "dc_offset": dc,
                "nyquist_component": nyquist,
                "speech_active_rms_dbfs": stats["speech_active_rms_dbfs"],
                "noise_floor_dbfs": stats["noise_floor_dbfs"],
                "active_fraction": stats["active_fraction"],
                "digital_silence_fraction": stats["digital_silence_fraction"],
                "spectral_centroid_hz": spec["centroid_hz"],
                "high_band_ratio_db": spec["high_band_ratio_db"],
                "band_energies_db": bands,
                "startup_transient": startup_transient,
                "warnings": warnings,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
