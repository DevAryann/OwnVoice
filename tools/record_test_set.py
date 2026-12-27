"""Guided recorder for the OwnVoice raw test set.

Prompts you through each recording condition, records a 48 kHz mono raw
microphone WAV, checks levels, and lets you keep/retake/skip each take.

Usage:
    python tools/record_test_set.py --list
    python tools/record_test_set.py --set quick
    python tools/record_test_set.py --set baseline
    python tools/record_test_set.py --set full
    python tools/record_test_set.py --only raw_lone_near,raw_overlap_0db
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PASSAGE = (
    "The quick brown fox jumps over the lazy dog. "
    "Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump. "
    "The five boxing wizards jump quickly. "
    "She sells seashells by the seashore. "
    "Peter Piper picked a peck of pickled peppers. "
    "A proper copper coffee pot. "
    "Red lorry, yellow lorry. "
    "Unique New York. "
    "The sixth sheikh's sixth sheep's sick."
)

SIBILANCE_PASSAGE = (
    "She sells seashells by the seashore. "
    "The sixth sheikh's sixth sheep's sick. "
    "Sally sells shiny silver shoes. "
    "Fresh French fried fish. "
    "Six slippery snails slid slowly seaward. "
    "The sun shines on the shop signs. "
    "Crisp crusts crackle crunchily. "
    "A skunk sat on a stump and thunk the stump stunk."
)


@dataclass
class Phase:
    duration_s: float
    prompt: str
    speak: bool = True


@dataclass
class RecordingSpec:
    name: str
    title: str
    purpose: str
    setup: str
    phases: list[Phase]
    sets: list[str] = field(default_factory=list)
    passage: str = PASSAGE

    @property
    def total_seconds(self) -> float:
        return sum(p.duration_s for p in self.phases)


def _lone_phases(speech_s: float = 20.0) -> list[Phase]:
    return [
        Phase(2.0, "Stay silent - room tone", speak=False),
        Phase(speech_s, "Speak now - read the passage normally", speak=True),
        Phase(2.0, "Stay silent - room tone", speak=False),
    ]


def _overlap_phases() -> list[Phase]:
    return [
        Phase(2.0, "Stay silent - room tone", speak=False),
        Phase(8.0, "Speak now - target speech over the other voice", speak=True),
        Phase(5.0, "Stay silent - let the other voice speak alone (leakage test)", speak=False),
        Phase(8.0, "Speak now - target speech over the other voice", speak=True),
        Phase(2.0, "Stay silent", speak=False),
    ]


def build_specs() -> list[RecordingSpec]:
    return [
        RecordingSpec(
            name="raw_lone_near",
            title="Lone target - near (baseline)",
            purpose="Baseline target preservation, level, noise floor, and A/B listening.",
            setup=(
                "Sit at your usual close distance (~0.5 m / arm's length) from the mic. "
                "Quiet room; no other voices, TV, or music."
            ),
            phases=_lone_phases(),
            sets=["quick", "baseline", "full", "levels"],
        ),
        RecordingSpec(
            name="raw_lone_far",
            title="Lone target - far",
            purpose="Near/far level stability and AGC behavior.",
            setup=(
                "Move to ~1.5–2 m from the mic in the same room. "
                "Keep speaking at a normal level."
            ),
            phases=_lone_phases(),
            sets=["baseline", "full", "levels"],
        ),
        RecordingSpec(
            name="raw_overlap_0db",
            title="Overlap - similar level (0 dB)",
            purpose="Leakage and target preservation with a competing voice at a similar level.",
            setup=(
                "Start another speaker or TV/podcast so it is about as loud as your voice at the mic. "
                "You will speak, then stay silent while the other voice continues, then speak again."
            ),
            phases=_overlap_phases(),
            sets=["quick", "baseline", "full", "overlap"],
        ),
        RecordingSpec(
            name="raw_overlap_plus6",
            title="Overlap - interferer ~6 dB louder",
            purpose="Hard overlap / leakage when the other voice is louder than you.",
            setup=(
                "Make the other voice/TV clearly louder than your voice at the mic (about +6 dB). "
                "Keep it playing through the target-silent phase."
            ),
            phases=_overlap_phases(),
            sets=["full", "overlap"],
        ),
        RecordingSpec(
            name="raw_overlap_minus6",
            title="Overlap - interferer ~6 dB quieter",
            purpose="Easy overlap / target preservation when you are louder.",
            setup=(
                "Make the other voice/TV quieter than your voice at the mic (about -6 dB). "
                "Keep it playing through the target-silent phase."
            ),
            phases=_overlap_phases(),
            sets=["full", "overlap"],
        ),
        RecordingSpec(
            name="raw_tv_overlap",
            title="Overlap - TV/podcast in room",
            purpose="Realistic media interference; leakage and target preservation.",
            setup=(
                "Play a TV show, podcast, or video in the room at a normal listening level. "
                "Include a section where only the TV speaks."
            ),
            phases=_overlap_phases(),
            sets=["full", "overlap"],
        ),
        RecordingSpec(
            name="raw_turn_taking",
            title="Long turn-taking",
            purpose="Long-call behavior, AGC/expander, pauses, and turn-taking.",
            setup=(
                "Have another speaker or TV/podcast alternate with you. "
                "Speak for ~15 s, then stay silent while the other voice speaks for ~5 s; repeat."
            ),
            phases=[
                Phase(2.0, "Stay silent - room tone", speak=False),
                Phase(15.0, "Speak now - target speech", speak=True),
                Phase(5.0, "Stay silent - other voice speaks", speak=False),
                Phase(15.0, "Speak now - target speech", speak=True),
                Phase(5.0, "Stay silent - other voice speaks", speak=False),
                Phase(15.0, "Speak now - target speech", speak=True),
                Phase(2.0, "Stay silent", speak=False),
            ],
            sets=["full", "overlap"],
        ),
        RecordingSpec(
            name="raw_noise",
            title="Noise - fan/keyboard/street",
            purpose="Robustness to steady/impulsive background noise.",
            setup=(
                "Turn on a fan, type on the keyboard, or play street noise at a realistic level. "
                "Speak normally over it."
            ),
            phases=[
                Phase(2.0, "Stay silent - noise floor", speak=False),
                Phase(20.0, "Speak now - read the passage over the noise", speak=True),
                Phase(2.0, "Stay silent - noise floor", speak=False),
            ],
            sets=["full", "noise"],
        ),
        RecordingSpec(
            name="raw_quiet",
            title="Quiet speech",
            purpose="AGC/level stability for soft speech.",
            setup=(
                "Same close distance as baseline. Speak more softly than normal, "
                "but do not whisper."
            ),
            phases=[
                Phase(2.0, "Stay silent", speak=False),
                Phase(15.0, "Speak now - softly, not whispering", speak=True),
                Phase(2.0, "Stay silent", speak=False),
            ],
            sets=["full", "levels"],
        ),
        RecordingSpec(
            name="raw_loud",
            title="Loud speech",
            purpose="AGC/limiter behavior for loud speech.",
            setup=(
                "Same close distance. Speak louder than normal, but do not shout or clip."
            ),
            phases=[
                Phase(2.0, "Stay silent", speak=False),
                Phase(15.0, "Speak now - louder, not shouting", speak=True),
                Phase(2.0, "Stay silent", speak=False),
            ],
            sets=["full", "levels"],
        ),
        RecordingSpec(
            name="raw_sibilance",
            title="Sibilance / high-band test",
            purpose="Evaluate presence EQ and future high-band/BWE experiments.",
            setup=(
                "Same close distance, quiet room. Read the sibilance sentences clearly."
            ),
            phases=[
                Phase(2.0, "Stay silent", speak=False),
                Phase(15.0, "Speak now - read the sibilance sentences", speak=True),
                Phase(2.0, "Stay silent", speak=False),
            ],
            sets=["full", "sibilance"],
            passage=SIBILANCE_PASSAGE,
        ),
        RecordingSpec(
            name="raw_other_day",
            title="Enrollment drift - another day",
            purpose="Check enrollment drift across days.",
            setup=(
                "Record this on another day with the same mic/room/position as baseline. "
                "Skip it today if you are recording everything in one session."
            ),
            phases=_lone_phases(),
            sets=["full", "drift"],
        ),
        RecordingSpec(
            name="raw_other_mic",
            title="Other microphone (headset/laptop)",
            purpose="Check robustness across microphones; re-enroll if using this mic live.",
            setup=(
                "Use a different microphone (e.g. headset or laptop mic) at its normal distance. "
                "Skip it if you only have one microphone."
            ),
            phases=_lone_phases(),
            sets=["full", "drift"],
        ),
    ]


def _record_phases(stream, phases: list[Phase], sr: int, blocksize: int, passage: str) -> np.ndarray:
    total = sum(p.duration_s for p in phases)
    chunks: list[np.ndarray] = []
    start = time.perf_counter()
    phase_idx = 0
    phase_end = phases[0].duration_s
    print(f"  [{phases[0].prompt}]", flush=True)
    if phases[0].speak:
        print(f"  Passage: {passage}", flush=True)
    last_report = start
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= total:
            break
        block, overflowed = stream.read(blocksize)
        chunks.append(np.asarray(block[:, 0], dtype=np.float32).copy())
        if overflowed:
            print("  Input overflow: audio may have been dropped.", file=sys.stderr)
        elapsed = time.perf_counter() - start
        while phase_idx < len(phases) and elapsed >= phase_end:
            phase_idx += 1
            if phase_idx < len(phases):
                phase_end += phases[phase_idx].duration_s
                print(f"  [{phases[phase_idx].prompt}]", flush=True)
                if phases[phase_idx].speak:
                    print(f"  Passage: {passage}", flush=True)
        if elapsed - last_report >= 1.0:
            recent = np.concatenate(chunks[-100:]) if chunks else np.zeros(1, np.float32)
            print(
                f"    {elapsed:5.1f}s / {total:g}s  "
                f"RMS {common.rms_dbfs(recent):6.1f} dBFS  "
                f"peak {common.peak_dbfs(recent):6.1f} dBFS",
                flush=True,
            )
            last_report = elapsed
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def _level_warnings(rms_db: float, peak_db: float, clipped: int) -> list[str]:
    warnings: list[str] = []
    if clipped > 0 or peak_db > -1.0:
        warnings.append("too hot / clipping - lower mic gain and retake")
    elif peak_db < -12.0 or rms_db < -40.0:
        warnings.append("very quiet - raise mic gain or move closer and retake")
    elif rms_db > -15.0:
        warnings.append("very loud - lower mic gain slightly")
    return warnings


def main() -> None:
    parser = argparse.ArgumentParser(description="Guided recorder for the OwnVoice raw test set.")
    parser.add_argument("--out-dir", type=Path, default=Path("test-output/recordings"))
    parser.add_argument("--device", default=None, help="Microphone name or index (default: system default)")
    parser.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000)")
    parser.add_argument("--countdown", type=float, default=3.0, help="Countdown before each take (default 3 s)")
    parser.add_argument(
        "--warmup",
        type=float,
        default=0.5,
        help="Discard this many seconds after opening the mic to skip startup transients (default 0.5 s)",
    )
    parser.add_argument(
        "--set",
        dest="set_name",
        choices=["quick", "baseline", "full", "overlap", "noise", "levels", "sibilance", "drift"],
        default="baseline",
        help="Which recording set to run (default baseline)",
    )
    parser.add_argument("--only", default=None, help="Comma-separated recording names to run")
    parser.add_argument("--skip-existing", action="store_true", help="Skip recordings whose WAV already exists")
    parser.add_argument("--list", action="store_true", help="List all recordings and exit")
    args = parser.parse_args()

    specs = build_specs()
    if args.list:
        print("Available recordings:")
        for spec in specs:
            print(
                f"  {spec.name:<22} {spec.total_seconds:5.1f}s  "
                f"sets={','.join(spec.sets)}  {spec.title}"
            )
        print()
        print("Sets: quick, baseline, full, overlap, noise, levels, sibilance, drift")
        return

    if args.only:
        wanted = [name.strip() for name in args.only.split(",") if name.strip()]
        by_name = {s.name: s for s in specs}
        missing = [name for name in wanted if name not in by_name]
        if missing:
            raise SystemExit(f"Unknown recording name(s): {', '.join(missing)}. Use --list.")
        selected = [by_name[name] for name in wanted]
    else:
        selected = [s for s in specs if args.set_name in s.sets]
    if not selected:
        raise SystemExit("No recordings selected.")

    index = common.resolve_device(args.device, "input")
    print(f"Microphone: {common.describe_device(index)}")
    print(f"Output dir: {args.out_dir}")
    print(f"Selected:   {len(selected)} recording(s), ~{sum(s.total_seconds for s in selected):.0f}s total")
    print()
    print("General tips:")
    print("  - Use the same mic, room, and distance as live calls.")
    print("  - Stay silent for the first ~2 s (room tone) and last ~2 s.")
    print("  - Speak normally; do not whisper or shout unless the condition says so.")
    print("  - Target peak around -6 to -3 dBFS, RMS around -25 to -18 dBFS.")
    print("  - Disable app/Windows noise suppression or AGC on the mic if possible.")
    print("  - For overlap recordings, start the other voice/TV before pressing Enter.")
    print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    blocksize = max(1, int(round(args.sr * 0.01)))

    device_name = common.sd.query_devices(index)["name"]
    try:
        for spec in selected:
            wav_path = args.out_dir / f"{spec.name}.wav"
            json_path = wav_path.with_suffix(".json")
            if args.skip_existing and wav_path.exists():
                print(f"Skipping existing: {wav_path}")
                continue

            while True:
                print("=" * 78)
                print(f"{spec.title}  ({spec.name}, {spec.total_seconds:g}s)")
                print(f"Purpose: {spec.purpose}")
                print(f"Setup:   {spec.setup}")
                print("Phases:")
                for phase in spec.phases:
                    print(f"  {phase.duration_s:5.1f}s  {phase.prompt}")
                print()
                choice = input("Press Enter to start, 's' to skip, 'q' to quit: ").strip().lower()
                if choice == "q":
                    raise KeyboardInterrupt
                if choice == "s":
                    break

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
                        print("Recording...", flush=True)
                        recording = _record_phases(
                            stream, spec.phases, args.sr, blocksize, spec.passage
                        )
                except common.sd.PortAudioError as exc:
                    print()
                    print(f"Audio device error: {exc}")
                    print(
                        "The microphone may have been disconnected, taken by another app, "
                        "or the audio service restarted."
                    )
                    print(
                        "Check the mic connection, close apps using it, or run --list "
                        "and pass --device <name>."
                    )
                    action = input("Press Enter to retry, 's' to skip, 'q' to quit: ").strip().lower()
                    if action == "q":
                        raise KeyboardInterrupt
                    if action == "s":
                        break
                    try:
                        index = common.resolve_device(device_name, "input")
                    except Exception:
                        index = common.resolve_device(args.device, "input")
                    device_name = common.sd.query_devices(index)["name"]
                    print(f"Using microphone: {common.describe_device(index)}")
                    continue
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    print()
                    print(f"Recording failed: {exc}")
                    action = input("Press Enter to retry, 's' to skip, 'q' to quit: ").strip().lower()
                    if action == "q":
                        raise KeyboardInterrupt
                    if action == "s":
                        break
                    continue

                if recording.size == 0:
                    print("No audio recorded; retrying.")
                    continue
                duration = recording.size / args.sr
                rms_db = common.rms_dbfs(recording)
                peak_db = common.peak_dbfs(recording)
                true_peak_db = common.true_peak_dbtp(recording, args.sr)
                clipped = int(np.sum(np.abs(recording) >= 0.999))
                warnings = _level_warnings(rms_db, peak_db, clipped)

                print()
                print(f"Take summary: {duration:.2f}s, RMS {rms_db:.2f} dBFS, "
                      f"peak {peak_db:.2f} dBFS, true peak {true_peak_db:.2f} dBTP, "
                      f"clipped {clipped}")
                for warning in warnings:
                    print(f"WARNING: {warning}")
                action = input("Press Enter to keep, 'r' to retake, 's' to skip, 'q' to quit: ").strip().lower()
                if action == "r":
                    continue
                if action == "q":
                    raise KeyboardInterrupt
                if action == "s":
                    break

                common.write_wav(wav_path, recording, args.sr)
                meta = {
                    "name": spec.name,
                    "title": spec.title,
                    "purpose": spec.purpose,
                    "setup": spec.setup,
                    "file": str(wav_path),
                    "device": common.describe_device(index),
                    "sample_rate": args.sr,
                    "channels": 1,
                    "duration_s": duration,
                    "rms_dbfs": rms_db,
                    "peak_dbfs": peak_db,
                    "true_peak_dbtp": true_peak_db,
                    "clipped_samples": clipped,
                    "warnings": warnings,
                    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                common.save_json(json_path, meta)
                manifest.append(meta)
                print(f"Saved: {wav_path}")
                print()
                break
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)

    if manifest:
        common.save_json(
            args.out_dir / "manifest.json",
            {
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "device": common.describe_device(index),
                "sample_rate": args.sr,
                "recordings": manifest,
            },
        )
        print(f"Manifest: {args.out_dir / 'manifest.json'}")
        print(f"Kept {len(manifest)} recording(s).")
    else:
        print("No recordings kept.")


if __name__ == "__main__":
    main()
