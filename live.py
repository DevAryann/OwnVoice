"""Route your microphone through VoxLock target-speaker extraction to a virtual microphone.

Run:
    python live.py                           # -> VB-CABLE ("CABLE Input")
    python live.py --out "Speakers"          # test on your speakers (use headphones)
    python live.py --list                    # list output devices
    python live.py --legacy                  # old 16 kHz synchronous prototype
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ownvoice.audio.devices import list_devices
from ownvoice.config import load_config, validate_config
from ownvoice.pipeline.live import LivePipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Live own-voice-only virtual microphone using VoxLock.")
    parser.add_argument("--in", dest="in_device", default=None, help="Microphone name or index (default: system default)")
    parser.add_argument(
        "--out",
        dest="out_device",
        default=None,
        help='Output device name or index (default: "CABLE Input" from VB-CABLE)',
    )
    parser.add_argument("--sample", type=Path, default=None, help="Enrollment WAV from enroll.py")
    parser.add_argument("--threads", type=int, default=None, help="ONNX Runtime CPU threads (default: config, 3)")
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default=None)
    parser.add_argument("--config", type=Path, default=None, help="Config TOML (default: configs/default.toml)")
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds (testing)")
    parser.add_argument("--log-interval", type=float, default=None, help="Metrics log interval in seconds")
    parser.add_argument("--no-dsp", action="store_true", help="Disable the DSP chain (VoxLock-only output)")
    parser.add_argument("--legacy", action="store_true", help="Run the old 16 kHz synchronous prototype")
    parser.add_argument("--list", action="store_true", help="List audio devices and exit")
    args = parser.parse_args()

    if args.list:
        list_devices()
        return

    if args.legacy:
        from ownvoice import legacy

        legacy_argv = [a for a in sys.argv[1:] if a != "--legacy"]
        legacy.main(legacy_argv)
        return

    config_path = args.config
    if config_path is None:
        default_path = HERE / "configs" / "default.toml"
        if default_path.exists():
            config_path = default_path
    config = load_config(config_path)

    if args.in_device is not None:
        config.audio.input_device = args.in_device
    if args.out_device is not None:
        config.audio.output_device = args.out_device
    if args.sample is not None:
        config.model.enrollment = str(args.sample)
    if args.threads is not None:
        config.model.threads = args.threads
    if args.precision is not None:
        config.model.precision = args.precision
    if args.log_interval is not None:
        config.metrics.log_interval_s = args.log_interval
    if args.no_dsp:
        config.dsp.enabled = False
    validate_config(config)

    pipeline = LivePipeline(config, enrollment_path=Path(config.model.enrollment))
    try:
        pipeline.run(duration_s=args.duration)
    except Exception as exc:
        print(f"\nAudio error: {exc}", file=sys.stderr)
        print("Check that VB-CABLE is installed and that the selected devices are available.", file=sys.stderr)
        print("Use --list to see device names, or --out Speakers to test without VB-CABLE.", file=sys.stderr)
        raise SystemExit(1) from exc

    if not pipeline.health.is_healthy():
        print(f"Pipeline stopped unhealthy: {pipeline.health.reason()}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
