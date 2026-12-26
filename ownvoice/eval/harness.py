"""Offline A/B evaluation harness: raw mic vs VoxLock-only vs VoxLock+DSP."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from ownvoice.audio.resampler import StreamingResampler
from ownvoice.audio.wav import read_wav_mono, write_wav_mono
from ownvoice.config import AppConfig, load_config, validate_config
from ownvoice.eval.metrics import (
    envelope_delay,
    peak_dbfs,
    rms_dbfs,
    speech_stats,
    spectrum_stats,
    true_peak_dbtp,
)
from ownvoice.model.extractor import load_enrollment
from ownvoice.pipeline.offline import run_offline

SR_48K = 48000


def _load_48k(path: Path | str) -> np.ndarray:
    x, sr = read_wav_mono(path)
    if sr != SR_48K:
        r = StreamingResampler(sr, SR_48K)
        x = np.concatenate([r.push(x), r.flush()]).astype(np.float32)
    return x


def _metrics(x: np.ndarray, sr: int = SR_48K) -> dict[str, float]:
    stats = speech_stats(x, sr)
    spec = spectrum_stats(x, sr)
    return {
        "overall_rms_dbfs": stats["overall_rms_dbfs"],
        "speech_active_rms_dbfs": stats["speech_active_rms_dbfs"],
        "noise_floor_dbfs": stats["noise_floor_dbfs"],
        "active_fraction": stats["active_fraction"],
        "peak_dbfs": stats["peak_dbfs"],
        "true_peak_dbtp": stats["true_peak_dbtp"],
        "crest_factor_db": stats["crest_factor_db"],
        "centroid_hz": spec["centroid_hz"],
        "high_band_ratio_db": spec["high_band_ratio_db"],
    }


def evaluate_file(
    input_path: Path | str,
    enrollment_path: Path | str,
    config: AppConfig,
    out_dir: Path | str | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Run raw / VoxLock-only / VoxLock+DSP and return metrics + optional files."""
    validate_config(config)
    input_48k = _load_48k(input_path)
    enrollment = load_enrollment(enrollment_path)

    config_voxlock = copy.deepcopy(config)
    config_voxlock.dsp.enabled = False
    config_dsp = copy.deepcopy(config)
    config_dsp.dsp.enabled = True

    result_voxlock = run_offline(input_48k, enrollment, config_voxlock)
    result_dsp = run_offline(input_48k, enrollment, config_dsp)

    raw = input_48k
    voxlock_only = result_voxlock.output_48k_aligned
    voxlock_dsp = result_dsp.output_48k_aligned

    metrics = {
        "raw": _metrics(raw),
        "voxlock_only": _metrics(voxlock_only),
        "voxlock_dsp": _metrics(voxlock_dsp),
    }
    for key in ("raw", "voxlock_only"):
        metrics[key].update(
            {
                "max_gain_reduction_db": 0.0,
                "mean_gain_reduction_db": 0.0,
                "p95_gain_reduction_db": 0.0,
                "fraction_blocks_gt_1db": 0.0,
            }
        )
    gr = result_dsp.dsp_gain_reduction_db
    if gr.size:
        metrics["voxlock_dsp"].update(
            {
                "max_gain_reduction_db": float(np.max(gr)),
                "mean_gain_reduction_db": float(np.mean(gr)),
                "p95_gain_reduction_db": float(np.percentile(gr, 95)),
                "fraction_blocks_gt_1db": float(np.mean(gr > 1.0)),
            }
        )
    stage_stats: dict[str, dict[str, float]] = {}
    for name, arr in result_dsp.dsp_stage_gain_reduction_db.items():
        if arr.size:
            stage_stats[name] = {
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "p95": float(np.percentile(arr, 95)),
            }
    delays = {
        "voxlock_only": envelope_delay(raw, voxlock_only, SR_48K),
        "voxlock_dsp": envelope_delay(raw, voxlock_dsp, SR_48K),
    }

    paths: dict[str, str] = {}
    if save and out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        raw_path = out_path / "raw.wav"
        voxlock_path = out_path / "voxlock_only.wav"
        dsp_path = out_path / "voxlock_dsp.wav"
        write_wav_mono(raw_path, raw, SR_48K)
        write_wav_mono(voxlock_path, voxlock_only, SR_48K)
        write_wav_mono(dsp_path, voxlock_dsp, SR_48K)
        paths = {
            "raw": str(raw_path),
            "voxlock_only": str(voxlock_path),
            "voxlock_dsp": str(dsp_path),
        }
        report = {
            "input": str(input_path),
            "enrollment": str(enrollment_path),
            "sample_rate": SR_48K,
            "metrics": metrics,
            "stage_gain_reduction": stage_stats,
            "delays": delays,
            "files": paths,
        }
        (out_path / "report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return {
        "metrics": metrics,
        "stage_gain_reduction": stage_stats,
        "delays": delays,
        "files": paths,
    }


def format_report(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    rows = [
        ("overall RMS (dBFS)", "overall_rms_dbfs"),
        ("speech-active RMS (dBFS)", "speech_active_rms_dbfs"),
        ("noise floor (dBFS)", "noise_floor_dbfs"),
        ("active fraction", "active_fraction"),
        ("peak (dBFS)", "peak_dbfs"),
        ("true peak (dBTP)", "true_peak_dbtp"),
        ("crest factor (dB)", "crest_factor_db"),
        ("spectral centroid (Hz)", "centroid_hz"),
        ("high-band ratio (dB)", "high_band_ratio_db"),
        ("max gain reduction (dB)", "max_gain_reduction_db"),
        ("mean gain reduction (dB)", "mean_gain_reduction_db"),
        ("p95 gain reduction (dB)", "p95_gain_reduction_db"),
        ("blocks >1 dB GR", "fraction_blocks_gt_1db"),
    ]
    lines = [
        f"  {'metric':<28} {'raw':>12} {'voxlock':>12} {'voxlock+dsp':>12}",
    ]
    for label, key in rows:
        lines.append(
            f"  {label:<28} {metrics['raw'][key]:>12.3f} "
            f"{metrics['voxlock_only'][key]:>12.3f} "
            f"{metrics['voxlock_dsp'][key]:>12.3f}"
        )
    for name in ("voxlock_only", "voxlock_dsp"):
        d = result["delays"][name]
        lines.append(
            f"  envelope delay {name:<14} {d['lag_ms']:+.1f} ms (corr {d['correlation']:.3f})"
        )
    stages = result.get("stage_gain_reduction", {})
    for name in ("SpeechGatedAGC", "DownwardExpander", "LookaheadLimiter"):
        if name in stages:
            s = stages[name]
            lines.append(
                f"  {name:<20} max {s['max']:.2f} dB, mean {s['mean']:.2f} dB, p95 {s['p95']:.2f} dB"
            )
    return "\n".join(lines)


def make_synthetic_mixture(
    target_path: Path | str,
    out_path: Path | str,
    interferer_level_dbfs: float = -20.0,
    target_gain_db: float = 0.0,
) -> None:
    """Create a synthetic target + interferer mixture for harness sanity checks."""
    target = _load_48k(target_path)
    n = target.size
    t = np.arange(n, dtype=np.float32) / SR_48K
    # Synthetic competing voice: different pitch/harmonics with speech-like pauses.
    interferer = (
        0.5 * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 600.0 * t)
    ) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
    interferer = interferer / max(float(np.sqrt(np.mean(interferer**2))), 1e-9)
    interferer *= 10.0 ** (interferer_level_dbfs / 20.0)
    target = target * (10.0 ** (target_gain_db / 20.0))
    mix = (target + interferer).astype(np.float32)
    write_wav_mono(out_path, mix, SR_48K)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline A/B evaluation harness.")
    parser.add_argument("--input", type=Path, required=True, help="Input WAV (target speech)")
    parser.add_argument("--sample", type=Path, default=None, help="Enrollment WAV")
    parser.add_argument("--config", type=Path, default=None, help="Config TOML")
    parser.add_argument("--out-dir", type=Path, default=Path("test-output/eval"))
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--precision", choices=["int8", "int8-full", "fp16", "fp32"], default=None)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--make-mixture",
        type=Path,
        default=None,
        help="Create a synthetic target+interferer mixture at this path and exit",
    )
    parser.add_argument(
        "--interferer-level-dbfs",
        type=float,
        default=-20.0,
        help="Interferer RMS level for --make-mixture (default -20 dBFS)",
    )
    args = parser.parse_args()

    if args.make_mixture is not None:
        make_synthetic_mixture(
            args.input,
            args.make_mixture,
            interferer_level_dbfs=args.interferer_level_dbfs,
        )
        print(f"Wrote synthetic mixture: {args.make_mixture}")
        return

    config = load_config(args.config)
    if args.threads is not None:
        config.model.threads = args.threads
    if args.precision is not None:
        config.model.precision = args.precision
    validate_config(config)
    sample = args.sample if args.sample is not None else Path(config.model.enrollment)

    result = evaluate_file(
        args.input,
        sample,
        config,
        out_dir=args.out_dir,
        save=not args.no_save,
    )
    print("Offline A/B evaluation")
    print(format_report(result))
    if result["files"]:
        print(f"Saved: {args.out_dir}")


if __name__ == "__main__":
    main()
