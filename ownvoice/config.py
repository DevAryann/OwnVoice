"""Configuration schema and TOML loading for OwnVoice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib  # type: ignore
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore


@dataclass
class AudioConfig:
    input_device: str | None = None
    output_device: str = "CABLE Input"
    capture_rate: int = 48000
    output_rate: int = 48000
    block_ms: float = 40.0
    capture_blocksize_ms: float = 10.0
    output_blocksize_ms: float = 10.0
    capture_queue_blocks: int = 50
    model_input_queue_blocks: int = 8
    model_output_queue_blocks: int = 8
    output_ring_ms: float = 200.0


@dataclass
class ModelConfig:
    name: str = "voxlock"
    precision: str = "int8"
    threads: int = 3
    enrollment: str = "voice.wav"
    warmup_ms: float = 500.0


@dataclass
class ResamplerConfig:
    zeros: int = 24
    beta: float = 8.0
    rolloff: float = 0.95


@dataclass
class DriftConfig:
    enabled: bool = True
    target_fill_ms: float = 100.0
    kp_ppm_per_ms: float = 50.0
    ki_ppm_per_ms_s: float = 5.0
    max_correction_ppm: float = 2000.0
    update_interval_ms: float = 100.0
    hard_low_ms: float = 20.0
    hard_high_ms: float = 160.0


@dataclass
class PolicyConfig:
    fail_closed: bool = True
    jitter_blocks: int = 2
    fade_ms: float = 10.0
    comfort_noise_dbfs: float = -80.0
    stall_timeout_s: float = 0.5
    allow_fail_open: bool = False


@dataclass
class MetricsConfig:
    enabled: bool = True
    log_interval_s: float = 5.0


@dataclass
class DspConfig:
    enabled: bool = False
    stages: list[str] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    high_band_blend: bool = False


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    resampler: ResamplerConfig = field(default_factory=ResamplerConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    dsp: DspConfig = field(default_factory=DspConfig)
    experiments: ExperimentConfig = field(default_factory=ExperimentConfig)


def _apply_dict(obj: Any, data: dict[str, Any], prefix: str = "") -> None:
    valid = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in valid:
            raise ValueError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_dict(current, value, prefix=f"{prefix}{key}.")
        else:
            setattr(obj, key, value)


def validate_config(config: AppConfig) -> None:
    audio = config.audio
    if audio.capture_rate != 48000 or audio.output_rate != 48000:
        raise ValueError("P1a requires 48000 Hz capture and output rates.")
    if audio.block_ms <= 0:
        raise ValueError("audio.block_ms must be positive.")
    block_samples = audio.block_ms * 16000.0 / 1000.0
    if abs(block_samples - round(block_samples)) > 1e-6 or round(block_samples) < 1:
        raise ValueError("audio.block_ms must produce an integer number of 16 kHz samples.")
    if audio.capture_blocksize_ms <= 0 or audio.output_blocksize_ms <= 0:
        raise ValueError("audio block sizes must be positive.")
    if audio.capture_queue_blocks < 1 or audio.model_input_queue_blocks < 1 or audio.model_output_queue_blocks < 1:
        raise ValueError("queue sizes must be at least 1 block.")
    if audio.output_ring_ms <= 0:
        raise ValueError("audio.output_ring_ms must be positive.")

    model = config.model
    if model.name != "voxlock":
        raise ValueError(f"Unsupported model: {model.name}")
    if model.precision not in {"int8", "int8-full", "fp16", "fp32"}:
        raise ValueError(f"Unsupported precision: {model.precision}")
    if model.threads < 1:
        raise ValueError("model.threads must be at least 1.")
    if model.warmup_ms < 0:
        raise ValueError("model.warmup_ms must be non-negative.")

    drift = config.drift
    if drift.target_fill_ms <= 0:
        raise ValueError("drift.target_fill_ms must be positive.")
    if drift.target_fill_ms >= audio.output_ring_ms:
        raise ValueError("drift.target_fill_ms must be smaller than audio.output_ring_ms.")
    if drift.hard_low_ms <= 0 or drift.hard_low_ms >= drift.target_fill_ms:
        raise ValueError("drift.hard_low_ms must be positive and below target_fill_ms.")
    if drift.hard_high_ms <= drift.target_fill_ms or drift.hard_high_ms >= audio.output_ring_ms:
        raise ValueError("drift.hard_high_ms must be above target_fill_ms and below output_ring_ms.")
    if drift.max_correction_ppm <= 0:
        raise ValueError("drift.max_correction_ppm must be positive.")
    if drift.update_interval_ms <= 0:
        raise ValueError("drift.update_interval_ms must be positive.")

    policy = config.policy
    if not policy.fail_closed and not policy.allow_fail_open:
        raise ValueError("Fail-open requires policy.allow_fail_open = true (debug only).")
    if policy.jitter_blocks < 0:
        raise ValueError("policy.jitter_blocks must be non-negative.")
    if policy.fade_ms < 0:
        raise ValueError("policy.fade_ms must be non-negative.")

    if config.metrics.log_interval_s <= 0:
        raise ValueError("metrics.log_interval_s must be positive.")


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load config from TOML, filling unspecified values with defaults."""
    config = AppConfig()
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        _apply_dict(config, data)
    validate_config(config)
    return config


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    return asdict(config)
