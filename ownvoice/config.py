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
class HpfConfig:
    enabled: bool = True
    cutoff_hz: float = 80.0
    q: float = 0.70710678


@dataclass
class EqConfig:
    enabled: bool = True
    presence_hz: float = 3200.0
    presence_gain_db: float = 3.0
    presence_q: float = 0.9
    low_mid_hz: float = 300.0
    low_mid_gain_db: float = 0.0
    low_mid_q: float = 0.9
    high_shelf_hz: float = 6000.0
    high_shelf_gain_db: float = 1.0
    high_shelf_slope: float = 1.0


@dataclass
class MakeupConfig:
    enabled: bool = True
    auto_calibrate: bool = True
    gain_db: float = 0.0
    target_speech_rms_dbfs: float = -20.0
    min_gain_db: float = -6.0
    max_gain_db: float = 15.0
    calibration_speech_s: float = 2.0
    smoothing_ms: float = 200.0
    vad_margin_db: float = 10.0
    vad_hysteresis_db: float = 3.0
    vad_noise_window_s: float = 5.0
    vad_noise_percentile: float = 5.0
    vad_absolute_threshold_dbfs: float = -55.0


@dataclass
class AgcConfig:
    enabled: bool = True
    target_speech_rms_dbfs: float = -20.0
    max_correction_db: float = 6.0
    attack_ms: float = 200.0
    release_ms: float = 1500.0
    window_ms: float = 1000.0
    vad_margin_db: float = 10.0
    vad_hysteresis_db: float = 3.0
    vad_noise_window_s: float = 5.0
    vad_noise_percentile: float = 5.0
    vad_absolute_threshold_dbfs: float = -55.0


@dataclass
class ExpanderConfig:
    enabled: bool = True
    threshold_above_floor_db: float = 8.0
    ratio: float = 2.0
    attack_ms: float = 5.0
    release_ms: float = 200.0
    hysteresis_db: float = 2.5
    max_attenuation_db: float = 15.0
    noise_floor_window_s: float = 3.0
    frame_ms: float = 10.0
    fixed_threshold_dbfs: float | None = None
    vad_margin_db: float = 10.0
    vad_hysteresis_db: float = 3.0
    vad_noise_window_s: float = 5.0
    vad_noise_percentile: float = 5.0
    vad_absolute_threshold_dbfs: float = -55.0


@dataclass
class LimiterConfig:
    enabled: bool = True
    ceiling_dbtp: float = -1.5
    lookahead_ms: float = 3.0
    release_ms: float = 100.0


@dataclass
class DspConfig:
    enabled: bool = True
    stages: list[str] = field(
        default_factory=lambda: ["hpf", "eq", "makeup", "agc", "expander", "limiter"]
    )
    hpf: HpfConfig = field(default_factory=HpfConfig)
    eq: EqConfig = field(default_factory=EqConfig)
    makeup: MakeupConfig = field(default_factory=MakeupConfig)
    agc: AgcConfig = field(default_factory=AgcConfig)
    expander: ExpanderConfig = field(default_factory=ExpanderConfig)
    limiter: LimiterConfig = field(default_factory=LimiterConfig)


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

    dsp = config.dsp
    known_stages = {"hpf", "eq", "makeup", "agc", "expander", "limiter"}
    for stage in dsp.stages:
        if stage not in known_stages:
            raise ValueError(f"Unknown DSP stage: {stage}")
    nyquist = audio.output_rate / 2.0
    if dsp.hpf.cutoff_hz <= 0 or dsp.hpf.cutoff_hz >= nyquist:
        raise ValueError("dsp.hpf.cutoff_hz must be between 0 and Nyquist.")
    if dsp.hpf.q <= 0:
        raise ValueError("dsp.hpf.q must be positive.")
    for name, freq in (
        ("presence_hz", dsp.eq.presence_hz),
        ("low_mid_hz", dsp.eq.low_mid_hz),
        ("high_shelf_hz", dsp.eq.high_shelf_hz),
    ):
        if freq <= 0 or freq >= nyquist:
            raise ValueError(f"dsp.eq.{name} must be between 0 and Nyquist.")
    if dsp.eq.presence_q <= 0 or dsp.eq.low_mid_q <= 0:
        raise ValueError("dsp.eq Q values must be positive.")
    if dsp.eq.high_shelf_slope <= 0:
        raise ValueError("dsp.eq.high_shelf_slope must be positive.")
    if dsp.makeup.min_gain_db > dsp.makeup.max_gain_db:
        raise ValueError("dsp.makeup.min_gain_db must be <= max_gain_db.")
    if dsp.makeup.calibration_speech_s <= 0:
        raise ValueError("dsp.makeup.calibration_speech_s must be positive.")
    if dsp.makeup.smoothing_ms < 0:
        raise ValueError("dsp.makeup.smoothing_ms must be non-negative.")
    if dsp.agc.max_correction_db < 0:
        raise ValueError("dsp.agc.max_correction_db must be non-negative.")
    if dsp.agc.attack_ms <= 0 or dsp.agc.release_ms <= 0 or dsp.agc.window_ms <= 0:
        raise ValueError("dsp.agc attack/release/window must be positive.")
    if dsp.expander.ratio < 1.0:
        raise ValueError("dsp.expander.ratio must be >= 1.0.")
    if dsp.expander.max_attenuation_db < 0:
        raise ValueError("dsp.expander.max_attenuation_db must be non-negative.")
    if dsp.expander.attack_ms <= 0 or dsp.expander.release_ms <= 0:
        raise ValueError("dsp.expander attack/release must be positive.")
    if dsp.expander.frame_ms <= 0 or dsp.expander.noise_floor_window_s <= 0:
        raise ValueError("dsp.expander frame/window must be positive.")
    if dsp.limiter.ceiling_dbtp >= 0:
        raise ValueError("dsp.limiter.ceiling_dbtp must be negative.")
    if dsp.limiter.lookahead_ms < 0 or dsp.limiter.release_ms <= 0:
        raise ValueError("dsp.limiter lookahead must be >= 0 and release > 0.")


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
