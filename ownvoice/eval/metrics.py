"""Audio metrics for offline evaluation and tests."""

from __future__ import annotations

import math

import numpy as np


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x.reshape(-1)


def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def rms_dbfs(x: np.ndarray) -> float:
    return dbfs(rms(x))


def peak_dbfs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return -240.0
    return dbfs(float(np.max(np.abs(x))))


def true_peak_dbtp(x: np.ndarray, sr: int, oversample: int = 4) -> float:
    x = to_mono(x)
    if x.size == 0:
        return -240.0
    try:
        from voxlock.resample import Resampler

        r = Resampler(int(sr), int(sr) * oversample)
        y = np.concatenate([r.push(x), r.flush()])
        peak = float(np.max(np.abs(y)))
    except Exception:
        peak = float(np.max(np.abs(x)))
    return dbfs(peak)


def frame_rms_db(
    x: np.ndarray,
    sr: int,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    x = to_mono(x)
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // hop
    out = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + frame_len]
        out[i] = 10.0 * math.log10(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-20)
    return out


def speech_stats(x: np.ndarray, sr: int) -> dict[str, float]:
    x = to_mono(x)
    frames = frame_rms_db(x, sr)
    if frames.size == 0:
        return {
            "overall_rms_dbfs": -240.0,
            "speech_active_rms_dbfs": -240.0,
            "noise_floor_dbfs": -240.0,
            "speech_threshold_dbfs": -240.0,
            "active_fraction": 0.0,
            "digital_silence_fraction": 1.0,
            "peak_dbfs": -240.0,
            "true_peak_dbtp": -240.0,
            "crest_factor_db": 0.0,
        }
    valid = frames[frames > -90.0]
    noise_floor = float(np.percentile(valid, 10.0)) if valid.size > 0 else -200.0
    threshold = max(noise_floor + 10.0, -70.0)
    active = frames > threshold
    if np.any(active):
        speech_active_rms = 10.0 * math.log10(
            float(np.mean(10.0 ** (frames[active] / 10.0)))
        )
    else:
        speech_active_rms = noise_floor
    overall = rms_dbfs(x)
    peak = peak_dbfs(x)
    tp = true_peak_dbtp(x, sr)
    return {
        "overall_rms_dbfs": overall,
        "speech_active_rms_dbfs": speech_active_rms,
        "noise_floor_dbfs": noise_floor,
        "speech_threshold_dbfs": threshold,
        "active_fraction": float(np.mean(active)),
        "digital_silence_fraction": float(np.mean(frames <= -90.0)),
        "peak_dbfs": peak,
        "true_peak_dbtp": tp,
        "crest_factor_db": peak - overall,
    }


def spectrum_stats(x: np.ndarray, sr: int) -> dict[str, float]:
    x = to_mono(x)
    if x.size == 0:
        return {
            "centroid_hz": 0.0,
            "energy_0_8k_db": -240.0,
            "energy_8k_plus_db": -240.0,
            "high_band_ratio_db": -240.0,
            "high_band_ratio": 0.0,
        }
    nfft = 4096 if sr >= 32000 else 2048
    if x.size < nfft:
        x = np.pad(x, (0, nfft - x.size))
    hop = nfft // 2
    window = np.hanning(nfft).astype(np.float64)
    power = np.zeros(nfft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, x.size - nfft + 1, hop):
        seg = x[start : start + nfft].astype(np.float64) * window
        spec = np.fft.rfft(seg)
        power += spec.real**2 + spec.imag**2
        count += 1
    if count == 0:
        seg = x[:nfft].astype(np.float64) * window
        spec = np.fft.rfft(seg)
        power = spec.real**2 + spec.imag**2
        count = 1
    power /= count
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    total = float(np.sum(power)) + 1e-30
    low = float(np.sum(power[freqs < 8000.0]))
    high = float(np.sum(power[freqs >= 8000.0]))
    centroid = float(np.sum(freqs * power) / total)
    return {
        "centroid_hz": centroid,
        "energy_0_8k_db": 10.0 * math.log10(max(low, 1e-30)),
        "energy_8k_plus_db": 10.0 * math.log10(max(high, 1e-30)),
        "high_band_ratio_db": 10.0 * math.log10(max(high, 1e-30) / total),
        "high_band_ratio": high / total,
    }


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)
    std = float(np.std(x))
    if std < 1e-12:
        return np.zeros_like(x)
    return x / std


def estimate_delay(
    ref: np.ndarray,
    sig: np.ndarray,
    sr: int,
    max_lag_s: float = 2.0,
) -> dict[str, float]:
    ref = _normalize(to_mono(ref))
    sig = _normalize(to_mono(sig))
    if ref.size == 0 or sig.size == 0:
        return {"lag_samples": 0, "lag_ms": 0.0, "correlation": 0.0}
    n = 1
    while n < ref.size + sig.size:
        n <<= 1
    corr = np.fft.irfft(np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n)), n)
    max_lag = min(int(max_lag_s * sr), ref.size - 1, sig.size - 1)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    values = np.concatenate([corr[: max_lag + 1], corr[-max_lag:]])
    best_idx = int(np.argmax(np.abs(values)))
    lag = int(lags[best_idx])
    norm = math.sqrt(float(np.sum(ref * ref) * np.sum(sig * sig))) + 1e-30
    return {
        "lag_samples": lag,
        "lag_ms": 1000.0 * lag / sr,
        "correlation": float(values[best_idx] / norm),
    }


def envelope_delay(
    ref: np.ndarray,
    sig: np.ndarray,
    sr: int,
    frame_ms: float = 10.0,
    max_lag_s: float = 2.0,
) -> dict[str, float]:
    ref_env = frame_rms_db(ref, sr, frame_ms=frame_ms, hop_ms=frame_ms)
    sig_env = frame_rms_db(sig, sr, frame_ms=frame_ms, hop_ms=frame_ms)
    env_sr = int(round(1000.0 / frame_ms))
    return estimate_delay(ref_env, sig_env, env_sr, max_lag_s=max_lag_s)
