"""Shared helpers for OwnVoice P0 measurement tools.

These tools are intentionally dependency-light (numpy + sounddevice + voxlock)
so they can run in the existing prototype environment.
"""

from __future__ import annotations

import json
import math
import threading
import time
import wave
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import sounddevice as sd

WASAPI = "Windows WASAPI"
CABLE_INPUT_NAME = "CABLE Input"
CABLE_OUTPUT_NAME = "CABLE Output"

HOSTAPI_PREFERENCE = {
    WASAPI: 0,
    "Windows DirectSound": 1,
    "MME": 2,
    "Windows WDM-KS": 3,
}


def hostapi_name(device_index: int) -> str:
    dev = sd.query_devices(device_index)
    return sd.query_hostapis(dev["hostapi"])["name"]


def list_devices() -> None:
    print("Input devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            api = hostapi_name(i)
            print(
                f"  [{i:2d}] {dev['name']}  ({api}, "
                f"{dev['max_input_channels']} ch, {dev['default_samplerate']:.0f} Hz)"
            )
    print("Output devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api = hostapi_name(i)
            print(
                f"  [{i:2d}] {dev['name']}  ({api}, "
                f"{dev['max_output_channels']} ch, {dev['default_samplerate']:.0f} Hz)"
            )


def _matches(query: str, kind: str) -> list[tuple[int, dict]]:
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    q = query.lower()
    return [
        (i, dev)
        for i, dev in enumerate(sd.query_devices())
        if dev[channels_key] > 0 and q in dev["name"].lower()
    ]


def _name_similar(a: str, b: str) -> bool:
    """Match device names across host APIs (MME truncates long names)."""
    a_norm = "".join(ch for ch in a.lower() if ch.isalnum())
    b_norm = "".join(ch for ch in b.lower() if ch.isalnum())
    if not a_norm or not b_norm:
        return False
    return a_norm.startswith(b_norm) or b_norm.startswith(a_norm)


def resolve_device(
    query: str | None,
    kind: str,
    prefer_hostapi: str | None = WASAPI,
) -> int:
    """Resolve an input/output device, preferring WASAPI when available."""
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    devices = sd.query_devices()

    if query is None:
        default_index = sd.default.device[0 if kind == "input" else 1]
        if default_index is None or default_index < 0:
            raise SystemExit(f"No default {kind} device. Pass --list to inspect devices.")
        default_index = int(default_index)
        default_name = devices[default_index]["name"]
        if prefer_hostapi:
            same_name = [
                (i, dev)
                for i, dev in enumerate(devices)
                if dev[channels_key] > 0
                and hostapi_name(i) == prefer_hostapi
                and _name_similar(dev["name"], default_name)
            ]
            if same_name:
                return same_name[0][0]
        return default_index

    if query.isdigit():
        index = int(query)
        if index < 0 or index >= len(devices) or devices[index][channels_key] < 1:
            raise SystemExit(f"Device {index} is not an {kind} device.")
        return index

    matches = _matches(query, kind)
    if not matches:
        raise SystemExit(f'No {kind} device name contains "{query}". Run with --list.')
    matches.sort(
        key=lambda item: (
            HOSTAPI_PREFERENCE.get(hostapi_name(item[0]), 9),
            item[0],
        )
    )
    if prefer_hostapi:
        preferred = [m for m in matches if hostapi_name(m[0]) == prefer_hostapi]
        if preferred:
            return preferred[0][0]
    return matches[0][0]


def find_cable_devices() -> dict[str, int]:
    """Return WASAPI CABLE Input (output) and CABLE Output (input) indices."""
    out_index = resolve_device(CABLE_INPUT_NAME, "output", prefer_hostapi=WASAPI)
    in_index = resolve_device(CABLE_OUTPUT_NAME, "input", prefer_hostapi=WASAPI)
    return {"cable_input": out_index, "cable_output": in_index}


def describe_device(index: int) -> str:
    dev = sd.query_devices(index)
    return f"[{index}] {dev['name']} ({hostapi_name(index)})"


# ---------------------------------------------------------------------------
# Audio analysis
# ---------------------------------------------------------------------------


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
    """Estimate true peak with 4x oversampling (voxlock's windowed-sinc resampler)."""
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
    """Level/dynamics stats using a simple frame-energy speech detector."""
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
    # Ignore digital-silence frames (e.g. before a stream opens) when estimating
    # the room noise floor, otherwise the 10th percentile collapses to -200 dBFS.
    valid = frames[frames > -90.0]
    if valid.size > 0:
        noise_floor = float(np.percentile(valid, 10.0))
    else:
        noise_floor = -200.0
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
    """Band energy and spectral centroid from a Welch-style average spectrum."""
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
        power += (spec.real**2 + spec.imag**2)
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
    """Estimate delay of `sig` relative to `ref` via FFT cross-correlation.

    Positive lag means `sig` is delayed relative to `ref`.
    """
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
    """Estimate delay using frame-RMS envelopes (more robust to filtering)."""
    ref_env = frame_rms_db(ref, sr, frame_ms=frame_ms, hop_ms=frame_ms)
    sig_env = frame_rms_db(sig, sr, frame_ms=frame_ms, hop_ms=frame_ms)
    env_sr = int(round(1000.0 / frame_ms))
    return estimate_delay(ref_env, sig_env, env_sr, max_lag_s=max_lag_s)


# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    """Write mono or multi-channel float audio as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(np.rint(x * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(x.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(int(sr))
        wav.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as float32 mono."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        sr = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported, got {width * 8}-bit")
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def resample_to(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample mono audio with voxlock's windowed-sinc resampler."""
    x = to_mono(x)
    if src_sr == dst_sr:
        return x
    from voxlock.resample import Resampler

    r = Resampler(int(src_sr), int(dst_sr))
    return np.concatenate([r.push(x), r.flush()]).astype(np.float32)


def save_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Stream helpers
# ---------------------------------------------------------------------------


def discard_warmup(stream, sr: int, blocksize: int, seconds: float) -> None:
    """Read and discard audio after opening a stream to skip startup transients."""
    if seconds <= 0:
        return
    n_blocks = max(1, int(round(seconds * sr / blocksize)))
    for _ in range(n_blocks):
        stream.read(blocksize)


def record_streams(
    device_indices: Sequence[int],
    seconds: float,
    sr: int,
    channels: Sequence[int] | None = None,
    blocksize: int = 1024,
) -> tuple[list[np.ndarray], list[dict]]:
    """Record from several input devices simultaneously.

    Returns (recordings, stats) where each recording is float32 (n, ch).
    """
    if channels is None:
        channels = [1] * len(device_indices)
    recordings: list[list[np.ndarray]] = [[] for _ in device_indices]
    stats: list[dict] = [
        {"device": int(dev), "overflowed": 0, "frames": 0}
        for dev in device_indices
    ]
    stop = threading.Event()
    errors: list[BaseException | None] = [None] * len(device_indices)

    def worker(slot: int, dev: int, ch: int) -> None:
        try:
            with sd.InputStream(
                device=dev,
                channels=ch,
                samplerate=sr,
                blocksize=blocksize,
                dtype="float32",
                latency="low",
            ) as stream:
                while not stop.is_set():
                    block, overflowed = stream.read(blocksize)
                    recordings[slot].append(np.asarray(block, dtype=np.float32).copy())
                    stats[slot]["frames"] += len(block)
                    if overflowed:
                        stats[slot]["overflowed"] += 1
        except BaseException as exc:  # noqa: BLE001 - report to caller
            errors[slot] = exc
            stop.set()

    threads = [
        threading.Thread(target=worker, args=(i, int(dev), int(ch)), daemon=True)
        for i, (dev, ch) in enumerate(zip(device_indices, channels))
    ]
    for t in threads:
        t.start()
    time.sleep(seconds)
    stop.set()
    for t in threads:
        t.join(timeout=5.0)
    for exc in errors:
        if exc is not None:
            raise exc
    out = [
        np.concatenate(chunks, axis=0) if chunks else np.zeros((0, ch), np.float32)
        for chunks, ch in zip(recordings, channels)
    ]
    return out, stats


def play_and_record(
    play_signal: np.ndarray,
    out_device: int,
    in_device: int,
    sr: int,
    out_channels: int = 2,
    in_channels: int = 2,
    tail_seconds: float = 1.0,
    blocksize: int = 1024,
) -> tuple[np.ndarray, dict]:
    """Play a mono signal to one device and record another device simultaneously."""
    play_signal = to_mono(play_signal)
    total_seconds = play_signal.size / sr + tail_seconds
    recorded: list[np.ndarray] = []
    stats = {
        "overflowed": 0,
        "underflowed": 0,
        "frames": 0,
        "start_offset_s": 0.0,
    }
    stop = threading.Event()
    errors: list[BaseException | None] = [None, None]
    reader_started = threading.Event()
    writer_started = threading.Event()
    start_times: dict[str, float] = {}

    def writer() -> None:
        try:
            with sd.OutputStream(
                device=out_device,
                channels=out_channels,
                samplerate=sr,
                blocksize=blocksize,
                dtype="float32",
                latency="low",
            ) as stream:
                start_times["writer"] = time.perf_counter()
                writer_started.set()
                for start in range(0, play_signal.size, blocksize):
                    block = play_signal[start : start + blocksize]
                    if block.size < blocksize:
                        block = np.pad(block, (0, blocksize - block.size))
                    out = np.repeat(block[:, None], out_channels, axis=1)
                    stream.write(out)
                    if stop.is_set():
                        break
        except BaseException as exc:  # noqa: BLE001
            errors[0] = exc
            stop.set()

    def reader() -> None:
        try:
            with sd.InputStream(
                device=in_device,
                channels=in_channels,
                samplerate=sr,
                blocksize=blocksize,
                dtype="float32",
                latency="low",
            ) as stream:
                start_times["reader"] = time.perf_counter()
                reader_started.set()
                while not stop.is_set():
                    block, overflowed = stream.read(blocksize)
                    recorded.append(np.asarray(block, dtype=np.float32).copy())
                    stats["frames"] += len(block)
                    if overflowed:
                        stats["overflowed"] += 1
        except BaseException as exc:  # noqa: BLE001
            errors[1] = exc
            stop.set()

    reader_thread = threading.Thread(target=reader, daemon=True)
    writer_thread = threading.Thread(target=writer, daemon=True)
    reader_thread.start()
    reader_started.wait(timeout=5.0)
    time.sleep(0.05)
    writer_thread.start()
    writer_started.wait(timeout=5.0)
    stats["start_offset_s"] = start_times.get("writer", 0.0) - start_times.get("reader", 0.0)
    time.sleep(total_seconds)
    stop.set()
    writer_thread.join(timeout=5.0)
    reader_thread.join(timeout=5.0)
    for exc in errors:
        if exc is not None:
            raise exc
    rec = np.concatenate(recorded, axis=0) if recorded else np.zeros((0, in_channels), np.float32)
    return rec, stats
