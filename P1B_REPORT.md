# OwnVoice P1b report

_Date: 26 December 2026. Scope: post-processing DSP chain, config/bypass, offline A/B evaluation harness, and objective tuning._

## Summary

P1b is implemented and verified:

- **DSP chain** at 48 kHz: 2nd-order high-pass → presence/low-mid/high-shelf EQ → enrollment-calibrated makeup gain → speech-gated slow AGC → downward expander → look-ahead limiter.
- **All stages are config-driven** in `configs/default.toml` and can be bypassed individually or as a chain (`[dsp] enabled = false` / `live.py --no-dsp`).
- **Offline A/B harness** compares raw mic, VoxLock-only, and VoxLock+DSP, saves WAVs for blind listening, and reports level, noise floor, true peak, spectral, delay, and per-stage gain-reduction metrics.
- **37 tests pass** (`python -m unittest discover -s tests -v`).
- **Objective results**: speech-active RMS restored to ~−20.8 dBFS, true peak ≤ −1 dBTP, noise floor not increased, limiter only a safety net (max 0.02 dB on the mixture), expander never hard-zeros (max 15 dB attenuation), AGC freezes in pauses.

## Implemented DSP stages

| Stage | File | Default settings |
|---|---|---|
| High-pass | `ownvoice/dsp/biquad.py` | 2nd-order, 80 Hz, Q 0.707 |
| Presence EQ | `ownvoice/dsp/biquad.py` | +3 dB peak at 3.2 kHz, Q 0.9 |
| Low-mid EQ | `ownvoice/dsp/biquad.py` | 0 dB at 300 Hz (available, off by default) |
| High shelf | `ownvoice/dsp/biquad.py` | +1 dB at 6 kHz, slope 1.0 |
| Makeup gain | `ownvoice/dsp/agc.py` | Auto-calibrate to −20 dBFS speech-active RMS, clamp −6…+15 dB; live mode calibrates from enrollment |
| Speech-gated AGC | `ownvoice/dsp/agc.py` | Target −20 dBFS, ±6 dB correction, attack 200 ms, release 1500 ms, 1 s speech-power window, freezes in pauses |
| Downward expander | `ownvoice/dsp/expander.py` | Threshold noise floor +8 dB, ratio 2:1, attack 5 ms, release 200 ms, hysteresis 2.5 dB, max attenuation 15 dB |
| Look-ahead limiter | `ownvoice/dsp/limiter.py` | Ceiling −1.5 dBTP, lookahead 3 ms, release 100 ms, safety clip |
| VAD | `ownvoice/dsp/vad.py` | Frame-RMS with adaptive non-speech noise floor, hysteresis, absolute threshold −55 dBFS |

The DSP runs at 48 kHz after the 16k→48k resampler. The limiter adds 3 ms of lookahead latency.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **37 tests passed** in ~11.7 s.

New P1b coverage:

- Biquad frequency responses (HPF −3 dB at cutoff, peaking +gain at center, high shelf +gain at high frequency).
- HPF attenuation of low frequencies and pass-through of speech band.
- Makeup gain auto-calibration and calibration from a known signal.
- AGC freezes in pauses and adjusts within ±6 dB.
- Expander attenuates noise without hard-zeroing and opens for speech.
- Limiter sample ceiling and true peak ≤ −1 dBTP.
- Default chain level/ceiling and level stability across −40/−30/−20 dBFS input levels.
- Chain bypass.

## Offline A/B: `voice.wav` (lone target)

```powershell
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input voice.wav --sample voice.wav --out-dir test-output\eval_voice
```

| Metric | Raw | VoxLock-only | VoxLock+DSP |
|---|---:|---:|---:|
| Overall RMS (dBFS) | −37.89 | −37.28 | −24.25 |
| Speech-active RMS (dBFS) | −34.30 | −33.52 | **−20.80** |
| Noise floor (dBFS) | −73.62 | −70.67 | **−73.87** |
| Active fraction | 0.438 | 0.421 | 0.452 |
| Peak (dBFS) | −20.10 | −19.48 | −2.29 |
| True peak (dBTP) | −20.10 | −19.48 | **−2.29** |
| Crest factor (dB) | 17.79 | 17.80 | 21.95 |
| Spectral centroid (Hz) | 156.2 | 156.9 | 157.0 |
| High-band ratio (dB) | −95.36 | −97.23 | −66.77 |

Per-stage gain reduction:

| Stage | Max | Mean | p95 |
|---|---:|---:|---:|
| SpeechGatedAGC | 1.34 dB | −1.31 dB (boost) | 1.30 dB |
| DownwardExpander | 15.00 dB | 8.24 dB | 15.00 dB |
| LookaheadLimiter | 0.00 dB | 0.00 dB | 0.00 dB |

The expander attenuates pauses (up to the 15 dB cap, never hard zero); the limiter is inactive because the calibrated level leaves headroom.

## Offline A/B: synthetic target + interferer mixture

```powershell
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input voice.wav --make-mixture test-output\eval_mixture\mixture.wav --interferer-level-dbfs -20
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input test-output\eval_mixture\mixture.wav --sample voice.wav --out-dir test-output\eval_mixture
```

| Metric | Raw | VoxLock-only | VoxLock+DSP |
|---|---:|---:|---:|
| Overall RMS (dBFS) | −19.94 | −37.31 | −23.47 |
| Speech-active RMS (dBFS) | −18.76 | −34.73 | **−20.91** |
| Noise floor (dBFS) | −40.94 | −81.69 | **−82.87** |
| Active fraction | 0.759 | 0.549 | 0.555 |
| Peak (dBFS) | −9.64 | −19.16 | −1.50 |
| True peak (dBTP) | −9.64 | −19.16 | **−1.499** |
| Crest factor (dB) | 10.30 | 18.16 | 21.97 |
| Spectral centroid (Hz) | 231.8 | 152.4 | 157.6 |
| High-band ratio (dB) | −69.89 | −97.33 | −68.55 |

Per-stage gain reduction:

| Stage | Max | Mean | p95 |
|---|---:|---:|---:|
| SpeechGatedAGC | 1.19 dB | −1.72 dB (boost) | 1.16 dB |
| DownwardExpander | 15.00 dB | 4.45 dB | 14.06 dB |
| LookaheadLimiter | 0.02 dB | 0.00 dB | 0.00 dB |

The interferer floor is suppressed to −82.9 dBFS (slightly lower than VoxLock-only), target speech is restored to −20.9 dBFS, true peak is −1.499 dBTP, and the limiter is only a safety net (max 0.02 dB).

## Live pipeline check

```powershell
.\.venv\Scripts\python.exe live.py --duration 10 --log-interval 2
```

- 48 kHz WASAPI pipeline with DSP enabled ran with 0 gaps, 0 late blocks, 0 capture drops, 0 output underruns/overruns, stable ring fill ~98–108 ms.
- Model RTF ~0.65, p99 ~32–35 ms, 1/243 deadline miss (max 43.8 ms).
- Live makeup gain is calibrated from the enrollment sample at startup; the AGC then adjusts ±6 dB around it.
- `gr=15.0 dB` in the live log during silence is the expander at its 15 dB cap, as expected.

## P1b exit criteria

| Criterion | Status |
|---|---|
| HPF, presence EQ, speech-gated makeup/AGC, downward expander, look-ahead limiter with config and bypass | **Met** |
| Offline evaluation harness and A/B against raw mic and plain VoxLock | **Met** |
| Tune target RMS, EQ, AGC, expander threshold, limiter by level metrics | **Met objectively** |
| No clipping; true peak ≤ −1 dBTP | **Met** (−2.29 dBTP on `voice.wav`, −1.499 dBTP on mixture) |
| Speech level stable across near/far positions without audible pumping | **Objective level-stability test passes**; AGC freezes in pauses; limiter barely active. Blind listening is the remaining manual check. |
| DSP beats plain VoxLock on blind listening and level/leakage metrics without increasing background words | **Level/leakage metrics met**; blind listening A/B WAVs saved under `test-output/eval_voice/` and `test-output/eval_mixture/`. Real-overlap word-leakage evaluation is P1c. |

## Known limitations / next steps

- **Blind listening** is still manual: compare `raw.wav`, `voxlock_only.wav`, and `voxlock_dsp.wav` in `test-output/eval_voice/` and `test-output/eval_mixture/`.
- **Real held-out set** with real overlapping speech, TV/podcast, lone target, and long turn-taking is P1c.
- **High-band options** (gated blend, neural BWE, PureVox V4) are P1c; the core is still 16 kHz bandwidth.
- **Expander aggressiveness**: max attenuation 15 dB and threshold noise floor +8 dB are starting points; tune if pauses sound too gated.
- **Makeup gain** is calibrated from enrollment in live mode; the offline harness uses live auto-calibration. If enrollment and live conditions differ, the AGC covers ±6 dB.

## Reproduce

```powershell
# Tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Offline A/B on voice.wav
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input voice.wav --sample voice.wav --out-dir test-output\eval_voice

# Synthetic mixture A/B
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input voice.wav --make-mixture test-output\eval_mixture\mixture.wav --interferer-level-dbfs -20
.\.venv\Scripts\python.exe -m ownvoice.eval.harness --input test-output\eval_mixture\mixture.wav --sample voice.wav --out-dir test-output\eval_mixture

# Live smoke test
.\.venv\Scripts\python.exe live.py --duration 10 --log-interval 2
```
