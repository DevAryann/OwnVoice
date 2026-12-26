# OwnVoice P0 report

_Date: 26 December 2026. Scope: validate the real Windows/VB-CABLE path and collect baseline measurements before P1 tuning._

## Summary

- **VB-CABLE is installed and working at 48 kHz.** WASAPI loopback `CABLE Input → CABLE Output` passed with correlation 0.978 and ~76 ms loopback lag (including host buffers).
- **The current `live.py` pipeline reaches the virtual microphone.** Raw mic and `CABLE Output` were recorded simultaneously; the virtual mic received processed audio with ~220–230 ms envelope delay.
- **The 16 kHz bandwidth limit is confirmed.** In the speech-path capture, high-band energy (≥8 kHz) dropped from −24.6 dB (raw mic) to −49.5 dB (virtual mic); an earlier stronger capture showed −26.7 dB → −69.2 dB.
- **2 threads / 40 ms is not safe on this PC.** Over 120 s it missed 45/3000 deadlines (1.50%), p99 40.93 ms, max 89.93 ms. **3 threads / 40 ms** had 0 misses, p99 33.00 ms, max 38.92 ms. **2 threads / 80 ms** also had 0 misses (p99 63.52 ms).
- **Endpoint clocks drift significantly.** Over 60 s: mic −11 ppm, CABLE Input +566 ppm, relative ~−577 ppm → an unmanaged queue would shrink ~35 ms/min (~2.1 s/hour). Drift control is required.
- **Blocking `read()`/`write()` is not reliable for clock measurement** (it lost ~2.8% of frames vs callback mode). This supports the planned callback/ring-buffer architecture.

## Environment

| Item | Value |
|---|---|
| OS | Windows (this PC) |
| Python | `.venv` with `voxlock==1.4.0`, `sounddevice==0.5.6`, `numpy==2.2.6` |
| VB-CABLE output | `[17] CABLE Input (VB-Audio Virtual Cable)` — WASAPI, 2 ch, 48 kHz |
| VB-CABLE input | `[20] CABLE Output (VB-Audio Virtual Cable)` — WASAPI, 2 ch, 48 kHz |
| Microphone | `[21] Microphone Array (Realtek(R) Audio)` — WASAPI, 2 ch, 48 kHz |
| Enrollment | `voice.wav`, 10 s, 16 kHz, RMS −37.9 dBFS, peak −20.1 dBFS |

## 1. VB-CABLE loopback test

Command:

```powershell
.\.venv\Scripts\python.exe tools\loopback_test.py --seconds 2
```

Result: **PASS**

| Metric | Value |
|---|---:|
| Played signal | 2 s white noise, −20 dBFS RMS |
| Received RMS (aligned) | −20.16 dBFS |
| Received peak | −6.50 dBFS |
| Received true peak | −6.50 dBTP |
| Correlation | 0.9778 |
| Loopback lag | 76.01 ms (3649 samples) |
| Overflowed blocks | 0 |

The lag includes WASAPI shared-mode buffers and VB-CABLE's internal buffering; it is a baseline for the virtual-cable route, not the full pipeline latency.

## 2. End-to-end pipeline route

Command (speech-path capture with playback):

```powershell
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 8 --pipeline --play-wav voice.wav --play-gain-db 15 --play-seconds 6
```

The tool launched `live.py` (which used MME `[1]` mic and MME `[6]` CABLE Input at 16 kHz), recorded raw mic via WASAPI `[21]` and `CABLE Output` via WASAPI `[20]` simultaneously, and played `voice.wav` through the default speakers at +15 dB.

| Metric | Raw mic | Virtual mic |
|---|---:|---:|
| Overall RMS | −83.71 dBFS | −84.29 dBFS |
| Speech-active RMS | −65.62 dBFS | −64.99 dBFS |
| Noise floor | −86.97 dBFS | −88.11 dBFS |
| Active fraction | 0.011 | 0.009 |
| Peak | −51.71 dBFS | −53.35 dBFS |
| True peak | −50.52 dBTP | −53.35 dBTP |
| Crest factor | 32.00 dB | 30.94 dB |
| Spectral centroid | 328.5 Hz | 402.4 Hz |
| High-band ratio (≥8 kHz) | −24.63 dB | −49.54 dB |

| Delay estimate | Value |
|---|---:|
| Waveform delay | +239.73 ms (corr −0.209) |
| Envelope delay | +230.00 ms (corr 0.699) |
| Overflowed blocks | 0 raw / 0 virtual |

Notes:

- The playback level was low at the mic (speech-active RMS ~−65 dBFS; 91.6% of raw-mic frames were digital silence, likely the mic array's noise gate in a quiet room), so absolute levels are not a final quality measurement. An earlier capture with stronger playback pickup showed the same pattern: high-band −26.7 dB → −69.2 dB, envelope delay 220 ms (corr 0.93). A real user speaking at normal distance will give stronger levels.
- The virtual mic is still 16 kHz (current `live.py`), so the high-band loss is expected. The P1 DSP chain cannot restore 8–24 kHz; that requires the opt-in high-band experiment or a native-48 kHz core.
- The current `live.py` resolves `CABLE Input` to MME and opens at 16 kHz. P1a should move to WASAPI 48 kHz with explicit resampling.

## 3. VoxLock per-block latency

Command pattern:

```powershell
.\.venv\Scripts\python.exe tools\bench_latency.py --seconds 120 --threads 3 --block-ms 40
```

| Run | RTF (wall) | RTF (CPU) | p50 | p95 | p99 | max | Missed deadlines |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30 s, 2 threads, 40 ms | 0.902 | 1.507 | 35.98 ms | 37.95 ms | 39.63 ms | 44.49 ms | 7 / 750 (0.93%) |
| 30 s, 3 threads, 40 ms | 0.757 | 1.599 | 30.04 ms | 32.28 ms | 33.79 ms | 36.03 ms | 0 / 750 |
| 30 s, 2 threads, 80 ms | 0.745 | 1.353 | 59.72 ms | 62.18 ms | 63.52 ms | 65.23 ms | 0 / 375 |
| 120 s, 2 threads, 40 ms | 0.906 | 1.521 | 36.03 ms | 38.35 ms | 40.93 ms | 89.93 ms | 45 / 3000 (1.50%) |
| 120 s, 3 threads, 40 ms | 0.742 | 1.573 | 29.46 ms | 31.66 ms | 33.00 ms | 38.92 ms | 0 / 3000 |

Decision: **change the default to 3 threads at 40 ms** on this machine. It keeps the 40 ms block latency and clears the deadline with headroom. 2 threads / 80 ms is a fallback if CPU usage matters more than the extra 40 ms latency.

## 4. Clock drift soak

Command:

```powershell
.\.venv\Scripts\python.exe tools\soak_drift.py --seconds 60
```

| Metric | 60 s run |
|---|---:|
| Input device | WASAPI mic `[21]` |
| Output device | WASAPI CABLE Input `[17]` |
| Input rate | 47,999.460 Hz (−11.2 ppm) |
| Output rate | 48,027.177 Hz (+566.2 ppm) |
| Relative drift | −577.1 ppm |
| Queue growth | −27.72 samples/s |
| Projected growth | −34.65 ms/min, −2,078.7 ms/hour |
| Xruns | 0 input / 0 output |

A 20 s run gave a noisier output estimate (+1238 ppm), so the 60 s result is the better baseline. The sign means the output endpoint consumes samples faster than the mic produces them; without drift control the output queue would underrun. P1a must implement the PI-controlled fractional output resampler and hard drop/insert fallback from the architecture plan.

## 5. Findings and decisions

1. **VB-CABLE route is verified.** `CABLE Output` is visible as a WASAPI recording device and receives processed audio from `live.py`.
2. **Default threads changed from 2 to 3** in `live.py` (and `tools/loopback_capture.py`) based on the 120 s benchmark.
3. **P1a must use callback/ring-buffer I/O.** Blocking `read()`/`write()` in Python lost ~2.8% of frames in the diagnostic and is not suitable for clock-accurate capture or drift measurement.
4. **P1a must include drift control.** Measured relative drift is ~−577 ppm, much larger than the 100 ppm example in the research.
5. **P1a must move to 48 kHz WASAPI I/O with explicit resampling.** The current MME/16 kHz path works but hides conversions and cannot support the planned DSP/high-band architecture.
6. **P1b DSP is still needed.** The current output has no makeup gain/AGC/EQ/expander/limiter; the speech-path capture shows the virtual mic level tracking the raw mic with no loudness normalization.

## 6. Remaining P0 acceptance items

- [ ] Run the full **30-minute** latency benchmark with the chosen default:
  ```powershell
  .\.venv\Scripts\python.exe tools\bench_latency.py --minutes 30 --threads 3 --block-ms 40
  ```
- [ ] Run the full **60-minute** drift soak:
  ```powershell
  .\.venv\Scripts\python.exe tools\soak_drift.py --minutes 60
  ```
- [ ] Select **CABLE Output (VB-Audio Virtual Cable)** as the microphone in a real call app (Discord/Zoom/Teams/OBS/browser) and confirm the app receives audio. The device route is verified; the app-side selection is the remaining manual check.
- [ ] Optional: run `tools\loopback_capture.py --seconds 10 --pipeline` while speaking normally to capture a stronger real-speech baseline.

## 7. Reproduce

```powershell
# 1. VB-CABLE loopback
.\.venv\Scripts\python.exe tools\loopback_test.py --seconds 2

# 2. End-to-end route with simultaneous raw/virtual capture
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 8 --pipeline --play-wav voice.wav --play-gain-db 15 --play-seconds 6

# 3. Per-block latency
.\.venv\Scripts\python.exe tools\bench_latency.py --seconds 120 --threads 3 --block-ms 40

# 4. Clock drift
.\.venv\Scripts\python.exe tools\soak_drift.py --seconds 60
```

Reports and WAV captures are written under `test-output/` (gitignored).

## 8. Next step

Proceed to **P1a**: refactor into the `ownvoice/` package with 48 kHz WASAPI I/O, explicit 48k↔16k resampling, callback/ring-buffer threading, fail-closed policy, startup warm-up, drift control, and offline golden-parity tests against the current VoxLock path.
