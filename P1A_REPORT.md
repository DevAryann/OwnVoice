# OwnVoice P1a report

_Date: 26 December 2026. Scope: 48 kHz pipeline skeleton, explicit resampling, worker threads, fail-closed policy, drift control, offline mode, golden parity, and runtime metrics._

## Summary

P1a is implemented and verified:

- **48 kHz WASAPI live pipeline** with capture → 48k→16k resample → VoxLock worker → 16k→48k resample → pass-through DSP → drift-controlled output ring → render.
- **Fail-closed behavior**: output is muted until ready; worker exceptions and unhealthy state fade to silence; sequence gaps insert silence; raw microphone audio is never written to the output path.
- **Drift control**: PI-controlled fractional output resampler with hard insert/drop fallback; 60 s live run stayed near the 100 ms target fill with no hard inserts/drops and no underruns/overruns.
- **Offline mode** and **golden-parity tests** against direct VoxLock.
- **Runtime metrics**: RTF, p50/p95/p99/max block time, deadline misses, gaps, late blocks, capture drops, output underruns/overruns, ring fill, drift correction, and endpoint rates.
- **24 tests pass** (`python -m unittest discover -s tests -v`).

## Implemented layout

```text
ownvoice/
  __init__.py
  config.py                 # dataclass config + TOML loading/validation
  legacy.py                 # old 16 kHz synchronous prototype (live.py --legacy)
  audio/
    devices.py              # WASAPI device resolution
    resampler.py            # StreamingResampler + FractionalResampler
    ring.py                 # bounded mono RingBuffer with xrun counters
    wav.py                  # 16-bit PCM WAV I/O
  model/
    extractor.py            # Extractor protocol + VoxLockExtractor + enrollment loader
    worker.py               # ModelWorker with seq-gap handling and deadline tracking
  dsp/
    chain.py                # DspChain (pass-through in P1a)
  pipeline/
    types.py                # AudioBlock
    health.py               # PipelineHealth + MuteGate
    metrics.py              # RuntimeMetrics
    offline.py              # file-based offline pipeline + CLI
    live.py                 # LivePipeline (threads, callbacks, drift control)
  eval/
    metrics.py              # level/spectrum/delay metrics
configs/
  default.toml              # default P1a configuration
tests/
  test_config.py
  test_resampler.py
  test_policy.py
  test_live_policy.py
  test_golden_parity.py
```

`live.py` is now a thin CLI wrapper around `LivePipeline`; `live.py --legacy` runs the old prototype. `requirements.txt` adds `numpy` and `tomli` (Python < 3.11).

## Verification

### Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Result: **24 tests passed** in ~5.8 s.

Coverage includes:

- Config defaults, TOML loading, unknown-key rejection, invalid-rate rejection, fail-open guard.
- 48k→16k→48k round-trip correlation/RMS, fractional resampler identity and ratio behavior, ring-buffer overflow/underflow semantics.
- `PipelineHealth`, `MuteGate` fade-in/fade-out, `ModelWorker` exception → unhealthy, sequence-gap silence insertion, late-block dropping.
- Render-callback policy: muted before ready, fade-in when ready/healthy, fail-closed silence when unhealthy, fade-out on stop.
- **Golden parity**: pipeline model output matches direct `voxlock.Stream` sample-for-sample on the same 16 kHz blocks; 48 kHz output matches the same 16k→48k resampler applied to the reference; offline WAV round-trip.

### Live 60 s run

```powershell
.\.venv\Scripts\python.exe live.py --duration 60 --log-interval 10
```

| Metric | Result |
|---|---:|
| Model blocks | 1495 |
| RTF | ~0.65 |
| p50 / p95 / p99 | 25.5 / 31.2 / 33.8 ms |
| Max block time | 42.5 ms |
| Deadline misses | 1 / 1495 (0.07%) |
| Sequence gaps / late blocks | 0 / 0 |
| Capture drops | 0 |
| Output underruns / overruns | 0 / 0 |
| Output ring fill | ~95–108 ms (target 100 ms) |
| Hard inserts / drops | 0 / 0 |
| Drift correction | converging around the measured endpoint drift |

The single 42.5 ms block is a minor tail spike; p99 remains well under the 40 ms budget. The 30 s run had 0 misses.

### End-to-end VB-CABLE capture

```powershell
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 8 --pipeline --play-wav voice.wav --play-gain-db 15 --play-seconds 6
```

- Pipeline launched with WASAPI mic `[21]` and WASAPI `CABLE Input` `[17]` at 48 kHz.
- Raw mic and `CABLE Output` recorded simultaneously; virtual mic received processed audio.
- Envelope delay: **~270 ms** (waveform correlation low due to model filtering; envelope correlation 0.878).
- High-band ratio (≥8 kHz): raw `−23.8 dB` → virtual `−39.2 dB` (still 16 kHz bandwidth).
- Virtual mic speech-active RMS was ~14 dB below raw mic because P1a has no makeup gain/AGC yet (expected; P1b).

### Latency breakdown (measured)

| Component | Approximate contribution |
|---|---:|
| Output ring target fill | 100 ms |
| Block accumulation (40 ms) | 40 ms |
| VoxLock algorithmic latency | 24 ms |
| Resampler hold + scheduling | ~5–10 ms |
| WASAPI/VB-CABLE loopback + host buffers | ~76 ms |
| **Measured end-to-end envelope delay** | **~270 ms** |

The 100 ms target fill is conservative. Lowering `drift.target_fill_ms` in `configs/default.toml` trades safety margin for latency; tune after a longer drift soak.

## P1a exit criteria

| Criterion | Status |
|---|---|
| Pipeline runs live at 48 kHz | **Met** — WASAPI 48 kHz capture/output verified through VB-CABLE |
| No raw mic audio reaches virtual mic on deadline miss, startup, or crash | **Met** — startup muted, unhealthy fade to silence, worker exception handling, gap silence; covered by tests |
| Latency budget measured | **Met** — ~270 ms end-to-end measured and broken down |
| Golden parity passes | **Met** — 24 tests pass, including direct VoxLock parity |

## Known limitations / next steps

- **DSP is pass-through.** Output is still quiet and 16 kHz-bandwidth; P1b adds HPF, presence EQ, speech-gated makeup/AGC, downward expander, and look-ahead limiter.
- **Drift PI gains** are stable over 60 s but should be tuned with a longer soak; the controller is still converging toward the measured endpoint drift.
- **Output ring target fill** is 100 ms; consider reducing after longer stability data.
- **No automatic restart yet.** On failure the pipeline mutes and stops; supervisor restart is a later production step.
- **Real call-app selection** (Discord/Zoom/Teams/OBS) remains a manual check.

## Reproduce

```powershell
# Tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Offline pipeline
.\.venv\Scripts\python.exe -m ownvoice.pipeline.offline --input voice.wav --output test-output\offline_voice.wav --sample voice.wav

# Live smoke test
.\.venv\Scripts\python.exe live.py --duration 30 --log-interval 5

# End-to-end VB-CABLE capture
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 8 --pipeline --play-wav voice.wav --play-gain-db 15 --play-seconds 6
```
