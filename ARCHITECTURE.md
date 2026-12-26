# OwnVoice architecture plan

_Status: proposed plan for further progress. Based on [`research.md`](research.md) (26 Dec 2026) and the current prototype at commit `899064e`._

## 1. Purpose and scope

OwnVoice is a Windows virtual microphone that keeps the enrolled user's voice and suppresses other voices. The research establishes that:

- **VoxLock 1.4.0 (`int8`, 16 kHz) stays the extraction core for now.** No verified native-48 kHz enrolled CPU model is ready to replace it.
- **The "quiet and dull" problem is mostly the output path**, not the model: the prototype has no makeup gain, speech-gated AGC, EQ, expander, limiter, explicit 48 kHz resampling, or clock-drift control.
- **The next technical unknown is the real Windows loopback path**, not a new model.
- **Do not port to Rust yet.** Settle model choice, DSP tuning, failure behavior, and evaluation in Python first; port the stable host/DSP once.

This plan defines the target architecture, module boundaries, data flow, failure policy, evaluation harness, and phased roadmap to move from the current two-script prototype to a validated Phase 1 pipeline and then a production Windows host.

### Goals

1. 48 kHz capture and 48 kHz virtual-microphone output with explicit, high-quality resampling around the 16 kHz VoxLock core.
2. A dedicated model worker with bounded queues, fixed pipeline delay, and **fail-closed** behavior (never pass raw microphone audio to the virtual mic on a miss, startup, or crash).
3. A configurable post-processing DSP chain: high-pass → presence EQ → speech-gated makeup/AGC → downward expander → look-ahead limiter.
4. Drift-controlled output queue so long calls do not underrun or accumulate delay.
5. An offline evaluation harness that measures target preservation, leakage, perceptual quality, level/dynamics, and real-time behavior on a local held-out set.
6. A clean path to evaluate high-band options and a native-48 kHz core without destabilizing the default strict-isolation pipeline.

### Non-goals (for this phase)

- Full-band (8–24 kHz) fidelity from the VoxLock core. Upsampling and EQ cannot recover missing high frequencies.
- Biometric authentication or any security boundary. TSE is not verification.
- Rust rewrite, installer, tray app, or virtual audio driver development before the Python pipeline and evaluation are settled.
- Replacing VoxLock with a speaker-agnostic denoiser or primary-speaker isolator (Inworld, DeepFilterNet, etc.).

## 2. Gap analysis: current prototype vs target

| Area | Current (`live.py` / `enroll.py`) | Target Phase 1 |
|---|---|---|
| Sample rate | 16 kHz capture and output; PortAudio/Windows may resample implicitly | 48 kHz capture and output; explicit 48k→16k→48k polyphase resampling |
| Device path | `sounddevice` default host API preference (MME/DirectSound first) | WASAPI shared mode, event-driven, native device format; MME/DirectSound not the production path |
| Threading | Single synchronous read → infer → write loop | Capture thread → bounded ring → model worker → DSP/output feeder → render thread |
| Model chunking | 40 ms (640 samples), `int8`, 2 threads | Same default; configurable threads/block size; p99 deadline tracking |
| Failure policy | Writes only complete blocks; no explicit miss handling; raw mic could pass if model bypassed | Fail closed: fade to silence/comfort noise on late/invalid block; fail-open only as explicit debug flag |
| Startup | Model loaded, then immediately streams | Load model, enroll, warm up streams, prime fixed delay, fade in; output muted until healthy |
| Output conversion | Mono duplicated to stereo at 16 kHz | Upsample to 48 kHz, float32, mono duplicated to stereo |
| Clock drift | None; fixed-block locking | Async output queue with target fill, PI-controlled fractional resampler, hard drop/insert fallback |
| DSP | None | HPF, presence EQ, speech-gated makeup/AGC, downward expander, look-ahead limiter |
| Config | CLI flags only | Versioned config file for all DSP/model/device/policy parameters |
| Evaluation | Ad-hoc synthetic test | Offline harness with fixed metrics and acceptance gates |
| Enrollment | 10 s 16 kHz WAV in repo folder | Same for now; later encrypted-at-rest local storage |

## 3. Target architecture

```text
┌──────────────────────────── Windows audio host (WASAPI shared, 48 kHz mono float) ────────────────────────────┐
│                                                                                                               │
│  Microphone ──► capture callback ──► capture ring (bounded)                                                   │
│                                            │                                                                  │
│                                            ▼                                                                  │
│                                   capture worker thread                                                       │
│                                   • 48k→16k polyphase resample (3:1)                                         │
│                                   • accumulate 40 ms blocks (640 samples @ 16 kHz)                            │
│                                   • push to model input queue (bounded)                                       │
│                                            │                                                                  │
│                                            ▼                                                                  │
│                                   model worker thread                                                         │
│                                   • VoxLock Stream.push(block)                                                │
│                                   • int8, 2 ONNX threads (default)                                            │
│                                   • 16 kHz isolated voice, 24 ms behind input                                 │
│                                   • push to post-model queue (bounded)                                        │
│                                            │                                                                  │
│                                            ▼                                                                  │
│                                   DSP / output feeder thread                                                  │
│                                   • 16k→48k polyphase resample                                                │
│                                   • HPF 80 Hz → presence EQ → speech-gated makeup/AGC                        │
│                                   • → downward expander → look-ahead limiter                                  │
│                                   • write to drift-controlled output ring                                     │
│                                            │                                                                  │
│                                            ▼                                                                  │
│                                   render callback ──► "CABLE Input" (48 kHz, 2 ch float32)                    │
│                                                                                                               │
│  Optional experiment (disabled by default):                                                                   │
│  original 48 kHz mic ──► delay align ──► HPF ~7 kHz ──► sibilance gate from isolated voice ──► low-level mix   │
└───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Key invariant:** capture the 48 kHz microphone stream once. Both the model path and any optional high-band sidechain use that same captured stream and clock; never open a second microphone stream for the sidechain.

**Key invariant:** no model inference, blocking allocation, or unbounded work in an audio callback. Callbacks only copy to/from preallocated bounded rings.

## 4. Component design

### 4.1 Audio I/O layer

- **Python prototype:** use `sounddevice` with the WASAPI host API explicitly selected, native device format (typically 48 kHz, 32-bit float), mono capture and stereo output. Keep blocking reads/writes in dedicated threads for simplicity; keep the callback path free of heavy work.
- **Production (later, Rust):** direct WASAPI shared-mode event-driven I/O, MMCSS priority (`AvSetMmThreadCharacteristicsW`), preallocated buffers, no allocation in the audio path.
- **Device resolution:** resolve by name/index with explicit host API; list devices with host API and native sample rate. Default output remains `CABLE Input`; default input is the system default microphone.
- **Format handling:** capture at the device's native rate (usually 48 kHz). If a device is not 48 kHz, resample explicitly to 48 kHz at the boundary rather than relying on hidden Windows conversions. Output is always 48 kHz float32, mono duplicated to 2 channels for VB-CABLE.
- **Startup/shutdown:** open streams only after model and enrollment are ready; fade in on start; fade out and drain on stop; never leave the virtual mic unmuted with unprocessed audio.

### 4.2 Resampling

- Use high-quality polyphase FIR / windowed-sinc resampling for 48k→16k and 16k→48k. `voxlock.Resampler` (24 zero crossings, Kaiser β=8, rolloff 0.95) is a good reference implementation; a SciPy/NumPy equivalent or a shared implementation is acceptable for the prototype.
- Track and account for filter group delay in the latency budget and in delay alignment for the optional high-band path.
- Keep resampler state per stream; reset on pipeline restart.
- Do not use linear interpolation or OS resampling for the production path.

### 4.3 Model engine and worker

- Wrap `voxlock.VoxLock(precision="int8", threads=2)` and `model.stream(enrollment_sample)` behind an `Extractor` interface so the core can later be swapped (e.g. PureVox V4, Scicom student) without changing the pipeline.
- Enrollment: load `voice.wav` (16 kHz mono, at least 3 s; 8–12 s recommended). VoxLock consumes the loudest 3 s in the first 30 s. Validate length and level at startup.
- Chunking: default 40 ms (640 samples @ 16 kHz), `int8`, 3 ONNX threads on this PC. P0 measured 2 threads/40 ms missing 1.5% of deadlines (p99 40.9 ms) while 3 threads/40 ms had 0 misses (p99 33.0 ms); 2 threads/80 ms is the lower-CPU fallback. Configurable to 2 threads or 80 ms blocks if needed. Do not use fp32 live.
- Streaming semantics: preserve VoxLock's 512-point STFT / 128 hop, reflect padding, LSTM state `h`/`c`, overlap-add, `GAIN = -0.5`, and 24 ms algorithmic latency. Do not reimplement these in the prototype; call `Stream.push()` / `Stream.flush()`.
- Worker loop: pull 16 kHz blocks from the model input queue, call `push()`, timestamp the result, push to the post-model queue. Track per-block processing time and missed deadlines.
- Warm-up: before unmuting, run a short warm-up (e.g. silence or low-level noise) through the stream to prime STFT/LSTM state and fixed delay. On restart, reset state and re-prime.
- Fixed delay: account for 2 chunks of jitter buffer + 24 ms model latency + resampler hold + DSP lookahead. Expose the total as a pipeline delay for alignment and diagnostics.

### 4.4 DSP chain

All stages are configurable and can be bypassed individually for A/B testing. Starting points from the research:

| Stage | Starting setting | Purpose / notes |
|---|---|---|
| Makeup gain / level target | Speech-active RMS ≈ −20 dBFS at output; clamp fixed gain to roughly −6…+15 dB | Restores perceived level; tune against the actual call app. Do not keep the limiter working constantly. |
| High-pass filter | 2nd-order (12 dB/oct) around 70–100 Hz | Removes rumble, desk thumps, handling noise. |
| Presence EQ | Broad +2…+4 dB peak around 2.5–4.5 kHz (Q ≈ 0.7–1.2); optional −1…−2 dB at 200–400 Hz; optional high shelf +1…+2 dB at ~6 kHz | Reduces muffled impression within 0–8 kHz. Avoid narrow/large boosts; stop below ~7 kHz. |
| Speech-gated slow AGC | Detect active speech from isolated output (RMS hysteresis + spectral activity); attack 100–300 ms, release 1–3 s; freeze gain in pauses; limit correction to roughly ±6 dB around makeup gain | Evens out distance/mic variation without pumping up room noise or residual voices. Most important fix for "quiet, inconsistent". |
| Downward expander ("soft gate") | Threshold ≈ measured residual noise floor + 6–10 dB; ratio ≈ 2:1; attack 3–10 ms; release 150–300 ms; hysteresis 2–3 dB; max attenuation 12–18 dB, never hard zero | Reduces breath/room tails and residual leakage in pauses while preserving soft speech. |
| Look-ahead limiter | Ceiling −1.5…−1 dBTP (true peak at 48 kHz or oversampled); lookahead 2–5 ms; release 50–150 ms | Catches EQ/AGC peaks and prevents clipping; covers intersample peaks after upsampling. |
| De-esser | Not initially | Add only if presence EQ creates harshness. |

Implementation notes:

- Implement biquads (HPF, peaking EQ, shelf) with explicit coefficient calculation and state; verify frequency response in unit tests.
- Implement AGC, expander, and limiter as small stateful modules with explicit attack/release coefficients and test vectors. Avoid stacking multiple compressors.
- Speech activity detection for AGC/expander should use the isolated output only, not the raw mic, so competing voices do not open the gate.
- Keep all parameters in config; log effective config with each run.
- DSP runs at 48 kHz after upsampling (or at 16 kHz before upsampling where equivalent; prefer 48 kHz for limiter true-peak handling and EQ above 8 kHz only if high-band path is enabled). Document the chosen domain per stage.

### 4.5 Clock drift control

- Input and `CABLE Input` endpoints may use different clocks. At 100 ppm, drift is ~6 ms/min (~360 ms/hour). P0 measured ~−577 ppm relative drift on this PC over 60 s (mic −11 ppm, CABLE Input +566 ppm), i.e. ~−35 ms/min (~−2.1 s/hour); drift control is required.
- Use an async output ring with a target fill level (e.g. 50% of a 200 ms ring, tune by measurement).
- Measure fill error and drive a PI controller that adjusts a fractional output resampler ratio within a few hundred ppm (e.g. ±500 ppm).
- Hard fallback: if fill hits high/low bounds, drop or insert a small number of samples with a short crossfade to avoid clicks; log the event.
- Verify with a 60+ minute soak test watching queue depth, underruns, overruns, and correction ratio.

### 4.6 Failure, startup, and shutdown policy

- **Fail closed by default.** If a model block is late, invalid, or the worker crashes, fade the output to silence (or low-level comfort noise) over ~5–10 ms. Never pass raw microphone audio to the virtual mic.
- **Fail-open** is available only as an explicit debugging flag, clearly logged and off by default.
- **Deadline handling:** define a block budget (40 ms) and a jitter allowance (e.g. 2 blocks). If a block misses its deadline, insert silence for the gap; if the worker recovers within grace, resume; if state is suspect or the gap is large, reset the stream, re-prime, and fade back in.
- **Startup:** load model → validate enrollment → open streams → warm up → prime fixed delay → unmute with fade-in. Output stays muted until the pipeline reports healthy.
- **Shutdown:** fade out, flush model tail if appropriate, close streams, release devices.
- **Crash/watchdog:** supervisor detects worker death or stalled queue, mutes output, restarts pipeline; never leaves the virtual mic passing raw audio.

### 4.7 Configuration

Use a versioned config file (TOML or JSON) with sections for devices, model, resampling, DSP, drift control, failure policy, and experiments. CLI flags override config for quick tests. Example starting config:

```toml
[audio]
input_device = "default"
output_device = "CABLE Input"
capture_rate = 48000
output_rate = 48000
block_ms = 40

[model]
name = "voxlock"
precision = "int8"
threads = 2
enrollment = "voice.wav"

[dsp.makeup]
target_speech_rms_dbfs = -20.0
min_gain_db = -6.0
max_gain_db = 15.0

[dsp.hpf]
enabled = true
cutoff_hz = 80.0

[dsp.eq]
enabled = true
presence_hz = 3200.0
presence_gain_db = 3.0
presence_q = 0.9
low_mid_hz = 300.0
low_mid_gain_db = 0.0
high_shelf_hz = 6000.0
high_shelf_gain_db = 1.0

[dsp.agc]
enabled = true
attack_ms = 200.0
release_ms = 1500.0
max_correction_db = 6.0

[dsp.expander]
enabled = true
threshold_above_floor_db = 8.0
ratio = 2.0
attack_ms = 5.0
release_ms = 200.0
hysteresis_db = 2.5
max_attenuation_db = 15.0

[dsp.limiter]
enabled = true
ceiling_dbtp = -1.0
lookahead_ms = 3.0
release_ms = 100.0

[policy]
fail_closed = true
jitter_blocks = 2

[experiments]
high_band_blend = false
```

## 5. Threading, buffers, and latency budget

### Threads

1. **Capture callback/thread:** copy 48 kHz input into capture ring; no resampling or inference.
2. **Capture worker:** resample 48k→16k, accumulate 40 ms blocks, push to model input queue.
3. **Model worker:** run VoxLock `Stream.push()` per block; push 16 kHz output to post-model queue.
4. **DSP/output feeder:** resample 16k→48k, run DSP chain, write to drift-controlled output ring.
5. **Render callback/thread:** read from output ring, duplicate mono to stereo, write to WASAPI.

All queues are bounded. Use preallocated NumPy buffers in Python where practical; avoid per-block concatenation and GC churn in the hot path. In Rust, use SPSC ring buffers and a garbage-free audio path.

### Latency budget (target)

| Component | Approximate contribution |
|---|---|
| Capture device/host buffer | 5–20 ms |
| Block accumulation / model scheduling | 20–40 ms |
| VoxLock algorithmic latency | 24 ms |
| Resampling hold + DSP (limiter lookahead) | ~3–6 ms |
| Output host/device buffer + safety jitter | 10–40 ms |
| **Practical total** | **~70–130 ms**, plus OS scheduling |

The current Python prototype estimates 100–180 ms. Do not chase the absolute minimum at the cost of dropouts; measure p50/p95/p99 and missed deadlines, not just average RTF.

## 6. Proposed code layout

Keep the existing scripts working while introducing a package:

```text
ownvoice/
  enroll.py                  # existing enrollment CLI (keep; later add encrypted storage)
  live.py                    # thin CLI wrapper around the new pipeline
  ownvoice/
    __init__.py
    config.py                # config schema, load/validate, effective-config logging
    audio/
      devices.py             # WASAPI device discovery/resolution
      io.py                  # capture/render streams, ring buffers
      resampler.py           # 48k<->16k polyphase resampler, delay metadata
      drift.py               # output queue fill control, PI fractional resampler
    model/
      extractor.py           # Extractor protocol + VoxLockExtractor
      worker.py              # model worker thread, deadline tracking, warm-up/reset
    dsp/
      chain.py               # ordered DSP chain, bypass support
      biquad.py              # HPF, peaking EQ, shelf
      agc.py                 # speech-gated slow AGC
      expander.py            # downward expander
      limiter.py             # look-ahead true-peak limiter
      vad.py                 # speech/sibilance activity detection
    pipeline/
      graph.py               # wiring, queues, lifecycle, health state
      policy.py              # fail-closed handling, startup/shutdown, watchdog
      metrics.py             # runtime counters (RTF, p50/p95/p99, misses, queue depth)
    eval/
      harness.py             # offline file-in/file-out pipeline runner
      metrics.py             # target/leakage/quality/level metrics
      datasets.py            # local held-out set manifest
  configs/
    default.toml
  tools/
    loopback_capture.py      # record raw mic + virtual mic simultaneously
    bench_latency.py         # p50/p95/p99 block timing, 30-min run
    soak_drift.py            # 60-min queue/drift test
    compare_audio.py         # A/B metrics + blind listening export
  tests/
    test_resampler.py
    test_dsp.py
    test_policy.py
    test_golden_parity.py
```

The package should expose a file-based pipeline mode (`--input file.wav --output out.wav`) so the evaluation harness and golden tests use the exact same DSP/model code as live mode.

## 7. Core interfaces (Python sketch)

```python
@dataclass(frozen=True)
class AudioBlock:
    samples: np.ndarray      # float32, mono (n,) or (n, channels)
    sample_rate: int
    seq: int
    timestamp_ns: int

class Processor(Protocol):
    def process(self, block: AudioBlock) -> AudioBlock: ...
    def reset(self) -> None: ...

class Extractor(Protocol):
    def start(self, enrollment: np.ndarray) -> None: ...
    def push(self, samples_16k: np.ndarray) -> np.ndarray: ...
    def flush(self) -> np.ndarray: ...
    def reset(self) -> None: ...
```

- `VoxLockExtractor` wraps `voxlock.VoxLock` + `Stream` and preserves its streaming semantics.
- `Pipeline` owns the queues, worker threads, health state, and fail-closed policy.
- `DspChain` is a list of `Processor`s built from config; each stage can be bypassed.
- `EvalHarness` feeds WAV files through `Pipeline` in offline mode and collects metrics.

## 8. Evaluation harness

Do not choose models or DSP from WER alone. The harness should report all axes together:

| Axis | Metrics |
|---|---|
| Target preservation | WER/CER with one fixed ASR; target-speaker F1 / active-frame recall; deletions counted separately; listen for dropped soft syllables |
| Leakage | Output dBFS in target-silent regions; leaked words/min; SI-SDR/SIR vs clean target; ECAPA speaker similarity to target vs interferer; measure both when target speaks and when only interferer speaks |
| Perceptual quality | DNSMOS P.835 (SIG/BAK/OVRL) and P.808, NISQA, PESQ/STOI where reference exists; spectral energy 8–16 kHz and centroid; blind A/B listening |
| Level / dynamics | Speech-active RMS or LUFS, true peak, crest factor, noise floor in pauses, gain reduction over time |
| Real-time behavior | RTF, per-block p50/p95/p99, missed deadlines, loopback end-to-end latency, CPU per stream, 60-min clock-drift test |
| Robustness | Real speaker at 0.5/1/2 m; TV/podcast in room; competing voice at −6/0/+6 dB relative to target; fan/keyboard/street noise; headset vs laptop mic; enrollment same day vs another day/mic; lone target; long turn-taking |

The local held-out set should include real overlaps (another speaker, TV/podcast, lone target, long turn-taking) and be stored outside git (audio files are already gitignored). Keep a manifest with conditions and ground truth.

## 9. Phased roadmap

### P0 — Validate the real path before tuning

**Status:** tools built and initial measurements complete; see [`P0_REPORT.md`](P0_REPORT.md). Remaining: full 30-minute latency run, full 60-minute drift soak, and selecting CABLE Output in a real call app.

**Tasks**

1. Install VB-CABLE, route the pipeline, and verify a real call app sees **CABLE Output** and receives processed audio.
2. Build `tools/loopback_capture.py` to record raw mic and virtual-mic output simultaneously (same speech) and compare speech-active RMS/LUFS, true peak, spectrum above 8 kHz, noise floor in pauses, and loopback latency.
3. Build `tools/bench_latency.py` to measure actual p50/p95/p99 block time (not just average RTF) and confirm the 40 ms / 2-thread default over a 30-minute run.
4. Build `tools/soak_drift.py` for a 60-minute run watching queue growth, underruns, and drift.

**Deliverables:** baseline measurement report; loopback/latency/soak tools; confirmed real call-app route.

**Exit criteria:** real call app receives processed audio; baseline metrics recorded; p99 processing time stays under the 40 ms block budget for 30 minutes; output queue depth stays within a fixed range over 60 minutes.

### P1 — Close the quality gap

**P1a — Pipeline skeleton (no DSP yet)**

**Status:** implemented; see [`P1A_REPORT.md`](P1A_REPORT.md).

1. Refactor into the package layout with 48 kHz I/O, explicit resampling, capture/model/DSP/render threads, bounded queues, fail-closed policy, startup warm-up, and drift control.
2. Add file-based offline mode and golden-parity tests against the current `live.py` output at 16 kHz (before DSP) to prove the model path is unchanged.
3. Add runtime metrics (RTF, p50/p95/p99, misses, queue depth, gain reduction).

**Exit criteria:** pipeline runs live at 48 kHz; no raw mic audio reaches the virtual mic on deadline miss, startup, or crash; latency budget measured; golden parity passes.

**P1b — DSP chain and tuning**

**Status:** implemented; see [`P1B_REPORT.md`](P1B_REPORT.md). Objective A/B metrics pass; blind listening A/B WAVs are saved under `test-output/eval_*`.

4. Implement HPF, presence EQ, speech-gated makeup/AGC, downward expander, and look-ahead limiter with config and bypass.
5. Build the offline evaluation harness and run A/B against raw mic and plain VoxLock.
6. Tune target RMS, EQ, AGC, expander threshold, and limiter by blind listening and level metrics.

**Exit criteria:** DSP version beats plain VoxLock on blind listening and level/leakage metrics without increasing background words significantly; no clipping; true peak ≤ −1 dBTP; speech level stable across near/far positions without audible pumping.

**P1c — High-band and core-model experiments**

7. Build the local held-out set of real overlaps and report leakage, target preservation, quality, and latency together.
8. Compare high-band options on that set: (a) no high band (default), (b) gated high-band blend (opt-in, delay-aligned, HPF ~7 kHz, sibilance-gated, −12…−18 dB, labelled "may leak sibilance"), (c) AP-BWE or ClearerVoice SR offline. Decide whether the default stays strict or offers an opt-in "natural highs".
9. Evaluate **PureVox V4** raw ONNX on Windows CPU: verify claimed RTF/latency, then run real overlapping speech and lone-target tests. Only consider a native-48 kHz switch if it holds up.
10. Optionally benchmark Scicom's CPU student on the same local set if its licence is acceptable.

**Exit criteria:** documented decision on default high-band policy; documented decision on whether to keep VoxLock or trial a replacement core; all experiments reproducible via the harness.

### P2 — Production host

11. Port the frozen host/DSP to Rust once at least two port triggers are met (frozen chain with golden tests, always-on daily use, Python latency/packaging bottleneck, or signed installer need). Choose:
    - **Option A:** Rust host + `ort` (ONNX Runtime bindings) + Rust DSP, reimplementing VoxLock streaming glue faithfully and validating with golden WAV parity tests.
    - **Option B:** Rust host + sherpa-onnx C API for VoxLock + Rust DSP, verifying online streaming semantics match VoxLock 1.4.0.
12. Add WASAPI event-driven I/O, garbage-free audio path, MMCSS priority, drift control, fail-closed handling, and golden-parity tests.
13. Productize: encrypted-at-rest local enrollment, model download with revision/hash pinning, crash-safe startup, mute hotkey, clear privacy statement, and installer strategy for VB-CABLE (check redistribution terms; simplest path is requiring users to install it).

## 10. Testing strategy

- **Unit tests:** resampler frequency response and delay; biquad coefficients; AGC/expander/limiter step responses and attack/release; drift controller convergence; config validation.
- **Golden parity tests:** offline pipeline output matches reference VoxLock `Stream` output sample-for-sample (within tolerance) before DSP; Rust port matches Python golden WAVs.
- **Policy tests:** simulated late blocks, worker crash, queue overflow/underflow, startup/shutdown — assert output is silence/fade and never raw mic.
- **Integration tests:** file-in/file-out pipeline; loopback capture; device open/close; 30-minute latency run; 60-minute drift soak.
- **Evaluation regression:** run the held-out set on every DSP/model change and compare against stored baselines.

## 11. Risks and open decisions

| Risk / decision | Current stance | How to resolve |
|---|---|---|
| Strict isolation vs natural sound | Default strict (no high-band blend); opt-in experiment only | Blind listening + leakage metrics on local held-out set (P1c) |
| PureVox V4 maturity | Treat all claims as hypotheses; experiment only | Reproduce RTF/latency and real-overlap quality on Windows CPU (P1c) |
| VoxLock evidence is mostly ASR-based and author-run | Keep as core; validate listening quality locally | Local held-out set + perceptual metrics (P1b/P1c) |
| Enrollment drift | Re-enroll on mic/room/headset change; keep clips local and out of git | Document workflow; later encrypted-at-rest storage (P2) |
| Not a security control | Explicitly documented; similar voices can leak | Keep privacy/limits language in README and UI |
| Windows route unverified | Highest-priority unknown | P0 loopback validation before tuning |
| VB-CABLE redistribution | Donationware; check terms before bundling | Require user install or license alternative (P2) |
| Python latency tails / GC | Acceptable for research; measure p99 | Rust port when triggers met (P2) |

## 12. Acceptance gates (definition of done for Phase 1)

- No raw-mic audio reaches the virtual mic on a deadline miss, startup, or crash (default mode).
- No clipping at 48 kHz; true peak ≤ −1 dBTP; speech level stable across near/far mic positions without audible pumping.
- p99 processing time stays under the block budget for at least 30 minutes; output queue depth stays within a fixed range over 60 minutes.
- The DSP version beats plain VoxLock output on local blind listening and on level/leakage metrics, without increasing background words significantly.
- All parameters are config-driven and the evaluation harness reproduces the comparison from a clean checkout.
