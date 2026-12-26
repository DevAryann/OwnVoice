# OwnVoice research: the best practical Windows pipeline for an enrolled-user “only my voice” microphone

_Research date: 26 December 2026. This document records research and recommendations only; it does not change the prototype code._

## 0. Recommendation at a glance

1. **Keep VoxLock 1.4.0 (`int8`, 16 kHz) as the extraction core for now.** It is the strongest shipped, CPU-capable, open-source target-speaker extractor matched to a pre-recorded enrollment clip. No verified native-48 kHz, enrolled, real-time CPU model is ready to replace it today.
2. **The “quiet and low quality” problem is mostly the output path, not a broken model.** VoxLock is a 16 kHz model (8 kHz of audio bandwidth) with a scale-preserving wrapper and no loudness processing. The prototype then sends that output straight to the virtual microphone: no makeup gain, no speech-gated AGC, no EQ, no expander/gate, no limiter, no explicit 48 kHz resampling, and no clock-drift control.
3. **Build the first real pipeline around VoxLock:** 48 kHz capture and output, high-quality 48k→16k→48k resampling, VoxLock in a dedicated worker, then high-pass → gentle presence EQ → speech-gated makeup/AGC → downward expander → look-ahead limiter. Use fail-closed behavior on missed deadlines and a drift-controlled output queue.
4. **Do not promise full-band sound from the VoxLock core yet.** Upsampling and EQ can make it sound fuller and more consistent, but they cannot recover 8–24 kHz. Treat a gated high-band blend from the original mic as an opt-in experiment (it can leak competing high-frequency speech), and neural bandwidth extension from the isolated 16 kHz voice as a second experiment (it can invent sibilance, but cannot leak another speaker by construction). A native 48 kHz enrolled TSE should replace the core only after independent testing.
5. **Do not port to Rust yet.** Finish model choice, DSP tuning, failure behavior and evaluation in Python first. ONNX Runtime does the inference in C++ either way, so Rust will not materially speed up VoxLock; it pays off for the production Windows host/DSP, packaging and tail-latency control after the processing chain is settled. Port the stable host/DSP once, then keep Python only for offline testing.

## 1. What the prototype does today

- [`enroll.py`](enroll.py) records a 10 s, 16 kHz mono enrollment clip to `voice.wav`. VoxLock actually consumes exactly 3 s; when given a longer clip it takes the loudest 3 s in the first 30 s.
- [`live.py`](live.py) opens the microphone and an output at 16 kHz, reads 40 ms blocks (640 samples), runs `voxlock.VoxLock(precision="int8", threads=2)`, and writes the returned audio to `CABLE Input` (VB-CABLE), duplicated to stereo.
- VoxLock's streaming STFT uses a 512-sample window and 128-sample hop at 16 kHz. The package's own `Stream.push()` documents the model output as **24 ms behind the input** and applies `GAIN = -0.5` to undo the network's roughly 2× output scaling. There is no loudness stage after that.
- The file `voice.wav` exists, but VB-CABLE is not installed on this machine, so the real microphone → Windows virtual cable → call app path has not yet been tested. Simulated streams and device opening were tested.

### What was measured on this PC before this report

- Synthetic overlapping-speech test (16.4 s, 640-sample blocks, VoxLock `int8`): mix RMS −18.2 dBFS, clean target −19.9 dBFS, VoxLock output −19.1 dBFS. Target correlation 0.981; residual background correlation 0.077.
- Average real-time factor (RTF; lower than 1.0 keeps up) on this 16-core PC:

| Setting | RTF |
|---|---:|
| 640-sample (40 ms) blocks, 1 thread | 1.02 |
| 640-sample blocks, 2 threads (current default) | 0.70 |
| 640-sample blocks, 3 threads | 0.60 |
| 640-sample blocks, 4 threads | 0.59 |
| 640-sample blocks, automatic thread count | 0.56 |
| 1280-sample (80 ms) blocks, 2 threads | 0.55 |
| 1280-sample blocks, 3 threads | 0.47 |
| 2560-sample (160 ms) blocks, 4 threads | 0.37 |

These are **average RTFs on one synthetic clip**, not p95/p99 latency or missed-deadline rates. The strong 3-to-4-thread plateau is why 2 threads is the sensible default for 40 ms blocks, with 3 threads or 80 ms blocks as the next stability options.

## 2. Why it sounds quiet and low quality

| Symptom | Most likely cause | Evidence | What fixes it |
|---|---|---|---|
| Quiet, inconsistent level | No makeup gain or AGC after VoxLock | The network is trained with a scale-invariant objective and VoxLock's wrapper restores roughly input level (`GAIN = -0.5`). It does not normalize to call loudness. In the synthetic test the output was actually 0.8 dB above the clean target and 0.9 dB below the mix, so overall attenuation alone is not the explanation. In real use, suppression of room energy and speech gaps makes the result feel quieter, and low mic gain carries straight through. | Calibrated makeup gain, speech-gated slow AGC, and a limiter |
| Dull, muffled, “phone-like”, lacking air | 16 kHz sample rate means only 0–8 kHz is represented | A normal 48 kHz microphone captures to 24 kHz; a 16 kHz output cannot contain 8–24 kHz sibilance, breath and “air”. Sample rate and bandwidth are different: resampling to 48 kHz does not add that content back. | Presence EQ in the 2–5 kHz region; optional gated high-band blend or bandwidth extension; native 48 kHz TSE if full-band fidelity is required |
| Thin or noisy tails, audible breath/room/hum | No high-pass or expander; VoxLock is tuned for ASR, not listening comfort | VoxLock removes competing speech but is not perfect, and there is no gate after it. The model is trained mostly for word accuracy. | 70–100 Hz high-pass, conservative downward expander, limiter |
| Pumping or boosted background (when compression is added naively) | A normal AGC would turn up room tone in pauses | The model output is the only sidechain if gain is not speech-gated. | Update AGC only on speech-active frames and freeze in pauses; gate after or scale thresholds from the measured noise floor |
| Choppy audio, growing delay, dropouts | Synchronous read → infer → write loop with no worker, jitter buffer, or drift correction | `live.py` writes only complete 640-sample blocks from `pending`; input and output endpoints can have slightly different clocks. At 100 ppm, clocks drift about 6 ms per minute, eventually causing buildup or underruns. Average RTF hides tail spikes. | Dedicated inference worker, bounded queues, event-driven WASAPI I/O, drift-correcting output resampler |
| Occasional leakage or the wrong voice is suppressed | Enrollment mismatch, similar voices, overlapping loud speech | VoxLock takes the loudest 3 s of the supplied clip; a clip recorded on another mic/room/day is a different acoustic condition. The model is English-trained, single-caller oriented, and not a biometric authenticator. | Enroll in the actual mic/room/position; repeat enrollment after changes; test similar voices and don't use it as a security boundary |
| Small extra quality loss from quantization | `int8` model | VoxLock reports `int8` at 99.8% of fp32 quality (5.11% vs 4.95% WER on its benchmark); `int8` keeps up on CPU while fp16/fp32 were ~1.63–1.65× real time in 20 ms chunks in the author's test. | Stay on `int8` for live use; use fp32 only as an offline quality reference |

Two important non-causes:

- **The 24 ms algorithmic latency does not cause dullness.** It is only a delay; the prototype's total 100–180 ms estimate is dominated by buffering and processing, not the model window.
- **The model is not “broken” because output is quiet.** The synthetic check shows correct scale and good separation. The listening chain around it is incomplete.

## 3. What “only my voice” can mean

| Category | What it keeps | Knows your enrolled voice? | Example |
|---|---|---|---|
| Active noise cancellation | Cancels sound acoustically or with phase | No | Headphone ANC |
| Noise suppression / speech enhancement | All speech, removes non-speech noise | Usually no | DeepFilterNet, RNNoise, Krisp-style denoise |
| Primary-speaker isolation | The dominant/louder speaker, removes noise and quieter others | No | Inworld Voice Isolator |
| Target-speaker extraction (TSE) | The speaker matching an enrollment embedding | Yes | VoxLock, Scicom, PureVox enrolled mode |
| Biometric authentication | Verifies identity for access | Yes, for verification | Not a microphone filter; do not confuse with TSE |

OwnVoice needs **enrolled TSE**. Speaker-agnostic denoisers and primary-speaker isolators are not substitutes for the core, even when their audio is 48 kHz.

## 4. Model and software comparison

### Open models

| System | Task, enrollment, sample rate | Cost / availability | Evidence | Licence | Verdict |
|---|---|---|---|---|---|
| **VoxLock 1.4.0** ([repo](https://github.com/arbazsiddiqui/voxlock), [paper](https://arxiv.org/abs/2610.40727), [HF](https://huggingface.co/arbazsiddiqui/voxlock)) | Enrolled TSE (3 s clip), 16 kHz, causal, 27M parameters, 24 ms algorithmic latency | `int8` 74 MB; `int8-full` 71 MB; `fp16` 47 MB; `fp32` 94 MB. CPU-viable; 40 ms chunks at 2 threads gave RTF 0.70 on this PC | Author-run Krisp benchmark: 4.95% WER vs 23.21% unprocessed; 9 background words leaked over 85.3 min vs 130 for Krisp VI 2.5 Default. AMI blind/wearer test also reported. Independent Scicom paper reproduced the ballpark on its own sets. | Apache-2.0 (code and weights) | **Keep as current core.** Best documented fit for CPU + enrollment. Caveats: author-run comparison, English training, ASR-centric metrics, leakage/overlap can still happen. |
| **Scicom “The Voice on the Line”** ([paper](https://arxiv.org/abs/2610.35272), [HF collection](https://huggingface.co/collections/Scicom-intl/voice-isolator)) | Enrolled/self-enrolled TSE, 16 kHz, causal; 555M flagship (GPU), 22.1M and 9.8M CPU students | Students run live on one CPU thread in the paper; GPU release is large; 16 kHz only | Independent(ish) evaluation with VoxLock as baseline: flagship beats VoxLock on 60 s AMI windows (16.13% vs 23.66% WER for VoxLock live) and across nine test sets (14.77% vs 18.04%), but is worse on lone-caller calls (5.58% vs 2.92%) and uses a loudest-3 s self-enrollment. Distilled CPU students keep most of the gains. | Models are on HF; **verify each checkpoint's licence and terms before shipping** | **Watch and benchmark the CPU students.** Not a 48 kHz upgrade; could be an alternative if long multi-speaker calls matter more than lone-caller fidelity. |
| **Inworld Voice Isolator v1.5 realtime** ([repo](https://github.com/inworld-ai/voice-isolator), [model card](https://github.com/inworld-ai/voice-isolator/blob/main/MODEL_CARD.md), [VIBE](https://github.com/inworld-ai/voice-isolator/blob/main/bench/README.md)) | Primary-speaker isolation / denoising, **no enrollment**, 48 kHz, 58.2M realtime; causal with 0/20/40 ms lookahead, 63 ms at 20 ms | PyTorch/CUDA first; 20 ms pushes were slower than realtime even on an RTX 5080 in a third-party test; CPU was nowhere near live | Vendor VIBE denoising score 0.718 realtime / 0.768 offline, but the benchmark is Inworld-run on an internal set and checkpoints were chosen with those scores in view. Third-party synthetic test: with four voices at caller level, realtime SI-SDR went 0.0 → −0.9 dB and Whisper WER 31% → 72%; a quieter rival talker was kept. Model card: in overlap it keeps the louder voice and “voices at similar levels are usually both kept.” It explicitly does **not** rebuild missing high frequencies. | Apache-2.0 (code and weights) | **Not a replacement for VoxLock.** It cannot choose your voice when someone else is louder or similar. Useful as a 48 kHz GPU/offline reference, not a CPU core for “only my voice.” |
| **PureVox V4** ([repo](https://github.com/antomanc/purevox), [release](https://github.com/antomanc/purevox/releases/tag/v4.0.0)) | Enrolled TSE, native 48 kHz, 1.69M enrolled network + 1.18M ECAPA encoder, ONNX | Claimed 30 ms algorithmic latency, 0.086 RTF on one Ryzen 7 7800X3D core; Linux PipeWire runtime; Windows port not provided | Very new: repo created 24 Dec 2026, release the same day, 0 stars at review time. Evidence is largely synthetic LibriTTS SI-SDR, 14 real-mic dev clips used during development, and 60 counterfactual two-speaker test mixtures. No independent evaluation or real multi-party crosstalk benchmark yet. | Apache-2.0 LICENSE present | **Highest-upside experiment, not production.** If its 48 kHz enrollment isolation holds up on real overlap, it would be a much better core. Test its raw ONNX on Windows on your own data before believing the latency/quality claims. |
| **tse-conv-tasnet-48k** ([HF](https://huggingface.co/penta2himajin/tse-conv-tasnet-48k)) | Enrolled TSE, native 48 kHz, causal, zero lookahead, 1.45M params, ECAPA 192-d embedding, streaming ONNX | Small and lightweight; community project | +8.55 dB SI-SDR on 500 synthetic VCTK target + different VCTK interferer + DEMAND noise crops; trained only on VCTK and DEMAND. No real room crosstalk, no long-call test, no perceptual listening test. | CC BY 4.0 | **Experiment only.** Too little data and too small an evaluation to trust as a daily driver. |
| **REAL-TSE / WeSep 2026** ([challenge](https://real-tse.github.io/challenge), [train code](https://github.com/merlresearch/real-tse-training)) | 16 kHz TSE research; online (≤100 ms latency) and offline tracks; realistic meeting/café mixtures | Baselines and challenge systems; offline winners are too slow and non-causal for live calls; code/checkpoints vary | VoxLock is fine-tuned from the REAL-TSE causal baseline. Challenge evaluates TER (ASR), speaker similarity, target-presence F1 and DNSMOS. It switched from DNSMOS-OVRL to P808 after teams overfit OVRL and OVRL correlated poorly with human MOS. | Mixed; check each repo/checkpoint | **Upstream research, not a drop-in.** Useful for retraining recipes and honest real-world evaluation. Everything is 16 kHz. |
| **DeepFilterNet3** ([repo](https://github.com/Rikorose/DeepFilterNet)) | Speaker-agnostic 48 kHz speech enhancement, causal, ~40 ms latency | Written partly in Rust; very low CPU; prebuilt binaries/LADSPA | VoxLock's benchmark: 13.30% WER and 22.77 leaked words/min vs VoxLock's 4.95% and 0.11 on Krisp. It keeps all speech, including other people. VIBE denoising score 0.510 vs Inworld 0.768. | MIT or Apache-2.0 | **Not an isolator.** Could be tested as a final residual-noise polisher, but it adds latency and cannot select your voice or add high band to 16 kHz VoxLock output. |
| **ClearerVoice-Studio (MossFormer2)** ([repo](https://github.com/modelscope/ClearerVoice-Studio)) | 48 kHz speech enhancement and 48 kHz speech super-resolution; audio-visual TSE at 16 kHz | Research toolkit/models; no causal, speaker-enrolled, audio-only 48 kHz model | Inworld VIBE lists `MossFormer2_SE_48K` at 0.695 denoising; useful for 48 kHz SE and super-resolution baselines. | Apache-2.0 code and weights per VIBE table | **Research reference** for bandwidth extension and 48 kHz SE; not a core replacement. |
| **AP-BWE** ([repo](https://github.com/yxlu-0102/AP-BWE)) | Speech bandwidth extension, including 16 kHz → 48 kHz, parallel amplitude + phase prediction | MIT code and weights; paper claims 18.1× real-time on one CPU (offline inference framing); no verified low-latency streaming path | A GAN-based BWE; can make isolated 16 kHz speech sound brighter, but synthesized high frequencies can contain artifacts or altered sibilance. Community ONNX/GGML ports exist but are not an integration contract. | MIT (code and weights) | **Worth an offline experiment** after the core DSP; not a first-release feature. |
| **Audio-visual TSE (Falcon, ClearerVoice AV)** | 16 kHz TSE using mouth/face video | Needs a camera and crop pipeline | Extra modality and 16 kHz audio | Varies | Out of scope for an audio-only mic |

### Existing software alternatives

| Product | What it offers | Limits for this goal |
|---|---|---|
| **Microsoft Teams voice isolation** ([admin docs](https://learn.microsoft.com/en-us/microsoftteams/voice-isolation), [support](https://support.microsoft.com/en-us/office/voice-isolation-in-microsoft-teams-calls-and-meetings-a9756ea9-4cec-44c4-aefb-6f5d17c89427)) | Enrolled voice profile stored locally; keeps the user's voice and suppresses other voices; includes an alert if a very close nearby speaker is over-suppressed | Works only inside Teams, not as a system-wide virtual mic; no external model choice or DSP control |
| **Zoom personalized audio isolation** ([Zoom support](https://support.zoom.com/hc/en/article?id=zm_kb&sysparm_article=KB0074698)) | Voiceprint-based personalized isolation inside Zoom meetings | Zoom-only; automatic voiceprint is local, optional 30 s reference recording is stored by Zoom; without a recording, laptop built-in mics may fall back to normal noise removal |
| **Altered Real-Time Pro, Isolate Biometric** ([product](https://www.altered.ai/real-time-pro/isolate), [pricing](https://www.altered.ai/real-time-pro/pricing)) | Closed commercial voiceprint isolation with a system-wide Windows/macOS virtual microphone; vendor says standard processing is local | Vendor claims only; 20 min/day free tier requires consent to use anonymized voice data for model improvement; paid plans for unlimited use; no openness or reproducible quality data |
| **Small wrappers/integrations** | Several community projects wrap VoxLock, Inworld or similar models | Not independently validated at review time; treat like PureVox — promising experiments, not proven products |

## 5. Recommended Windows pipeline

### Phase 1 architecture (practical and deployable)

```text
Microphone (WASAPI shared, native rate; typically 48 kHz mono float)
  │
  ├─► capture ring buffer ──► 48k→16k polyphase resample ──► 40 ms blocks
  │                                                        │
  │                                           VoxLock worker (int8, 2 threads)
  │                                                        │
  │                                             16 kHz isolated voice
  │                                                        │
  │                                             16k→48k resample
  │                                                        ▼
  │                     HPF 80 Hz → EQ (presence, optional low-mid cut)
  │                     → speech-gated makeup / slow AGC
  │                     → downward expander → look-ahead limiter
  │                                                        │
  │                                             48 kHz output ring (drift-corrected)
  │                                                        ▼
  │                                           WASAPI → "CABLE Input" (48 kHz, 2 ch)
  │
  └─► optional "Natural highs" experiment:
        original 48 kHz delayed & high-passed (~7 kHz), gated from the isolated
        voice's speech/sibilance activity, mixed in at low level (e.g. −12 to −18 dB)
```

**Use the same captured 48 kHz stream for both the model path and any high-band sidechain.** Capture it once so both paths share one clock; do not open a second microphone stream for the sidechain.

### Stage choices and reasons

| Stage | Recommendation | Why / notes |
|---|---|---|
| Capture | WASAPI shared mode, event-driven, native device format (usually 48 kHz, 32-bit float), 10–20 ms device period as a starting point | Avoid forcing 16 kHz at capture. Windows shared mode gives compatibility with VB-CABLE and typical mics; exclusive mode can be a later option if latency/format support allows. Don't use MME/DirectSound as the production path just for automatic resampling. |
| Resampling | High-quality polyphase FIR/windowed-sinc 48k→16k and 16k→48k; keep known filter delays | VoxLock's Python package includes a windowed-sinc `Resampler` (24 zero crossings, Kaiser β=8), which is a good quality reference. Explicit resampling gives control and avoids hidden Windows conversions at poor latency. |
| Model chunking | 40 ms (640 samples) blocks, `int8`, 2 ONNX threads as default; try 3 threads if p99 has spikes, 80 ms blocks if headroom is still needed | Current PC: 2 threads = RTF 0.70, 3 = 0.60; 80 ms/2 threads = 0.55. Author's Xeon: 20 ms = 110%, 40 ms = 77%, 80 ms = 61% of one core; fp16/fp32 were ~1.6× real time at 20 ms. Do not use fp32 live. Test 20 ms only if p99 and scheduling are excellent. |
| Threading | Capture thread → lock-free/bounded ring → dedicated model worker → DSP/output feeder → WASAPI render thread. No model inference or blocking allocation in the audio callback | VoxLock's own `realtime.Caller` shows the right pattern: model on its own thread, fixed delay of 2 chunks + 24 ms + resampler hold (its Pipecat wrapper reports 184 ms at 80 ms chunks and 104 ms at 40 ms chunks). In Python, ONNX Runtime releases the GIL, but avoid large array concatenations and GC churn per block. |
| Failure policy | **Fail closed:** if a block is late or invalid, fade to silence/comfort noise, do not pass the raw microphone | VoxLock's reference `realtime.Caller` sends raw audio unprocessed on misses — sensible for ASR, wrong for “only my voice,” because the raw mic contains competing voices. A fixed, generous jitter buffer makes misses rare; when they happen, silence is the safe failure. Offer fail-open only as an explicit debugging flag. |
| Startup | Load model, run enrollment, warm up streams before unmuting output; start with a short fade-in | Avoid passing raw pre-lock audio to the call. After a pipeline restart, reset STFT/LSTM state and re-prime the fixed delay. |
| Output conversion | Upsample to 48 kHz, duplicate mono to 2 channels for VB-CABLE, output float32 | Keeps the virtual cable and call app at a standard rate. Remember this alone does not create content above 8 kHz. |
| Clock drift | Async output queue with a target fill; PI-controlled fractional resampler on the output (a few hundred ppm range), plus hard drop/insert fallback on overflow/underflow | Input and `CABLE Input` endpoints may use different clocks. Fixed-block locking eventually drifts; 100 ppm = 6 ms/min = 360 ms/hour. Verify with a 60+ minute run and watch queue depth. |

### Recommended DSP chain (starting points, tune by measurement)

| Stage | Starting setting | Purpose / cautions |
|---|---|---|
| Makeup gain / level target | Boost/cut so speech-active RMS at the output is around −20 dBFS (practical starting point; tune against what your call app does). Clamp fixed gain to roughly −6…+15 dB. | Restores perceived level and consistency. Do not boost so far that the limiter is working constantly. Call apps may add their own AGC; test in the actual app. |
| High-pass filter | 2nd-order (12 dB/oct) around 70–100 Hz | Removes rumble, desk thumps, handling noise. |
| Presence EQ | Broad +2…+4 dB peak around 2.5–4.5 kHz (Q ≈ 0.7–1.2). Optional −1…−2 dB at 200–400 Hz if boxy. Optional high shelf +1…+2 dB at ~6 kHz. | Makes the 16 kHz voice sound clearer and less dull without inventing high frequencies. Avoid narrow or large boosts; stop below ~7 kHz. EQ cannot restore 8–16 kHz. |
| Speech-gated slow AGC | Detect active speech from the isolated output (e.g. RMS hysteresis + spectral activity); attack 100–300 ms, release 1–3 s; freeze gain in pauses; limit correction to roughly ±6 dB around the makeup gain | Evens out distance/mic variation without pumping up room noise or residual background voices. The single most important fix for “quiet, inconsistent” sound after makeup gain. |
| Downward expander (“soft gate”) | Threshold ≈ measured residual noise floor + 6–10 dB; ratio ≈ 2:1; attack 3–10 ms; release 150–300 ms; hysteresis 2–3 dB; maximum attenuation 12–18 dB, never hard zero | Reduces breath/room tails and residual leakage in pauses while preserving soft speech. A hard gate chops word tails and sounds worse. |
| Look-ahead limiter | Ceiling −1.5…−1 dBTP (true peak at 48 kHz or oversampled), lookahead 2–5 ms, release 50–150 ms | Catches EQ/AGC peaks and prevents clipping; adds only a few ms. Ensure intersample peaks after upsampling are covered. |
| De-esser | Not initially | The 16 kHz ceiling already reduces sibilance; add only if presence EQ creates harshness. |

A fixed makeup gain plus a slow AGC is enough; avoid stacking several compressors. Keep all parameters in a config/file so they can be swept by the evaluation harness.

### Latency budget

| Component | Approximate contribution |
|---|---|
| Capture device/host buffer | 5–20 ms |
| Block accumulation / model scheduling | 20–40 ms |
| VoxLock algorithmic latency | 24 ms |
| Resampling hold + DSP (limiter lookahead) | ~3–6 ms |
| Output host/device buffer + safety jitter | 10–40 ms |
| **Practical total** | **~70–130 ms**, plus OS scheduling; the current Python README estimates 100–180 ms |

This is acceptable for calls. Monitoring your own voice in headphones will feel delayed; don't chase the absolute minimum at the cost of dropouts.

## 6. High-band and “natural sound” options

| Option | How it works | Can it leak another voice? | Does it create real high frequencies? | Verdict |
|---|---|---|---|---|
| **0. 48 kHz I/O + DSP only** | Upsample VoxLock 16 kHz output; EQ presence; level/gate/limiter | No new leak beyond VoxLock | No; still 8 kHz max | **Ship this baseline first.** It fixes most of the perceived quiet/dull problem and is simple. |
| **1. Gated high-band blend** | Delay the original 48 kHz mic signal to match the isolated path; high-pass ~7 kHz; open the high-band path only when the isolated target is speaking strongly (ideally gate using 6–8 kHz sibilance energy from the VoxLock 16 kHz output, not just broadband RMS); mix in at −12…−18 dB | **Yes, under overlap.** When you speak, a competing voice's sibilance also passes the gate; when you don't speak the gate should close, but false triggers leak. | Yes, real mic highs when open | **Opt-in experiment only**, disabled by default for strict isolation. Must be delay-aligned sample-accurately (comb filtering otherwise) and labelled “may leak sibilance.” Do not use it as a default “only my voice” guarantee. |
| **2. Neural bandwidth extension after VoxLock** | AP-BWE or ClearerVoice SR on the isolated 16 kHz output, producing 48 kHz | **No inter-speaker leakage by construction** (only VoxLock output is used) | Synthesized, not recorded; can invent sibilance or artifacts; Inworld's model card notes BWE/restoration is a different task | **Worth an offline A/B experiment.** Prefer it over raw high-band blending if leakage must stay near zero, provided listening tests show natural sibilance and the streaming latency is acceptable. |
| **3. Native 48 kHz enrolled TSE** | Replace VoxLock with PureVox V4 or another verified 48 kHz TSE | No extra layer; model's own separation quality applies | Real high-band separation if trained at 48 kHz | **The only clean long-term full-band solution.** Wait for independent real-overlap evidence; benchmark PureVox V4 privately now. |
| **4. Parallel 48 kHz denoiser / Inworld** | Run something like Inworld on the 48 kHz mic and blend/gate | Speaker-agnostic; Inworld follows the loudest voice, not your enrolled voice | Inworld uses real high-band input, but cannot restore highs if fed VoxLock output | **Reject as the core path.** Wrong speaker-selection semantics, GPU-heavy live, and does not solve the 16 kHz bottleneck. |

**Why not simply upsample more cleverly?** Upsampling changes the sample clock, not the information content. A 16 kHz signal has no components between 8 and 24 kHz; any “air” above 8 kHz comes from the original microphone (leak risk) or from a generative model (fabrication). EQ in 2–5 kHz is the safe way to reduce the muffled impression while staying within 0–8 kHz.

## 7. How to evaluate changes

Do not choose models or DSP from WER alone. VoxLock's own comparison is ASR-centric; listening quality, bandwidth, loudness consistency and device behavior are separate axes.

| Axis | Metrics to collect | Notes |
|---|---|---|
| Target preservation | WER/CER with one fixed ASR (and target-speaker F1 / active-frame recall); listen for dropped soft syllables | Keep target transcript fixed; count deletions separately from substitutions |
| Leakage | Output dBFS in target-silent regions; leaked words/min; SI-SDR/SIR against the clean target; speaker similarity (ECAPA) to target vs interferer | Measure both when you speak and when only the other voice speaks |
| Perceptual quality | DNSMOS P.835 (SIG/BAK/OVRL) and P.808, NISQA or PESQ/STOI where a clean reference exists; spectral energy 8–16 kHz, centroid; blind A/B listening | DNSMOS-OVRL can be overfit; REAL-TSE switched to P.808 after seeing this. Don't optimize a single neural score. |
| Level / dynamics | Speech-active RMS or LUFS, true peak, crest factor, noise floor in pauses, gain reduction over time | Confirms “quiet” is fixed and pumping/limiting is under control |
| Real-time behavior | RTF, per-block p50/p95/p99, missed deadlines, loopback end-to-end latency, CPU per stream, 60 min clock-drift test | Average RTF is not enough; tail latency causes the glitches users notice |
| Robustness | Real speaker at 0.5/1/2 m, TV/podcast in room, competing voice at −6/0/+6 dB relative to you, fan/keyboard/street noise, headset vs laptop mic, enrollment same day vs another day/mic | Include **lone target** (VoxLock/Scicom both show a lone-caller trade-off) and long turn-taking |

Suggested acceptance gates before calling the pipeline done:

- No raw-mic audio reaches the virtual mic on a deadline miss, startup, or crash (default mode).
- No clipping at 48 kHz; true peak ≤ −1 dBTP; speech level stable across near/far mic positions without audible pumping.
- p99 processing time stays under the block budget for at least 30 minutes; output queue depth stays within a fixed range over 60 minutes.
- The DSP version beats the plain VoxLock output on your own blind listening and on level/leakage metrics, without increasing background words significantly.

## 8. Rust now or port later?

**Verdict: do not rewrite in Rust yet. Prototype the model + DSP + evaluation in Python, then port the production Windows host/DSP once the chain is settled.**

| Factor | Python now | Rust later |
|---|---|---|
| Model experimentation, audio metrics, listening tests | Fast; NumPy/SciPy/PyTorch/ONNX Runtime and research code are already there | Slower to explore; many evaluation libraries are Python-first |
| Inference speed | VoxLock runs through ONNX Runtime (C++), so Python is mostly glue | Same ONNX Runtime/MLAS compute; expect little or no raw inference speedup |
| Latency tails / reliability | GIL, GC, interpreter and packaging add risk in an always-on audio app | No GIL, explicit bounded buffers, MMCSS/WASAPI control, deterministic-ish audio path |
| Windows integration | `sounddevice`/PortAudio is fine for research; low-level WASAPI and installer work are awkward | Single executable, tray/startup/service, easier signed distribution; still need a virtual audio driver (VB-CABLE or licensed alternative) |
| Effort | Lowest now | Borrow checker/audio callbacks/FFI take time; wasted if the model or DSP changes |

Key reasons to wait:

- The hard open question is **product quality**: can VoxLock + DSP sound good enough, and does a high-band experiment help without leaking? That needs fast iteration, not Rust.
- **Rust does not make VoxLock faster.** The current CPU cost is inside ONNX Runtime; Rust would only trim Python glue overhead (small at 40 ms blocks).
- The audio host is the part most expensive to redo. Design it after the sample flow, latency budget, failure policy and drift strategy are validated.
- **VB-CABLE has not even been tested yet.** Validate the actual Windows route before investing in a production host.

When to port (any two of these):

1. The model + DSP chain is frozen enough that golden-output tests exist.
2. You want an always-on app for daily use across reboots or distribution to other people.
3. Python latency tails, packaging, memory footprint or startup become the bottleneck.
4. You need a single signed installer rather than a Python environment.

### Recommended port shape

- **Option A — Rust host + `ort` (ONNX Runtime bindings) + Rust DSP.** Smallest, cleanest binary. You must reimplement VoxLock's streaming glue faithfully: 512-point STFT / 128 hop, reflect padding, LSTM state `h`/`c`, enrollment outputs, overlap-add, 24 ms latency. Validate with golden WAV parity tests against Python.
- **Option B — Rust host + sherpa-onnx C API for VoxLock + Rust DSP.** VoxLock's README says it is built into `sherpa-onnx` from 2.0.1, including `online-denoiser` with `voxlock-chunk-int8.onnx`, enrollment and voice-sample options. Linking that C++ core can avoid reimplementing model glue, at the cost of a larger C++ dependency. Verify that its online streaming semantics match VoxLock 1.4.0.
- **Avoid** a permanent Python model service + Rust host unless model experiments must continue in Python at runtime; it adds IPC complexity and two runtimes for little gain.

Useful Rust building blocks (evaluate versions before committing):

| Need | Candidates |
|---|---|
| ONNX Runtime | `ort` (or sherpa-onnx C API) |
| Windows audio | `windows` crate for WASAPI directly; `wasapi`/`cpal` wrappers for prototyping; `windows` + MMCSS (`avrt` / `AvSetMmThreadCharacteristicsW`) for production |
| Resampling | `rubato` (real-time sinc/FFT resamplers) or a custom polyphase FIR for fixed 3:1 / 1:3 ratios |
| DSP | `biquad`, `dasp`, or small custom modules; implement the limiter/expander with explicit test vectors |
| Buffers | `ringbuf` / `rtrb` (single-producer, single-consumer), bounded channels |
| CLI/config/logging/tests | `clap`, `serde`, `tracing`, `hound` for WAV golden tests |

Note that VB-CABLE is third-party donationware. Check its redistribution terms before bundling; the simplest path is to require users to install it (as the prototype does) or license another virtual audio driver. A signed kernel-mode audio driver is a major separate project.

## 9. Prioritized experiments

### P0 — validate the real path before tuning

1. Install VB-CABLE, route the pipeline, and verify that a real call app sees **CABLE Output** and receives processed audio.
2. Record the raw mic and the virtual-mic output simultaneously (same speech) and compare: speech-active RMS/LUFS, true peak, spectrum above 8 kHz, noise floor in pauses, and loopback latency.
3. Measure actual p50/p95/p99 block time, not just average RTF. Confirm the 40 ms/2-thread default with a 30-minute run.
4. Test a 60-minute run for clock drift/queue growth and output underruns.

### P1 — close the quality gap

5. Add the Phase 1 DSP chain in a research branch and A/B it against raw mic and plain VoxLock. Tune target RMS, EQ, AGC, expander threshold, and limiter by blind listening and level metrics.
6. Build a local held-out set of real overlaps (another speaker, TV/podcast, lone target, long turn-taking). Report leakage, target preservation, quality and latency together.
7. Compare high-band options on that set: (a) no high band, (b) gated blend, (c) AP-BWE or ClearerVoice SR offline, and decide whether the default stays strict or offers an opt-in “natural highs.”
8. Evaluate **PureVox V4** raw ONNX on Windows CPU: verify its claimed RTF/latency, then run real overlapping speech and lone-target tests. If it holds up, it is the cleanest route to real 48 kHz. Only then consider a native-48 kHz switch.
9. Optionally benchmark Scicom's CPU student on the same local set if its licence is acceptable; it is 16 kHz but may be a stronger long-call model than VoxLock.

### P2 — production host

10. Port the frozen host/DSP to Rust; choose Option A or B; add golden-parity tests, WASAPI event-driven I/O, garbage-free audio path, MMCSS priority, drift control, and fail-closed handling.
11. Productize: encrypted-at-rest local enrollment, model download with revision/hash pinning, crash-safe startup, mute hotkey, clear privacy statement, and an installer strategy for VB-CABLE.

## 10. Open questions and risks

- **Strict isolation vs. natural sound is a real trade-off.** Any microphone high-band path can leak the occasional consonant; any BWE path fabricates some high-frequency detail. Decide which default matters more.
- **PureVox V4 is one day old at this writing.** Treat every number on its page as a hypothesis until reproduced.
- **VoxLock's evidence is strong but mostly ASR-based and author-run.** Independent tests (e.g. Scicom's paper) support the core isolation claim, but naturalness and listening comfort still need local testing.
- **Enrollment drift.** Re-enroll when changing microphone, room, headset position, or after a cold; enrollment clips are sensitive data and must stay local and out of git.
- **Not a security control.** Target-speaker extraction is not biometric verification. Similar voices can leak; do not use this for secrets or access decisions.
- **Windows route is still unverified.** The next technical unknown is not a new model; it is getting the real loopback path and measuring what the user actually hears.

## 11. Sources

- VoxLock: [paper (arXiv:2610.40727)](https://arxiv.org/abs/2610.40727), [GitHub](https://github.com/arbazsiddiqui/voxlock), [Hugging Face](https://huggingface.co/arbazsiddiqui/voxlock), [PyPI `voxlock==1.4.0`](https://pypi.org/project/voxlock/) (model cards, performance, precision, benchmarks, sherpa-onnx integration, licence).
- Scicom: [“The Voice on the Line” (arXiv:2610.35272)](https://arxiv.org/abs/2610.35272), [Hugging Face collection](https://huggingface.co/collections/Scicom-intl/voice-isolator).
- Inworld: [GitHub](https://github.com/inworld-ai/voice-isolator), [MODEL_CARD.md](https://github.com/inworld-ai/voice-isolator/blob/main/MODEL_CARD.md), [bench/README.md (VIBE)](https://github.com/inworld-ai/voice-isolator/blob/main/bench/README.md), [third-party InferenceKey review](https://inferencekey.com/research/inworld-voice-isolator-realtime-denoise).
- REAL-TSE: [challenge site](https://real-tse.github.io/challenge), [MERL training code](https://github.com/merlresearch/real-tse-training), [WeSep](https://github.com/wenet-e2e/wesep).
- PureVox: [GitHub](https://github.com/antomanc/purevox), [v4.0.0 release and model card](https://github.com/antomanc/purevox/releases/tag/v4.0.0).
- tse-conv-tasnet-48k: [Hugging Face model card](https://huggingface.co/penta2himajin/tse-conv-tasnet-48k).
- DeepFilterNet: [GitHub](https://github.com/Rikorose/DeepFilterNet).
- ClearerVoice-Studio: [GitHub](https://github.com/modelscope/ClearerVoice-Studio).
- AP-BWE: [GitHub](https://github.com/yxlu-0102/AP-BWE).
- Teams: [Manage voice isolation](https://learn.microsoft.com/en-us/microsoftteams/voice-isolation), [user setup](https://support.microsoft.com/en-us/office/voice-isolation-in-microsoft-teams-calls-and-meetings-a9756ea9-4cec-44c4-aefb-6f5d17c89427).
- Zoom: [Personalized audio isolation](https://support.zoom.com/hc/en/article?id=zm_kb&sysparm_article=KB0074698).
- Altered: [Real-Time Pro Isolate](https://www.altered.ai/real-time-pro/isolate), [pricing](https://www.altered.ai/real-time-pro/pricing), [virtual microphone](https://www.altered.ai/real-time-pro/virtual-microphone).
- VB-CABLE: [VB-Audio](https://vb-audio.com/Cable/).
