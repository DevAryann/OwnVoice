# OwnVoice — Windows virtual microphone

A tiny Windows virtual microphone that keeps your enrolled voice and suppresses other voices, using the open-source [VoxLock](https://github.com/arbazsiddiqui/voxlock) target-speaker extraction model.

This is a prototype, not a security product. The current P1b pipeline is 48 kHz WASAPI I/O with explicit resampling, worker threads, fail-closed behavior, drift control, and a post-processing DSP chain (HPF, presence EQ, speech-gated makeup/AGC, downward expander, look-ahead limiter).

## What you need

- Windows 10/11 x64
- Python 3.10+ (3.11 or 3.12 recommended)
- [VB-CABLE](https://vb-audio.com/Cable/) (donationware) — install it as administrator, then reboot
- A microphone, ideally a headset/boom mic close to your mouth

## Setup

In PowerShell, from this folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run this once in the same window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

## 1. Enroll your voice

```powershell
python enroll.py
```

- Speak normally for about 10 seconds at the distance and in the room where you will use it.
- That writes `voice.wav` in this folder.
- To pick a different microphone: `python enroll.py --list`, then `python enroll.py --device "Microphone Array"`.

## 2. Start the virtual microphone

```powershell
python live.py
```

- The first run downloads the ~74 MB VoxLock model to your Hugging Face cache.
- `live.py` runs the 48 kHz WASAPI pipeline: mic → 48k→16k resample → VoxLock worker → 16k→48k resample → DSP chain → drift-controlled output ring → **CABLE Input**.
- In Discord/Zoom/Teams/OBS/browser, select **CABLE Output (VB-Audio Virtual Cable)** as the microphone.
- Leave your speakers/headphones as your normal output device, not CABLE Input.
- Turn off the app's own noise suppression if it lets you; don't stack noise processors.
- Ctrl+C stops the filter. The output is muted until the pipeline is ready and fades to silence on failure.
- The DSP chain is enabled by default: 80 Hz high-pass, presence EQ (+3 dB at 3.2 kHz, +1 dB high shelf at 6 kHz), enrollment-calibrated makeup gain, speech-gated slow AGC, downward expander, and a −1.5 dBTP look-ahead limiter. It fixes the quiet/inconsistent level and reduces pause noise, but the core is still 16 kHz bandwidth.

To check the output through headphones before using a call app:

```powershell
python live.py --out "Headphones"
```

Use headphones, not speakers, to avoid feedback.

Useful options:

```powershell
python live.py --list
python live.py --in "Microphone Array" --out "CABLE Input"
python live.py --sample another-voice.wav
python live.py --threads 3
python live.py --duration 10 --log-interval 1   # short test run with metrics
python live.py --no-dsp                         # VoxLock-only output (A/B)
python live.py --legacy                         # old 16 kHz synchronous prototype
```

Configuration lives in `configs/default.toml` (audio devices, block size, model threads, drift PI gains, fail-closed policy, metrics interval, and all DSP stage parameters). CLI flags override the config.

## Offline mode and A/B evaluation

Record a guided raw test set (see [`RECORDING_GUIDE.md`](RECORDING_GUIDE.md)):

```powershell
python tools\record_test_set.py --set baseline
python tools\record_test_set.py --set full
```

Run the same resampling/model/DSP path on a WAV file:

```powershell
python -m ownvoice.pipeline.offline --input voice.wav --output test-output\offline_voice.wav --sample voice.wav
python -m ownvoice.pipeline.offline --input voice.wav --output test-output\offline_voice_nodsp.wav --sample voice.wav --no-dsp
```

Compare raw mic vs VoxLock-only vs VoxLock+DSP and save A/B WAVs:

```powershell
python -m ownvoice.eval.harness --input voice.wav --sample voice.wav --out-dir test-output\eval_voice
```

Create a synthetic target+interferer mixture for a leakage/level sanity check:

```powershell
python -m ownvoice.eval.harness --input voice.wav --make-mixture test-output\eval_mixture\mixture.wav --interferer-level-dbfs -20
python -m ownvoice.eval.harness --input test-output\eval_mixture\mixture.wav --sample voice.wav --out-dir test-output\eval_mixture
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers config validation, resampler/ring-buffer behavior, fail-closed policy, golden parity of the pipeline model path against direct VoxLock, and DSP stage behavior (biquad responses, makeup/AGC, expander, limiter ceiling/true peak, level stability).

## If audio is choppy or laggy

- The default is 3 CPU threads for the 40 ms blocks. In P0 testing on this PC, 2 threads missed ~1.5% of 40 ms deadlines while 3 threads had zero misses; try `--threads 2` only if your CPU is fast enough, or `--threads 4` if needed.
- Close CPU-heavy apps.
- Use a USB/headset mic rather than Bluetooth if possible.
- The P1b pipeline measured ~270 ms end-to-end through VB-CABLE (100 ms output-ring target fill + 40 ms block + 24 ms model + resampler + 3 ms limiter lookahead + WASAPI/VB-CABLE buffers). The legacy prototype is ~100–180 ms. Lower `drift.target_fill_ms` in `configs/default.toml` to trade safety margin for latency.

## Limits

- Enroll again if you change microphones, rooms, or headset positions.
- Very similar voices, loud overlapping speech, or being far from the mic can still leak.
- The model outputs 16 kHz audio (8 kHz bandwidth), so your voice will sound less bright than raw 48 kHz audio. The DSP chain improves level, clarity, and pause noise, but it cannot restore 8–24 kHz content.
- This is not biometric authentication; don't use it as a security control.
