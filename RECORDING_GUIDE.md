# OwnVoice recording guide

There are two different recordings, and they serve different purposes:

1. **Enrollment clip** (`voice.wav`) - the 16 kHz sample VoxLock uses to recognize your voice.
2. **Raw test recordings** (`raw_*.wav`) - clean 48 kHz microphone captures used to evaluate and improve the pipeline offline.

Keep them separate. Do not overwrite `voice.wav` with raw test audio.

## Quick start

Record the guided baseline set (about 75 seconds of speech):

```powershell
python tools\record_test_set.py --set baseline
```

Record the full recommended set (about 5-6 minutes plus setup/retakes):

```powershell
python tools\record_test_set.py --set full
```

Record a single condition:

```powershell
python tools\record_test_set.py --only raw_lone_near
```

List all recordings and sets:

```powershell
python tools\record_test_set.py --list
```

The guided recorder prompts you through each condition, shows the passage to read, records 48 kHz mono raw WAVs, checks levels, and lets you keep/retake/skip each take. Files are saved under `test-output/recordings/` with a JSON sidecar and a `manifest.json`.

For a single unguided raw recording:

```powershell
python tools\record_raw.py --seconds 30 --out test-output\raw\raw.wav --note "lone target, near, quiet room"
```

## 0. Check your microphone first

Before recording the full set, run the microphone check:

```powershell
python tools\check_mic.py
```

It records a short sample after a 0.5 s warm-up discard and reports:

- RMS, peak, true peak, clipping
- DC offset and near-Nyquist (22-24 kHz) energy
- low-frequency rumble (0-80 Hz), speech band (300-8000 Hz), high-band (>=8 kHz)
- speech-active RMS, noise floor, digital-silence fraction
- warnings with suggested fixes

A clean microphone should show **no DC-offset warning**, **no near-Nyquist warning**, **high-band ratio well below -10 dB**, and **low-frequency rumble below -10 dB**. If you see warnings, fix the mic settings before recording the test set.

The recorders now discard the first **0.5 s** after opening the microphone (`--warmup 0.5`) to skip startup transients.

## 1. Enrollment clip (`voice.wav`)

Use the existing recorder:

```powershell
python enroll.py
```

- **Length:** 8-12 seconds (VoxLock uses the loudest 3 seconds in the first 30 seconds).
- **Content:** normal conversational speech; read a paragraph. Do not whisper, shout, or move around.
- **Mic/room/position:** record with the same microphone, room, and distance you will use for live calls.
- **Environment:** quiet; no other voices, TV, music, or fan noise.
- **Level:** normal speaking level; avoid clipping. `enroll.py` warns if it is too quiet or clipped.
- **Re-enroll** if you change microphone, room, headset position, or after a cold.

## 2. Raw test recording rules

- **Format:** 48 kHz, mono, 16-bit PCM WAV (the tools write this).
- **Raw microphone only:** no VoxLock, no DSP, no gain, no noise suppression, no AGC, no echo cancellation.
- Disable Windows/app audio enhancements or noise suppression on the microphone if possible.
- Use the **same microphone, room, and position** as live use.
- Keep the mic gain fixed between recordings so conditions are comparable.
- **Start with ~2 seconds of silence** (room tone) and **end with ~2 seconds of silence**.
- Read the fixed passage shown by the recorder so recordings are comparable.
- Speak normally with natural pauses; do not whisper or shout unless the condition says so.
- **Levels:** peak about **-6 to -3 dBFS**, RMS about **-25 to -18 dBFS**, never clip.
- The recorder prints live RMS/peak and warns if a take is too hot or too quiet.

## 2.1 Using a phone as a microphone

If the laptop mic has static/noise, a phone mic can work well. **Prefer USB over Wi-Fi/Bluetooth** for quality and stability.

### Software options

| Option | Platform | How it works | Notes |
|---|---|---|---|
| **WO Mic** | Android/iOS + Windows | Phone app + Windows client; creates a virtual microphone | Most common. Use **USB mode**; supports Wi-Fi/Bluetooth too. Set 48 kHz if available. Check current free-version limits. |
| **AudioRelay** | Android + Windows | Streams phone mic to PC as a virtual microphone | Use USB tethering or Wi-Fi; freemium. Check iOS availability. |
| **scrcpy** | Android + Windows | `scrcpy --audio-source=mic` captures phone mic to PC audio | Free/open-source, more technical; route to VB-CABLE if you need a virtual mic. |
| **Camo Studio / iVCam / DroidCam** | iOS/Android + Windows | Primarily phone-as-webcam apps | Some expose audio/microphone devices; verify before relying on them. |
| **Wired headset / USB mic** | Windows | Native USB/3.5 mm microphone | Most reliable if you have one; no phone app or network involved. |

### Steps

1. Install the app on the phone and the Windows client on the laptop.
2. Connect the phone via **USB** (preferred) or USB tethering/Wi-Fi. Avoid Bluetooth for test recordings.
3. In the app, set **48 kHz mono** if available. Disable phone noise suppression/AGC if the app offers a raw/unprocessed option.
4. Find the virtual microphone name:
   ```powershell
   python tools\check_mic.py --list
   ```
5. Check the phone mic quality:
   ```powershell
   python tools\check_mic.py --device "WO Mic Device"
   ```
   Use the actual device name from `--list`. A clean mic should show no DC-offset, near-Nyquist, or high-band warnings.
6. Record the test set with that device:
   ```powershell
   python tools\record_test_set.py --set full --device "WO Mic Device"
   ```
7. If the app only supports 44.1 kHz, check with `--sr 44100`; the offline harness resamples to 48 kHz automatically.

### Phone placement

- Use the phone's main microphone (usually at the bottom edge); do not cover it with your hand or a case.
- Prop the phone on a stand at the same distance you will use for live calls (~0.5 m for near, ~1.5-2 m for far).
- Keep the phone still; avoid touching it during the take.
- For overlap recordings, start the other voice/TV before pressing Enter as usual.

## 3. Full optimal recording list

| File | Condition | Duration | Purpose / what it tests |
|---|---|---:|---|
| `raw_lone_near.wav` | You only, ~0.5 m, quiet room | 24 s | Baseline target preservation, level, noise floor, A/B listening |
| `raw_lone_far.wav` | You only, ~1.5-2 m, same room | 24 s | Near/far level stability and AGC behavior |
| `raw_overlap_0db.wav` | You + another speaker/TV at similar level | 25 s | Leakage and target preservation at 0 dB |
| `raw_overlap_plus6.wav` | Interferer ~6 dB louder than you | 25 s | Hard overlap / leakage |
| `raw_overlap_minus6.wav` | Interferer ~6 dB quieter than you | 25 s | Easy overlap / target preservation |
| `raw_tv_overlap.wav` | TV/podcast playing in the room | 25 s | Realistic media interference |
| `raw_turn_taking.wav` | You and another voice alternate | 59 s | Long-call behavior, AGC/expander, pauses, turn-taking |
| `raw_noise.wav` | Fan/keyboard/street noise while you speak | 24 s | Robustness to background noise |
| `raw_quiet.wav` | Soft speech, not whispering | 19 s | AGC/level stability for quiet speech |
| `raw_loud.wav` | Louder speech, not shouting | 19 s | AGC/limiter behavior for loud speech |
| `raw_sibilance.wav` | Sibilance sentences | 19 s | Presence EQ and future high-band/BWE experiments |
| `raw_other_day.wav` | Same setup on another day | 24 s | Enrollment drift across days |
| `raw_other_mic.wav` | Different microphone (headset/laptop) | 24 s | Robustness across microphones; re-enroll if used live |

### Sets

| Set | Recordings | Approx. time |
|---|---|---:|
| `quick` | `raw_lone_near`, `raw_overlap_0db` | ~50 s |
| `baseline` | `raw_lone_near`, `raw_lone_far`, `raw_overlap_0db` | ~75 s |
| `full` | All 13 recordings | ~5-6 min |
| `overlap` | `raw_overlap_0db`, `raw_overlap_plus6`, `raw_overlap_minus6`, `raw_tv_overlap`, `raw_turn_taking` | ~2.5 min |
| `noise` | `raw_noise` | ~25 s |
| `levels` | `raw_lone_near`, `raw_lone_far`, `raw_quiet`, `raw_loud` | ~1.5 min |
| `sibilance` | `raw_sibilance` | ~20 s |
| `drift` | `raw_other_day`, `raw_other_mic` | ~50 s |

## 4. How to record each condition

### Lone target near (`raw_lone_near`)

- Sit at your usual close distance (~0.5 m / arm's length) from the mic.
- Quiet room; no other voices, TV, or music.
- Phases: 2 s silence (room tone) -> 20 s normal speech -> 2 s silence.

### Lone target far (`raw_lone_far`)

- Move to ~1.5-2 m from the mic in the same room.
- Keep speaking at a normal level.
- Same phases as near.

### Overlap 0 dB / +6 dB / -6 dB (`raw_overlap_*`)

- Start another speaker or TV/podcast before pressing Enter.
- Set the other voice so it is:
  - about as loud as your voice at the mic for `0db`,
  - clearly louder (~+6 dB) for `plus6`,
  - quieter (~-6 dB) for `minus6`.
- Keep the other voice playing through the target-silent phase.
- Phases: 2 s silence -> 8 s you speak over it -> 5 s **you stay silent, other voice alone** (leakage test) -> 8 s you speak over it -> 2 s silence.

### TV/podcast overlap (`raw_tv_overlap`)

- Play a TV show, podcast, or video in the room at a normal listening level.
- Include a section where only the TV speaks (the target-silent phase).
- Same phases as the other overlap recordings.

### Long turn-taking (`raw_turn_taking`)

- Have another speaker or TV/podcast alternate with you.
- Phases: 2 s silence -> 15 s you speak -> 5 s other voice alone -> 15 s you speak -> 5 s other voice alone -> 15 s you speak -> 2 s silence.

### Noise (`raw_noise`)

- Turn on a fan, type on the keyboard, or play street noise at a realistic level.
- Speak normally over it.
- Phases: 2 s noise floor -> 20 s speech over noise -> 2 s noise floor.

### Quiet / loud speech (`raw_quiet`, `raw_loud`)

- Same close distance as baseline.
- `raw_quiet`: speak more softly than normal, but do not whisper.
- `raw_loud`: speak louder than normal, but do not shout or clip.
- Phases: 2 s silence -> 15 s speech -> 2 s silence.

### Sibilance (`raw_sibilance`)

- Same close distance, quiet room.
- Read the sibilance sentences shown by the recorder.
- Phases: 2 s silence -> 15 s speech -> 2 s silence.

### Enrollment drift (`raw_other_day`, `raw_other_mic`)

- `raw_other_day`: record on another day with the same mic/room/position as baseline.
- `raw_other_mic`: use a different microphone (headset or laptop mic) at its normal distance.
- Same phases as lone near.

## 5. Evaluate and improve

Evaluate any raw recording:

```powershell
python -m ownvoice.eval.harness --input test-output\recordings\raw_lone_near.wav --sample voice.wav --out-dir test-output\eval_lone_near
```

This writes `raw.wav`, `voxlock_only.wav`, `voxlock_dsp.wav`, and `report.json` for A/B listening and metrics.

### Improvement loop

1. Record the baseline set (`--set baseline`).
2. Run the harness on each file and save the reports.
3. Change one thing at a time (DSP parameter, model, high-band option).
4. Re-run the same harness commands and compare:
   - speech-active RMS near -20 dBFS,
   - noise floor in pauses,
   - true peak <= -1 dBTP,
   - target preservation / leakage,
   - gain reduction and limiter activity,
   - blind listening A/B.
5. Keep the change only if it improves the target metrics without increasing leakage or background words.

### Which recording to use for which improvement

| Improvement area | Use these recordings | Watch |
|---|---|---|
| Makeup gain / AGC / near-far level | `raw_lone_near`, `raw_lone_far`, `raw_quiet`, `raw_loud` | Speech-active RMS stability, AGC gain range, pumping |
| Expander / pause noise | `raw_lone_near`, `raw_noise`, `raw_turn_taking` | Noise floor in pauses, no hard-zero, word tails preserved |
| Limiter / clipping | `raw_loud`, `raw_overlap_plus6` | True peak <= -1 dBTP, limiter gain reduction not constant |
| Leakage / target preservation | `raw_overlap_0db`, `raw_overlap_plus6`, `raw_overlap_minus6`, `raw_tv_overlap` | Target-silent output level, target speech level, leaked words |
| Long-call behavior | `raw_turn_taking` | AGC/expander stability, no pumping, no drift |
| Presence EQ / clarity | `raw_lone_near`, `raw_sibilance` | Spectral balance, harshness, sibilance |
| High-band / BWE experiments | `raw_sibilance`, `raw_lone_near` | Natural sibilance, no artifacts, no leakage |
| Enrollment drift | `raw_other_day`, `raw_other_mic` | Target preservation drop; re-enroll if needed |

## 6. Troubleshooting audio device errors

If you see `AUDCLNT_E_DEVICE_INVALIDATED` or another `PortAudioError`:

- The microphone endpoint was invalidated mid-recording. Common causes: the mic was disconnected/re-enumerated, another app took it, or the Windows audio service restarted.
- Check the mic is still connected and enabled in Windows Sound settings.
- Close apps that may hold the microphone (Teams, Discord, Zoom, OBS, browser tabs, Voice Recorder).
- Disable exclusive mode: **Sound Control Panel -> Recording -> Microphone -> Properties -> Advanced** -> uncheck **Allow applications to take exclusive control of this device**.
- Check **Settings -> Privacy & security -> Microphone** and allow desktop apps.
- Restart the audio service from an admin PowerShell: `Restart-Service Audiosrv` (or reboot).
- Run `python tools\record_test_set.py --list` to see the current device index, then pass `--device "Microphone Array"` (or the index) if needed.
- The guided recorder now catches this error, lets you retry/skip/quit, and re-resolves the microphone by name on retry. If the device index changed (for example 21 -> 26), just retry after checking the mic.

### Bad audio quality (DC offset, rumble, high-frequency noise)

If `check_mic.py` reports DC offset, strong low-frequency rumble, or strong near-Nyquist/high-band energy:

- Disable Windows audio enhancements: **Sound Control Panel -> Recording -> Microphone -> Properties -> Advanced/Enhancements**; disable AGC, noise suppression, echo cancellation, and audio enhancements.
- Check **Realtek Audio Console**, **FxSound**, **Nahimic**, or other audio software for microphone effects; disable them for the mic.
- Try a different microphone or USB port (headset/USB mic) and run `check_mic.py --device "<name>"`.
- Try another sample rate to diagnose a driver resampling artifact: `python tools\check_mic.py --sr 44100` or `--sr 16000`.
- Try the MME/DirectSound version of the mic from `--list` to see if the issue is WASAPI-specific.
- Move away from chargers, fans, monitors, or other high-frequency noise sources.
- The Python recorder does not add processing; it captures what the WASAPI endpoint delivers. The check tool helps separate a mic/driver/environment problem from the recorder.

## 7. Privacy

- `voice.wav`, `raw*.wav`, `test-output/`, and recordings are gitignored. Keep personal recordings local and out of git.
- Enrollment clips are sensitive; do not share them.
