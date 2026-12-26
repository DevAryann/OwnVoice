# OwnVoice recording guide

There are two different recordings, and they serve different purposes:

1. **Enrollment clip** (`voice.wav`) — the 16 kHz sample VoxLock uses to recognize your voice.
2. **Raw test recording** (`raw.wav`) — a clean 48 kHz microphone capture used to evaluate the pipeline offline.

Keep them separate. Do not overwrite `voice.wav` with raw test audio.

## 1. Enrollment clip (`voice.wav`)

Use the existing recorder:

```powershell
python enroll.py
```

- **Length:** 8–12 seconds (VoxLock uses the loudest 3 seconds in the first 30 seconds).
- **Content:** normal conversational speech; read a paragraph. Do not whisper, shout, or move around.
- **Mic/room/position:** record with the same microphone, room, and distance you will use for live calls.
- **Environment:** quiet; no other voices, TV, music, or fan noise.
- **Level:** normal speaking level; avoid clipping. `enroll.py` warns if it is too quiet or clipped.
- **Re-enroll** if you change microphone, room, headset position, or after a cold.

## 2. Raw test recording (`raw.wav`)

Use the new recorder:

```powershell
python tools/record_raw.py --seconds 30 --out test-output\raw\raw.wav --note "lone target, near, quiet room"
```

### Format and signal chain

- **48 kHz, mono, 16-bit PCM WAV** (the tool writes this).
- **Raw microphone only:** no VoxLock, no DSP, no gain, no noise suppression, no AGC, no echo cancellation.
- Disable Windows/app audio enhancements or noise suppression on the microphone if possible.
- Use the **same microphone, room, and position** as live use.
- Keep the mic gain fixed between recordings so conditions are comparable.

### What to say

- **Start with ~2 seconds of silence** (room tone) and **end with ~2 seconds of silence**.
- Read a **fixed passage** so different recordings are comparable. A paragraph of normal prose is ideal.
- Speak normally with natural pauses; do not whisper or shout.
- Include some pauses between sentences so the expander/AGC and noise-floor metrics have material to work with.

### Levels

- **Peak:** about **−6 to −3 dBFS** (never clip; keep below −1 dBFS).
- **RMS:** about **−25 to −18 dBFS** for normal speech.
- The recorder prints live RMS/peak and warns if the take is too hot or too quiet.

### Length

- **Single baseline file:** 30–60 seconds.
- **Long turn-taking test:** 60–120 seconds with pauses and natural turn-taking.

## Recommended test set (for P1c)

A single `raw.wav` is enough to start, but a small set gives much better answers:

| File | Condition | Purpose |
|---|---|---|
| `raw_lone_near.wav` | You only, ~0.5 m from mic, quiet room | Baseline target preservation and level |
| `raw_lone_far.wav` | You only, ~1.5–2 m from mic, same room | Level stability / AGC near-far |
| `raw_overlap_0db.wav` | You + another speaker/TV at similar level | Leakage and target preservation |
| `raw_overlap_plus6.wav` | Interferer ~6 dB louder than you | Hard overlap / leakage |
| `raw_overlap_minus6.wav` | Interferer ~6 dB quieter than you | Easy overlap |
| `raw_turn_taking.wav` | 60–120 s with pauses and back-and-forth | Long-call behavior, AGC/expander |
| `raw_noise.wav` | Fan/keyboard/street noise, you speaking | Robustness |
| `raw_other_day.wav` | Same setup on another day | Enrollment drift check |

For overlap recordings, include **target-silent regions where only the interferer speaks**. Those regions are what let the harness measure leakage. You can either:

- record a live mixture with both voices (include sections where only the other voice speaks), or
- record separate target and interferer tracks and mix them offline at known levels.

## Evaluate a raw recording

```powershell
python -m ownvoice.eval.harness --input test-output\raw\raw.wav --sample voice.wav --out-dir test-output\eval_raw
```

This writes `raw.wav`, `voxlock_only.wav`, and `voxlock_dsp.wav` plus `report.json` for A/B listening and metrics.

To compare the live pipeline against the raw mic while you speak:

```powershell
python tools\loopback_capture.py --seconds 10 --pipeline
```

## Privacy

- `voice.wav`, `raw*.wav`, and `test-output/` are gitignored. Keep personal recordings local and out of git.
- Enrollment clips are sensitive; do not share them.
