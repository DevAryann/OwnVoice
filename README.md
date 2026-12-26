# OwnVoice — Windows prototype

A tiny Windows virtual microphone that keeps your enrolled voice and suppresses other voices, using the open-source [VoxLock](https://github.com/arbazsiddiqui/voxlock) target-speaker extraction model.

This is a prototype, not a security product.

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
- `live.py` reads your default mic and writes processed audio to **CABLE Input**.
- In Discord/Zoom/Teams/OBS/browser, select **CABLE Output (VB-Audio Virtual Cable)** as the microphone.
- Leave your speakers/headphones as your normal output device, not CABLE Input.
- Turn off the app's own noise suppression if it lets you; don't stack noise processors.
- Ctrl+C stops the filter.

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
```

## If audio is choppy or laggy

- The default is 3 CPU threads for the 40 ms blocks. In P0 testing on this PC, 2 threads missed ~1.5% of 40 ms deadlines while 3 threads had zero misses; try `--threads 2` only if your CPU is fast enough, or `--threads 4` if needed.
- Close CPU-heavy apps.
- Use a USB/headset mic rather than Bluetooth if possible.
- Expect roughly 100–180 ms extra delay in this Python prototype (block buffering + 24 ms model delay + audio stack). That is usually fine for calls but noticeable when monitoring yourself.

## Limits

- Enroll again if you change microphones, rooms, or headset positions.
- Very similar voices, loud overlapping speech, or being far from the mic can still leak.
- The model outputs 16 kHz audio (8 kHz bandwidth), so your voice will sound less bright than raw 48 kHz audio. It is designed for speech intelligibility.
- This is not biometric authentication; don't use it as a security control.
