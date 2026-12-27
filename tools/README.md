# OwnVoice P0 measurement tools

All tools use the existing `.venv` (`numpy`, `sounddevice`, `voxlock`) and write reports/captures under `test-output/` (gitignored).

## `check_mic.py`

Records a short sample after a warm-up discard and reports level, DC offset, low-frequency rumble, high-frequency/near-Nyquist energy, speech activity, and warnings with suggested fixes.

```powershell
python tools\check_mic.py
python tools\check_mic.py --seconds 5 --device "Microphone Array"
python tools\check_mic.py --sr 44100
```

## `record_test_set.py`

Guided recorder for the full raw test set. Prompts you through each condition, shows the passage to read, records 48 kHz mono WAVs, checks levels, and lets you keep/retake/skip each take.

```powershell
python tools\record_test_set.py --list
python tools\record_test_set.py --set baseline
python tools\record_test_set.py --set full
python tools\record_test_set.py --only raw_lone_near,raw_overlap_0db
```

See [`RECORDING_GUIDE.md`](../RECORDING_GUIDE.md) for the full recording protocol and the list of all optimal recordings.

## `record_raw.py`

Records a clean 48 kHz mono raw microphone WAV (no VoxLock/DSP/gain) plus a JSON sidecar with level and device metadata.

```powershell
python tools\record_raw.py --seconds 30 --out test-output\raw\raw.wav --note "lone target, near, quiet room"
```

See [`RECORDING_GUIDE.md`](../RECORDING_GUIDE.md) for the full recording protocol and recommended test set.

## `loopback_test.py`

Verifies the VB-CABLE route at 48 kHz: plays white noise into `CABLE Input`, records `CABLE Output`, and reports level, correlation, and loopback lag.

```powershell
.\.venv\Scripts\python.exe tools\loopback_test.py --seconds 2
```

## `loopback_capture.py`

Records the raw microphone and the virtual microphone (`CABLE Output`) simultaneously. With `--pipeline`, it launches `live.py` as a subprocess and waits for it to become ready. Optional `--play-wav` plays a test clip through the speakers during capture.

```powershell
# Pipeline already running elsewhere
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 10

# Launch live.py, then capture while speaking
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 10 --pipeline

# Launch live.py and play a test clip through the speakers
.\.venv\Scripts\python.exe tools\loopback_capture.py --seconds 8 --pipeline --play-wav voice.wav --play-gain-db 15 --play-seconds 6
```

## `bench_latency.py`

Measures VoxLock per-block processing time (p50/p95/p99/max), RTF, and missed deadlines against the block budget.

```powershell
# Quick check
.\.venv\Scripts\python.exe tools\bench_latency.py --seconds 30 --threads 3 --block-ms 40

# P0 acceptance run
.\.venv\Scripts\python.exe tools\bench_latency.py --minutes 30 --threads 3 --block-ms 40
```

## `soak_drift.py`

Measures input/output endpoint clock drift using WASAPI callbacks and projects unmanaged queue growth.

```powershell
# Quick check
.\.venv\Scripts\python.exe tools\soak_drift.py --seconds 60

# P0 acceptance run
.\.venv\Scripts\python.exe tools\soak_drift.py --minutes 60
```

## Notes

- Device resolution prefers WASAPI and matches MME's truncated names to their WASAPI equivalents.
- `soak_drift.py` uses callbacks because blocking `read()`/`write()` in Python lost ~2.8% of frames in testing.
- `loopback_capture.py` records the raw mic via WASAPI while `live.py` may use MME; both can open the mic in shared mode.
