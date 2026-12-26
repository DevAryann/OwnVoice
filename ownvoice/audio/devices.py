"""WASAPI device discovery and resolution."""

from __future__ import annotations

import sounddevice as sd

WASAPI = "Windows WASAPI"
CABLE_INPUT_NAME = "CABLE Input"
CABLE_OUTPUT_NAME = "CABLE Output"

HOSTAPI_PREFERENCE = {
    WASAPI: 0,
    "Windows DirectSound": 1,
    "MME": 2,
    "Windows WDM-KS": 3,
}


def hostapi_name(device_index: int) -> str:
    dev = sd.query_devices(device_index)
    return sd.query_hostapis(dev["hostapi"])["name"]


def describe_device(index: int) -> str:
    dev = sd.query_devices(index)
    return f"[{index}] {dev['name']} ({hostapi_name(index)})"


def list_devices() -> None:
    print("Input devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(
                f"  [{i:2d}] {dev['name']}  ({hostapi_name(i)}, "
                f"{dev['max_input_channels']} ch, {dev['default_samplerate']:.0f} Hz)"
            )
    print("Output devices:")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            print(
                f"  [{i:2d}] {dev['name']}  ({hostapi_name(i)}, "
                f"{dev['max_output_channels']} ch, {dev['default_samplerate']:.0f} Hz)"
            )


def _name_similar(a: str, b: str) -> bool:
    """Match device names across host APIs (MME truncates long names)."""
    a_norm = "".join(ch for ch in a.lower() if ch.isalnum())
    b_norm = "".join(ch for ch in b.lower() if ch.isalnum())
    if not a_norm or not b_norm:
        return False
    return a_norm.startswith(b_norm) or b_norm.startswith(a_norm)


def resolve_device(
    query: str | None,
    kind: str,
    prefer_hostapi: str | None = WASAPI,
) -> int:
    """Resolve an input/output device, preferring WASAPI when available."""
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    devices = sd.query_devices()

    if query is None or str(query).strip().lower() in {"", "default"}:
        default_index = sd.default.device[0 if kind == "input" else 1]
        if default_index is None or default_index < 0:
            raise RuntimeError(f"No default {kind} device. Run with --list to inspect devices.")
        default_index = int(default_index)
        default_name = devices[default_index]["name"]
        if prefer_hostapi:
            same_name = [
                (i, dev)
                for i, dev in enumerate(devices)
                if dev[channels_key] > 0
                and hostapi_name(i) == prefer_hostapi
                and _name_similar(dev["name"], default_name)
            ]
            if same_name:
                return same_name[0][0]
        return default_index

    query = str(query)
    if query.isdigit():
        index = int(query)
        if index < 0 or index >= len(devices) or devices[index][channels_key] < 1:
            raise RuntimeError(f"Device {index} is not an {kind} device.")
        return index

    q = query.lower()
    matches = [
        (i, dev)
        for i, dev in enumerate(devices)
        if dev[channels_key] > 0 and q in dev["name"].lower()
    ]
    if not matches:
        raise RuntimeError(f'No {kind} device name contains "{query}". Run with --list.')
    matches.sort(
        key=lambda item: (
            HOSTAPI_PREFERENCE.get(hostapi_name(item[0]), 9),
            item[0],
        )
    )
    if prefer_hostapi:
        preferred = [m for m in matches if hostapi_name(m[0]) == prefer_hostapi]
        if preferred:
            return preferred[0][0]
    return matches[0][0]


def find_cable_devices() -> dict[str, int]:
    """Return WASAPI CABLE Input (output) and CABLE Output (input) indices."""
    return {
        "cable_input": resolve_device(CABLE_INPUT_NAME, "output", prefer_hostapi=WASAPI),
        "cable_output": resolve_device(CABLE_OUTPUT_NAME, "input", prefer_hostapi=WASAPI),
    }
