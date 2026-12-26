"""Shared pipeline data types."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AudioBlock:
    samples: np.ndarray
    sample_rate: int
    seq: int
    timestamp_ns: int
    processing_time_s: float | None = None
