"""Ordered DSP chain with bypass support."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ownvoice.config import DspConfig
from ownvoice.dsp.agc import MakeupGain, SpeechGatedAGC
from ownvoice.dsp.biquad import HighPassFilter, HighShelf, PeakingEQ
from ownvoice.dsp.expander import DownwardExpander
from ownvoice.dsp.limiter import LookaheadLimiter


class Processor(Protocol):
    def process(self, block: np.ndarray, sr: int) -> np.ndarray: ...
    def reset(self) -> None: ...


class DspChain:
    """Applies processors in order. An empty chain is a pass-through."""

    def __init__(self, processors: list[Processor] | None = None) -> None:
        self.processors: list[Processor] = list(processors or [])

    def process(self, block: np.ndarray, sr: int) -> np.ndarray:
        y = np.asarray(block, dtype=np.float32).reshape(-1)
        for processor in self.processors:
            y = np.asarray(processor.process(y, sr), dtype=np.float32).reshape(-1)
        return y

    def reset(self) -> None:
        for processor in self.processors:
            processor.reset()

    @property
    def gain_reduction_db(self) -> float:
        return float(sum(getattr(p, "gain_reduction_db", 0.0) for p in self.processors))

    def stage_gain_reduction_db(self) -> dict[str, float]:
        return {
            type(p).__name__: float(getattr(p, "gain_reduction_db", 0.0))
            for p in self.processors
        }


def build_dsp_chain(config: DspConfig, sr: int = 48000) -> DspChain:
    """Build the configured DSP chain in stage order."""
    if not config.enabled:
        return DspChain([])
    processors: list[Processor] = []
    for stage in config.stages:
        if stage == "hpf":
            if config.hpf.enabled:
                processors.append(HighPassFilter(sr, config.hpf.cutoff_hz, config.hpf.q))
        elif stage == "eq":
            if config.eq.enabled:
                if config.eq.low_mid_gain_db != 0.0:
                    processors.append(
                        PeakingEQ(
                            sr,
                            config.eq.low_mid_hz,
                            config.eq.low_mid_gain_db,
                            config.eq.low_mid_q,
                        )
                    )
                if config.eq.presence_gain_db != 0.0:
                    processors.append(
                        PeakingEQ(
                            sr,
                            config.eq.presence_hz,
                            config.eq.presence_gain_db,
                            config.eq.presence_q,
                        )
                    )
                if config.eq.high_shelf_gain_db != 0.0:
                    processors.append(
                        HighShelf(
                            sr,
                            config.eq.high_shelf_hz,
                            config.eq.high_shelf_gain_db,
                            config.eq.high_shelf_slope,
                        )
                    )
        elif stage == "makeup":
            if config.makeup.enabled:
                processors.append(MakeupGain(sr, config.makeup))
        elif stage == "agc":
            if config.agc.enabled:
                processors.append(SpeechGatedAGC(sr, config.agc))
        elif stage == "expander":
            if config.expander.enabled:
                processors.append(DownwardExpander(sr, config.expander))
        elif stage == "limiter":
            if config.limiter.enabled:
                processors.append(LookaheadLimiter(sr, config.limiter))
        else:
            raise ValueError(f"Unknown DSP stage: {stage}")
    return DspChain(processors)
