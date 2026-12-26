"""Ordered DSP chain with bypass support."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ownvoice.config import DspConfig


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
        return 0.0


def build_dsp_chain(config: DspConfig) -> DspChain:
    """Build the configured chain. P1a only supports the pass-through chain."""
    if not config.enabled or not config.stages:
        return DspChain([])
    raise NotImplementedError(
        "DSP stages are not implemented in P1a; leave [dsp] enabled=false or stages=[]."
    )
