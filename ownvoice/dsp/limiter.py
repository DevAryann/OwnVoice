"""Look-ahead peak limiter with release smoothing and safety clip."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ownvoice.config import LimiterConfig


class LookaheadLimiter:
    """Delay-line limiter: sliding-minimum gain over the lookahead window."""

    def __init__(self, sr: int, config: LimiterConfig) -> None:
        self.sr = int(sr)
        self.config = config
        self.ceiling = 10.0 ** (config.ceiling_dbtp / 20.0)
        self.lookahead = max(0, int(round(config.lookahead_ms * sr / 1000.0)))
        if config.lookahead_ms > 0:
            attack_tau = max(1e-4, (config.lookahead_ms / 1000.0) / 6.0)
        else:
            attack_tau = 1e-4
        self._attack_coeff = math.exp(-1.0 / (attack_tau * sr))
        release_tau = max(1e-4, config.release_ms / 1000.0)
        self._release_coeff = math.exp(-1.0 / (release_tau * sr))
        self.reset()

    def reset(self) -> None:
        self._delay: deque[float] = deque()
        self._minq: deque[tuple[int, float]] = deque()
        self._index = 0
        self._gain = 1.0

    def process(self, block: np.ndarray, sr: int | None = None) -> np.ndarray:
        x = np.asarray(block, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        y = np.empty_like(x)
        ceiling = self.ceiling
        lookahead = self.lookahead
        delay = self._delay
        minq = self._minq
        gain = self._gain
        attack_coeff = self._attack_coeff
        release_coeff = self._release_coeff
        index = self._index
        for i in range(x.size):
            xi = float(x[i])
            if lookahead > 0:
                if len(delay) == lookahead:
                    delayed = delay.popleft()
                else:
                    delayed = 0.0
                delay.append(xi)
            else:
                delayed = xi
            peak = abs(xi)
            g_req = 1.0 if peak <= ceiling else ceiling / peak
            while minq and minq[-1][1] >= g_req:
                minq.pop()
            minq.append((index, g_req))
            while minq and minq[0][0] < index - lookahead:
                minq.popleft()
            g_min = minq[0][1]
            if g_min < gain:
                gain = attack_coeff * gain + (1.0 - attack_coeff) * g_min
            else:
                gain = release_coeff * gain + (1.0 - release_coeff) * g_min
            out = delayed * gain
            if out > ceiling:
                out = ceiling
            elif out < -ceiling:
                out = -ceiling
            y[i] = out
            index += 1
        self._gain = gain
        self._index = index
        return y

    @property
    def gain_reduction_db(self) -> float:
        return -20.0 * math.log10(max(self._gain, 1e-12))
