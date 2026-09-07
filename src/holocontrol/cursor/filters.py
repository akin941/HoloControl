"""Motion filters for the virtual cursor pipeline.

Implements an independent One Euro Filter (Casiez et al., 2010) low-pass
with velocity-adaptive cutoff, plus an optional dead zone.

One Euro Filter: a fixed low-pass on the value plus a low-passed derivative;
the value cutoff increases with |derivative|, so a still hand is heavily
smoothed (no tremor) while a fast hand gets a wider pass-band (low lag).
This is a from-scratch implementation, not a copy of any existing library.

An X and a Y filter instance are kept separately by the controller.
"""

from __future__ import annotations

import math

from holocontrol import config
from holocontrol.cursor.types import VirtualScreenPoint

# dt below this is treated as a duplicate/stale frame: state is held, and
# the current filtered value (or the input itself before initialization) is
# returned so a pipeline cannot divide by zero or emit NaN.
_MIN_DT = 1e-6


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-9))
    return dt / (dt + tau)


class OneEuroFilter:
    """Adaptive low-pass filter; one instance per coordinate axis.

    Callers reset() on hand loss, hand switch, or large discontinuities.
    """

    def __init__(
        self,
        min_cutoff: float = config.CURSOR_MIN_CUTOFF,
        beta: float = config.CURSOR_BETA,
        d_cutoff: float = config.CURSOR_D_CUTOFF,
    ) -> None:
        if min_cutoff <= 0 or beta < 0 or d_cutoff <= 0:
            raise ValueError("One Euro requires min_cutoff>0, beta>=0, d_cutoff>0")
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._filtered: float | None = None
        self._prev_x: float | None = None
        self._prev_dx: float | None = None

    @property
    def initialized(self) -> bool:
        return self._filtered is not None

    def update(self, x: float, dt: float) -> float:
        """Feed one raw sample; returns the filtered value."""
        if not math.isfinite(x):
            return self._filtered if self._filtered is not None else 0.0
        if not (dt is not None and dt > _MIN_DT):
            # Duplicate/stale frame: no new information, hold state.
            if self._filtered is None:
                self._filtered = x
                self._prev_x = x
                self._prev_dx = 0.0
            return self._filtered
        if self._filtered is None:
            self._filtered = x
            self._prev_x = x
            self._prev_dx = 0.0
            return self._filtered

        alpha_d = _alpha(self._d_cutoff, dt)
        dx = (x - (self._prev_x or 0.0)) / dt  # first sample has no previous
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * (self._prev_dx or 0.0)

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        alpha = _alpha(cutoff, dt)

        out = alpha * x + (1.0 - alpha) * self._filtered
        self._filtered = out
        self._prev_x = x
        self._prev_dx = dx_hat
        return out


class DeadZone:
    """Suppress sub-threshold cursor steps (normalized virtual-screen units).

    The first sample always passes through (anchors the cursor); afterwards
    a step whose magnitude is below the threshold is ignored (returns None),
    so a trembling hand does not nudge the cursor while real motion still
    passes unchanged for meaningful movement.
    """

    def __init__(self, threshold: float = config.CURSOR_DEAD_ZONE) -> None:
        if threshold < 0:
            raise ValueError("dead zone threshold must be >= 0")
        self._threshold = threshold
        self.reset()

    def reset(self) -> None:
        self._last: VirtualScreenPoint | None = None

    def update(self, pos: VirtualScreenPoint) -> VirtualScreenPoint | None:
        if self._last is None:
            self._last = pos
            return pos
        if pos.dist(self._last) < self._threshold:
            return None
        self._last = pos
        return pos
