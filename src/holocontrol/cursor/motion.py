"""Motion shaping: velocity-adaptive gain / acceleration.

Two concepts:

* TrackingMode ABSOLUTE (Phase 3) -- cursor follows filtered target 1:1
  or with catch-up gain (LINEAR vs ACCELERATED). Kept for debug/comparison.

* TrackingMode RELATIVE (Phase 3.1, default) -- hand delta * gain,
  accumulated. Gain uses a configurable 3-region power curve over hand
  speed:

      speed < ACCEL_START:
          PRECISION region: MIN_GAIN -> BASE_GAIN
      ACCEL_START <= speed < ACCEL_FULL:
          FAST region: BASE_GAIN -> MAX_GAIN
      speed >= ACCEL_FULL: MAX_GAIN

  Both segments use t**EXPONENT so the curve is smooth and monotonic.
  Slow hand -> low gain (precision), fast flick -> significantly higher
  gain, enabling a 5-10 cm hand sweep to traverse the full virtual screen
  while preserving subpixel precision for small targets.
"""

from __future__ import annotations

import math

from holocontrol import config
from holocontrol.cursor.types import (
    CursorMode,
    VirtualScreenPoint,
    clamp01,
)


def _smoothstep(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


class MotionShaper:
    """Velocity-adaptive gain curve applied to cursor motion."""

    def __init__(
        self,
        mode: str | CursorMode = config.CURSOR_MOTION_MODE,
        min_gain: float = config.CURSOR_MIN_GAIN,
        max_gain: float = config.CURSOR_MAX_GAIN,
        vel_lo: float = config.CURSOR_VELOCITY_LO,
        vel_hi: float = config.CURSOR_VELOCITY_HI,
        # Phase 3.1 relative params (used when tracking_mode == RELATIVE)
        base_gain: float = config.CURSOR_BASE_GAIN,
        accel_start: float = config.CURSOR_ACCEL_START_SPEED,
        accel_full: float = config.CURSOR_ACCEL_FULL_SPEED,
        accel_exponent: float = config.CURSOR_ACCEL_EXPONENT,
        # Phase 3.2: flat base sensitivity, independent of the acceleration
        # curve (cursor_delta = hand_delta * scale * relative_gain(speed)).
        relative_scale: float = config.CURSOR_RELATIVE_SCALE,
    ) -> None:
        self.mode = CursorMode(mode)
        values = dict(
            min_gain=min_gain,
            max_gain=max_gain,
            vel_lo=vel_lo,
            vel_hi=vel_hi,
            base_gain=base_gain,
            accel_start=accel_start,
            accel_full=accel_full,
            accel_exponent=accel_exponent,
            relative_scale=relative_scale,
        )
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("gain/velocity bounds must be finite")
        if not (0.0 < min_gain <= max_gain):
            raise ValueError("require 0 < min_gain <= max_gain")
        if not (0.0 < vel_lo < vel_hi):
            raise ValueError("require 0 < vel_lo < vel_hi")
        if not (0.0 < accel_start < accel_full):
            raise ValueError("require 0 < accel_start < accel_full")
        if not (accel_exponent > 0 and math.isfinite(accel_exponent)):
            raise ValueError("accel_exponent must be >0 and finite")
        if not (min_gain <= base_gain <= max_gain):
            # Base should lie between min and max for monotonic curve.
            raise ValueError("require min_gain <= base_gain <= max_gain")
        if relative_scale <= 0 or not math.isfinite(relative_scale):
            raise ValueError("relative_scale must be > 0 and finite")
        self._min_gain = min_gain
        self._max_gain = max_gain
        self._vel_lo = vel_lo
        self._vel_hi = vel_hi
        self._base_gain = base_gain
        self._accel_start = accel_start
        self._accel_full = accel_full
        self._accel_exponent = accel_exponent
        self._relative_scale = relative_scale

    @property
    def min_gain(self) -> float:
        return self._min_gain

    @property
    def max_gain(self) -> float:
        return self._max_gain

    @property
    def base_gain(self) -> float:
        return self._base_gain

    @property
    def relative_scale(self) -> float:
        return self._relative_scale

    # -- ABSOLUTE catch-up gain (Phase 3) ---------------------------------

    def gain(self, velocity: float) -> float:
        """Catch-up gain for ABSOLUTE mode (smoothstep between lo/hi)."""
        if self.mode is CursorMode.LINEAR:
            return 1.0
        if not math.isfinite(velocity):
            velocity = self._vel_lo
        clamped = min(max(velocity, self._vel_lo), self._vel_hi)
        t = (clamped - self._vel_lo) / (self._vel_hi - self._vel_lo) if self._vel_hi > self._vel_lo else 0.0
        return self._min_gain + (self._max_gain - self._min_gain) * _smoothstep(t)

    def apply(
        self,
        prev: VirtualScreenPoint | None,
        target: VirtualScreenPoint,
        dt: float,
        velocity: float,
    ) -> VirtualScreenPoint:
        """ABSOLUTE catch-up: prev + (target-prev)*gain."""
        if not math.isfinite(target.x) or not math.isfinite(target.y):
            return prev if prev is not None else VirtualScreenPoint(0.0, 0.0)
        if prev is None:
            return target
        g = self.gain(velocity)
        return VirtualScreenPoint(
            clamp01(prev.x + (target.x - prev.x) * g),
            clamp01(prev.y + (target.y - prev.y) * g),
        )

    # -- RELATIVE pointer acceleration (Phase 3.1) -------------------------

    def relative_gain(self, speed: float) -> float:
        """Gain for RELATIVE trackpad mode (3-region power curve)."""
        if not math.isfinite(speed) or speed < 0:
            speed = 0.0
        if speed < self._accel_start:
            # PRECISION: MIN -> BASE
            t = speed / self._accel_start if self._accel_start > 0 else 0.0
            t = clamp01(t) ** self._accel_exponent
            return self._min_gain + (self._base_gain - self._min_gain) * t
        if speed >= self._accel_full:
            return self._max_gain
        # FAST: BASE -> MAX
        t = (speed - self._accel_start) / (self._accel_full - self._accel_start)
        t = clamp01(t) ** self._accel_exponent
        return self._base_gain + (self._max_gain - self._base_gain) * t

    def relative_delta(
        self,
        dx_hand: float,
        dy_hand: float,
        speed: float,
    ) -> tuple[float, float]:
        """Scale a filtered hand delta by `relative_scale * relative_gain(speed)`

        The flat base scale (total travel) and the velocity-dependent gain
        (acceleration) are independent Phase 3.2 knobs.
        """
        if not all(math.isfinite(v) for v in (dx_hand, dy_hand, speed)):
            return (0.0, 0.0)
        g = self.relative_gain(speed) * self._relative_scale
        return (dx_hand * g, dy_hand * g)
