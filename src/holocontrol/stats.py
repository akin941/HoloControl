"""Pure FPS/latency measurement helpers.

No camera, OpenCV, or MediaPipe imports here: these classes are unit-tested
with synthetic timestamps and are safe to reuse by later phases (gesture
engine, protocol layer, etc.).
"""

from __future__ import annotations

from collections import deque


class RateTracker:
    """FPS from a sliding window of recent frame timestamps.

    Uses a wall of timestamps rather than an EMA so a stall (e.g. camera
    freeze) is reflected within one window instead of decaying slowly.
    """

    def __init__(self, window_seconds: float = 1.0) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._window_seconds = window_seconds
        self._stamps: deque[float] = deque()

    def update(self, t: float) -> None:
        """Record a frame at monotonic timestamp `t` (seconds)."""
        self._stamps.append(t)
        cutoff = t - self._window_seconds
        while self._stamps and self._stamps[0] < cutoff:
            self._stamps.popleft()

    @property
    def fps(self) -> float:
        """Frames per second over the window; 0.0 with fewer than 2 samples."""
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        if span <= 0:
            return 0.0
        return (len(self._stamps) - 1) / span


class LatencyMeter:
    """Exponentially weighted average of per-frame processing durations."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self._alpha = alpha
        self._ema_ms: float | None = None

    def update(self, duration_ms: float) -> float:
        """Feed one measurement in milliseconds; returns the new average."""
        if duration_ms < 0:
            raise ValueError("duration_ms must be non-negative")
        if self._ema_ms is None:
            self._ema_ms = duration_ms
        else:
            self._ema_ms = self._alpha * duration_ms + (1.0 - self._alpha) * self._ema_ms
        return self._ema_ms

    @property
    def avg_ms(self) -> float:
        """Current smoothed latency; 0.0 before the first sample."""
        return self._ema_ms if self._ema_ms is not None else 0.0
