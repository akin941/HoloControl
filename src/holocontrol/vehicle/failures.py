"""Where a vehicle was refused again and again: dear for a while, so that it thinks of
another way. Never closed, as whatever was in the way may have gone.

Pure, and only for those who choose the way. The governor decides anew every time.
"""

from __future__ import annotations

import math

from holocontrol.vehicle.commands import Odometry, VehicleProfile

_TIMES = 3
_SECONDS = 90.0
_MOST = 50


class Failures:
    def __init__(self, profile: VehicleProfile) -> None:
        self._half = profile.footprint.length / 2.0
        self.reach = profile.footprint.width + profile.margin
        """Metres around such a place that count as it: a gap that was too tight is filled."""
        self._seen: list[tuple[float, float, float]] = []
        """x, y and time of each."""

    def add(self, now: Odometry, gear: int, t: float) -> None:
        """It was not allowed to go on from here, forwards (1), backwards (-1) or round."""
        ahead = gear * (self._half + self.reach / 2.0)
        place = now.x + ahead * math.cos(now.yaw), now.y + ahead * math.sin(now.yaw)
        self._seen = [*self._recent(t), (*place, t)][-_MOST:]

    def places(self, t: float) -> list[tuple[float, float]]:
        """Where it was refused often enough lately."""
        recent = self._recent(t)
        near = self.reach
        return [
            (x, y) for x, y, _ in recent
            if sum(math.hypot(x - a, y - b) <= near for a, b, _ in recent) >= _TIMES
        ]

    def _recent(self, t: float) -> list[tuple[float, float, float]]:
        return [one for one in self._seen if 0.0 <= t - one[2] < _SECONDS]
