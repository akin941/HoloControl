"""Ties the vehicle's map to the earth with satellite positions.

Satellites say where the vehicle is to a metre or two, never where it faces, and
now and then nonsense. The vehicle's own count (corrected by lidar where there is
something to see) is smooth but drifts. A small Kalman filter joins the two.

Like all corrections it is used for the goal only: see
docs/superpowers/specs/2026-12-22-localization-design.md.

Pure: fixes and positions in, numbers out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.vehicle.commands import Odometry
from holocontrol.vehicle.localizer import Shift

_EARTH_RADIUS = 6_371_000.0
# Nobody drives further than this from the origin, metres.
_FURTHEST = 1e6


@dataclass(frozen=True)
class PositionFix:
    """Where a satellite receiver says the vehicle is."""

    t: float
    x: float
    y: float
    """Metres in the frame the goal is given in: x east, y north if that comes
    from ``fix_from_latlon``."""
    sigma: float
    """Metres it is typically off by, as the receiver reports."""


def fix_from_latlon(
    t: float, lat: float, lon: float, sigma: float, origin: tuple[float, float]
) -> PositionFix:
    """Metres east and north of ``origin`` (degrees). Good to a few centimetres
    within some kilometres of it."""
    x = math.radians(lon - origin[1]) * math.cos(math.radians(origin[0])) * _EARTH_RADIUS
    return PositionFix(t, x, math.radians(lat - origin[0]) * _EARTH_RADIUS, sigma)


def _plausible(fix: PositionFix) -> bool:
    """Receivers write "unknown" in many ways: nothing, NaN, the largest number."""
    values = (fix.t, fix.x, fix.y, fix.sigma)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return False
    return max(abs(fix.x), abs(fix.y)) <= _FURTHEST and 0.001 <= fix.sigma <= 1000.0


class Anchor:
    """Keeps the shift from the vehicle's map to the earth.

    The vehicle must start roughly where and as its map says: a compass is good
    enough. From then on driving shows which way it faces.
    """

    def __init__(self) -> None:
        self.shift = Shift()
        self.rejected = 0
        """Fixes in a row that were too far off to believe."""
        self.fixed_at = -math.inf
        s = config.ANCHOR_START_METRES, config.ANCHOR_START_METRES, config.ANCHOR_START_RAD
        self._spread = np.diag(np.square(s))
        """Covariance of the vehicle's x, y, yaw on the earth."""
        self._last: Odometry | None = None

    @property
    def sigma(self) -> float:
        """Metres the position on the earth is typically off by."""
        return math.sqrt(max(0.0, float(self._spread[0, 0] + self._spread[1, 1]) / 2.0))

    def move(self, here: Odometry, recognized: bool) -> None:
        """The vehicle's position on its map, at every step. ``recognized``: the
        lidar confirmed it, so that it drifts far less."""
        last, self._last = self._last, here
        if last is None:
            return
        dx, dy = here.x - last.x, here.y - last.y
        way = math.hypot(dx, dy)
        turned = abs(math.remainder(here.yaw - last.yaw, 2.0 * math.pi))
        share = config.ANCHOR_DRIFT_RECOGNIZED if recognized else config.ANCHOR_DRIFT
        # On the earth the same step points elsewhere if the heading is wrong.
        c, s = math.cos(self.shift.yaw), math.sin(self.shift.yaw)
        ex, ey = c * dx - s * dy, s * dx + c * dy
        push = np.eye(3)
        push[0, 2], push[1, 2] = -ey, ex
        # Counted per metre, however many steps it takes.
        grown = share * share * way
        turn = (share * 0.5) ** 2 * way + (share * turned) ** 2
        self._spread = push @ self._spread @ push.T + np.diag([grown, grown, turn])

    def fix(self, fix: PositionFix, here: Odometry) -> bool:
        """``here``: the vehicle's position on its map at the time of the fix.
        Returns whether the fix was believed."""
        if not _plausible(fix):
            return False
        at = self.shift.apply(np.array([[here.x, here.y]]))[0]
        off = np.array([fix.x, fix.y]) - at
        # Its errors hang together for a minute or so, and there are many fixes in
        # one: each counts as much less than it claims.
        noise = np.eye(2) * (fix.sigma * config.ANCHOR_FIX_CAUTION) ** 2
        expected = self._spread[:2, :2] + noise
        if off @ np.linalg.solve(self._spread[:2, :2] + np.eye(2) * fix.sigma**2, off) > (
            config.ANCHOR_GATE_SIGMAS**2
        ):
            self.rejected += 1
            if self.rejected < config.ANCHOR_REJECT_IN_A_ROW:
                return False
            # That many agree against it: it is the vehicle that is lost.
            self._spread += np.diag([off @ off, off @ off, config.ANCHOR_START_RAD**2])
            expected = self._spread[:2, :2] + noise
        self.rejected, self.fixed_at = 0, fix.t
        gain = np.linalg.solve(expected, self._spread[:2, :]).T
        step = gain @ off
        keep = np.eye(3)
        keep[:, :2] -= gain
        # This form stays symmetric and positive whatever the rounding.
        self._spread = keep @ self._spread @ keep.T + gain @ noise @ gain.T
        # Turn about the vehicle, then move.
        turn = Shift(yaw=float(step[2]))
        swung = turn.apply(at[None])[0]
        about = Shift(float(at[0] - swung[0] + step[0]), float(at[1] - swung[1] + step[1]), turn.yaw)
        self.shift = about.after(self.shift)
        return True

    def to_earth(self, here: Odometry) -> tuple[float, float]:
        x, y = self.shift.apply(np.array([[here.x, here.y]]))[0]
        return float(x), float(y)

    def from_earth(self, x: float, y: float) -> tuple[float, float]:
        px, py = self.shift.inverse().apply(np.array([[x, y]]))[0]
        return float(px), float(py)
