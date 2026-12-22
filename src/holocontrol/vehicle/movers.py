"""Finds things that move, and says where they will be.

A wall seen from a moving vehicle seems to move too: the part of it that is in
view changes. What tells a moving thing apart is that it stands where free space
was seen a moment ago. Only groups of points for which that holds are followed.

Prediction can only add reasons to slow down; nothing here clears an obstacle.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from holocontrol import config

CELL = config.VEHICLE_GRID_CELL_METRES


@dataclass
class Mover:
    """One followed group, in world coordinates."""

    points: np.ndarray
    """(N, 2) metres: its cells when last seen."""
    centre: np.ndarray
    seen_at: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    """Metres per second."""
    past: list[tuple[float, np.ndarray]] = field(default_factory=list)
    """Recent times and centres, oldest first."""
    fresh: float = 0.0
    """Share of its cells that were free space a moment ago."""

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.velocity))

    @property
    def is_moving(self) -> bool:
        return (
            self.past[-1][0] - self.past[0][0] >= config.VEHICLE_MOVER_WATCH_SECONDS * 0.6
            and self.fresh >= config.VEHICLE_MOVER_FRESH_SHARE
            and self.speed >= config.VEHICLE_MOVER_MIN_SPEED
        )


class MoverTracker:
    """Follows the groups one sensor sees. Feed it readings in order of time."""

    def __init__(self) -> None:
        self._groups: list[Mover] = []

    def update(self, cells: np.ndarray, was_free: np.ndarray, t: float) -> None:
        """``cells``: (N, 2) whole cell numbers with something in them;
        ``was_free``: seconds since each was seen free (infinity: never)."""
        cells, first = np.unique(cells, axis=0, return_index=True)
        recently = was_free[first] <= config.VEHICLE_MOVER_WATCH_SECONDS * 2.0
        old, self._groups = self._groups, []
        for members in _groups(cells):
            points = (cells[members] + 0.5) * CELL
            if np.ptp(points, axis=0).max() > config.VEHICLE_MOVER_MAX_SIZE:
                continue
            self._groups.append(self._follow(old, points, float(recently[members].mean()), t))
        # Not seen this time: kept for a moment, as others may pass in front.
        self._groups += [
            g for g in old if 0.0 <= t - g.seen_at <= config.VEHICLE_MOVER_WATCH_SECONDS
        ]

    def _follow(self, old: list[Mover], points: np.ndarray, fresh: float, t: float) -> Mover:
        """Continue the nearest group from before, or start a new one."""
        centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
        best, nearest = None, config.VEHICLE_MOVER_MAX_JUMP
        for i, group in enumerate(old):
            expected = group.centre + group.velocity * (t - group.seen_at)
            gap = float(np.hypot(*(centre - expected)))
            if gap < nearest and t > group.seen_at:
                best, nearest = i, gap
        if best is None:
            return Mover(points, centre, t, past=[(t, centre)], fresh=fresh)
        before = old.pop(best)
        past = [
            p for p in before.past if t - p[0] <= config.VEHICLE_MOVER_WATCH_SECONDS
        ] or before.past[-1:]
        past = [*past, (t, centre)]
        times = np.array([p[0] for p in past]) - t
        places = np.array([p[1] for p in past])
        # The slope of a straight line through the recent places.
        spread = times - times.mean()
        velocity = spread @ (places - places.mean(axis=0)) / max(1e-9, float(spread @ spread))
        return Mover(points, centre, t, velocity, past, 0.5 * before.fresh + 0.5 * fresh)

    def moving(self, t: float) -> list[Mover]:
        """Groups that move and were seen recently enough to say where they are."""
        return [
            g for g in self._groups
            if g.is_moving and 0.0 <= t - g.seen_at <= config.VEHICLE_MOVER_FORGET_SECONDS
        ]


def _groups(cells: np.ndarray) -> list[list[int]]:
    """Indices of cells that touch each other, or nearly (one cell between)."""
    where = {(int(i), int(j)): k for k, (i, j) in enumerate(cells)}
    groups = []
    while where:
        start, k = where.popitem()
        group, border = [k], [start]
        while border:
            i, j = border.pop()
            for di in (-2, -1, 0, 1, 2):
                for dj in (-2, -1, 0, 1, 2):
                    k2 = where.pop((i + di, j + dj), None)
                    if k2 is not None:
                        group.append(k2)
                        border.append((i + di, j + dj))
        groups.append(group)
    return groups


def nearest_approach(
    movers: list[Mover],
    outline_distance: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    yaw: np.ndarray,
    after: np.ndarray,
    t: float,
) -> float:
    """Smallest gap, less the uncertainty, between the vehicle at places
    ``x, y, yaw`` (world) ``after`` seconds from now and where the movers will be.

    ``outline_distance(x, y)`` gives metres from the vehicle's outline to points
    in the vehicle's frame."""
    least = math.inf
    cos, sin = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    for mover in movers:
        later = (t - mover.seen_at) + after[:, None]
        px = mover.points[None, :, 0] + mover.velocity[0] * later - x[:, None]
        py = mover.points[None, :, 1] + mover.velocity[1] * later - y[:, None]
        gap = outline_distance(cos * px + sin * py, -sin * px + cos * py)
        doubt = CELL * 0.71 + config.VEHICLE_MOVER_DOUBT * later
        least = min(least, float((gap - doubt).min()))
    return least
