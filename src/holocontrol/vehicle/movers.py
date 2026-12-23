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
    """Recent times and extents (least x, least y, greatest x, greatest y), oldest first."""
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
        if len(cells) > config.VEHICLE_MOVER_MAX_CELLS:
            return  # Rain, leaves, a dense cloud: nothing to follow in time.
        found = _groups(cells)
        if len(found) > config.VEHICLE_MOVER_MAX_GROUPS:
            return
        for members in found:
            points = (cells[members] + 0.5) * CELL
            if np.ptp(points, axis=0).max() > config.VEHICLE_MOVER_MAX_SIZE:
                continue
            self._groups.append(self._follow(old, points, float(recently[members].mean()), t))
        # Not seen this time: kept for a moment, as others may pass in front.
        waiting = [g for g in old if 0.0 <= t - g.seen_at <= config.VEHICLE_MOVER_WATCH_SECONDS]
        waiting.sort(key=lambda g: g.seen_at, reverse=True)
        self._groups += waiting[: config.VEHICLE_MOVER_MAX_GROUPS]

    def _follow(self, old: list[Mover], points: np.ndarray, fresh: float, t: float) -> Mover:
        """Continue the nearest group from before, or start a new one."""
        low, high = points.min(axis=0), points.max(axis=0)
        centre, extent = (low + high) / 2.0, np.concatenate([low, high])
        points = edge_of(points)
        best, nearest = None, config.VEHICLE_MOVER_MAX_JUMP
        for i, group in enumerate(old):
            # Plain numbers: this runs for every pair, numpy would be ten times slower.
            later = t - group.seen_at
            gap = math.hypot(
                centre[0] - group.centre[0] - group.velocity[0] * later,
                centre[1] - group.centre[1] - group.velocity[1] * later,
            )
            if gap < nearest and later > 0.0:
                best, nearest = i, gap
        if best is None:
            return Mover(points, centre, t, past=[(t, extent)], fresh=fresh)
        before = old.pop(best)
        past = [
            p for p in before.past if t - p[0] <= config.VEHICLE_MOVER_WATCH_SECONDS
        ] or before.past[-1:]
        past = [*past, (t, extent)]
        times = np.array([p[0] for p in past]) - t
        extents = np.array([p[1] for p in past])
        # The slope of a straight line through the recent places of each side.
        spread = times - times.mean()
        slopes = spread @ (extents - extents.mean(axis=0)) / max(1e-9, float(spread @ spread))
        velocity = _common(slopes[:2], slopes[2:])
        return Mover(points, centre, t, velocity, past, 0.5 * before.fresh + 0.5 * fresh)

    def restless(self, t: float) -> list[Mover]:
        """Groups that stand, at least partly, where it was free a moment ago: sure
        to move or not, they are no landmarks."""
        return [
            g for g in self._groups
            if g.fresh >= config.VEHICLE_MOVER_FRESH_SHARE / 2.0
            and 0.0 <= t - g.seen_at <= config.VEHICLE_MOVER_FORGET_SECONDS
        ]

    def moving(self, t: float) -> list[Mover]:
        """Groups that move and were seen recently enough to say where they are."""
        return [
            g for g in self._groups
            if g.is_moving and 0.0 <= t - g.seen_at <= config.VEHICLE_MOVER_FORGET_SECONDS
        ]


def _common(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """What both sides of a thing do. When more or less of it comes into view only
    one side shifts, or they part: that is no motion."""
    slower = np.where(np.abs(low) < np.abs(high), low, high)
    return np.asarray(np.where(low * high > 0.0, slower, 0.0))


def edge_of(points: np.ndarray) -> np.ndarray:
    """Without the cells that have others on all four sides: the vehicle would
    meet the edge first."""
    if len(points) < 9:
        return points
    cells = np.floor(points / CELL).astype(int)
    known = set(map(tuple, cells.tolist()))
    inner = [
        {(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)} <= known for i, j in cells.tolist()
    ]
    return np.asarray(points[~np.array(inner)])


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
        closest = float((gap - doubt).min())
        if not math.isfinite(closest):
            return -math.inf  # Not a number: assume the worst.
        least = min(least, closest)
    return least
