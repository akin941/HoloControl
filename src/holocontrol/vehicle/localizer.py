"""Corrects the vehicle's own count of its position by recognizing surroundings.

Scans are kept along the way; each new one is aligned to those kept nearby.
What comes out is a correction (map = correction applied to the vehicle's own
count), used for the goal only: see "The one rule" in
docs/superpowers/specs/2026-12-22-localization-design.md.

Pure: readings and positions in, numbers out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from holocontrol import config
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.commands import Odometry
from holocontrol.vehicle.movers import Mover

_ROUNDS = 12
# A match wanders by this much, metres and radians, though nothing moved.
_JITTER, _JITTER_TURN = 0.01, 0.004
# A reading older than the last by more than this means its clock was set back.
_RESTART_SECONDS = 1.0



@dataclass(frozen=True)
class Shift:
    """Turn by ``yaw`` about the origin, then move by ``x, y``."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def apply(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) points."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.asarray(points @ np.array([[c, s], [-s, c]]) + [self.x, self.y])

    def after(self, first: Shift) -> Shift:
        """One shift for ``first`` and then this."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Shift(
            self.x + c * first.x - s * first.y, self.y + s * first.x + c * first.y,
            math.remainder(self.yaw + first.yaw, 2.0 * math.pi),
        )

    def inverse(self) -> Shift:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Shift(-c * self.x - s * self.y, s * self.x - c * self.y, -self.yaw)


@dataclass(frozen=True)
class Match:
    """How the last scan was used."""

    believed: bool
    reason: str = ""
    """Why not, if it was not."""
    share: float = 0.0
    """Share of the points that agreed with the map."""


@dataclass
class _Kept:
    x: float
    y: float
    yaw: float
    points: np.ndarray
    """(N, 2) in the map."""
    normals: np.ndarray
    """(N, 2) unit vectors across the surface at each point."""


class Localizer:
    """Feed it one all-round sensor's readings, oldest first."""

    def __init__(self) -> None:
        self.correction = Shift()
        self.last = Match(False, "nothing seen yet")
        self._kept: list[_Kept] = []
        self._seen_at = -math.inf
        self._last_at: Odometry | None = None
        self._room = 0.0
        self._room_turn = 0.0
        """How far off the count can have become since it was last corrected."""

    def to_map(self, now: Odometry) -> Odometry:
        c = self.correction
        x, y = c.apply(np.array([[now.x, now.y]]))[0]
        return replace(now, x=float(x), y=float(y), yaw=math.remainder(now.yaw + c.yaw, 2 * math.pi))

    def point_on_map(self, x: float, y: float) -> tuple[float, float]:
        px, py = self.correction.apply(np.array([[x, y]]))[0]
        return float(px), float(py)

    def from_map(self, x: float, y: float) -> tuple[float, float]:
        """A map point in the vehicle's own count, where grid and planner live."""
        px, py = self.correction.inverse().apply(np.array([[x, y]]))[0]
        return float(px), float(py)

    def see(self, reading: RangeReading, at: Odometry, movers: list[Mover]) -> Match:
        """``at``: the vehicle's own count when the reading was made."""
        if self._seen_at - _RESTART_SECONDS <= reading.t <= self._seen_at:
            return self.last  # another part of the same scan, or a late one
        points = _standing(reading, at, movers)
        if len(points) < config.LOCALIZE_MIN_POINTS:
            self.last = Match(False, "too little to go by")
            return self.last
        self._seen_at = reading.t
        self._allow(at)
        guess = self.to_map(at)
        near = [
            k for k in self._kept
            if math.hypot(k.x - guess.x, k.y - guess.y) <= reading.max_range * 0.7
        ]
        if near:
            step, self.last = _align(self.correction.apply(points), guess, near)
            if not self.last.believed:
                return self.last
            x, y = step.apply(np.array([[guess.x, guess.y]]))[0]
            moved = math.hypot(x - guess.x, y - guess.y)
            if moved > self._room + _JITTER or abs(step.yaw) > self._room_turn + _JITTER_TURN:
                # The surroundings moved, not the vehicle: a ship passing by.
                self.last = Match(False, "more than the way since then explains", self.last.share)
                return self.last
            self._room = max(0.0, self._room - moved)
            self._room_turn = max(0.0, self._room_turn - abs(step.yaw))
            self.correction = step.after(self.correction)
        elif self._kept:
            self.last = Match(False, "left the map")
        else:
            self.last = Match(True, share=1.0)
        self._keep(self.correction.apply(points), self.to_map(at))
        return self.last

    def _allow(self, at: Odometry) -> None:
        last, self._last_at = self._last_at, at
        if last is None:
            return
        way = math.hypot(at.x - last.x, at.y - last.y)
        turned = abs(math.remainder(at.yaw - last.yaw, 2.0 * math.pi))
        share = config.LOCALIZE_WORST_DRIFT
        self._room = min(config.LOCALIZE_MAX_STEP_METRES, self._room + share * way)
        self._room_turn = min(
            math.radians(config.LOCALIZE_MAX_STEP_DEG),
            self._room_turn + share * turned + share * 0.5 * way,
        )

    def _keep(self, points: np.ndarray, here: Odometry) -> None:
        for k in self._kept:
            turned = abs(math.remainder(k.yaw - here.yaw, 2.0 * math.pi))
            if (
                math.hypot(k.x - here.x, k.y - here.y) < config.LOCALIZE_KEEP_METRES
                and turned < math.radians(config.LOCALIZE_KEEP_DEG)
            ):
                return
        points, normals = _with_normals(points)
        if len(points):
            self._kept.append(_Kept(here.x, here.y, here.yaw, points, normals))
            del self._kept[: -config.LOCALIZE_MAX_SCANS]


def _standing(reading: RangeReading, at: Odometry, movers: list[Mover]) -> np.ndarray:
    """The reading's points in the vehicle's own count, without what moves."""
    ox, oy = reading.origin
    found = reading.points[:, :2]
    found = found[np.hypot(found[:, 0] - ox, found[:, 1] - oy) < reading.max_range]
    points = Shift(at.x, at.y, at.yaw).apply(found)
    for mover in movers:
        low, high = mover.points.min(axis=0) - 0.3, mover.points.max(axis=0) + 0.3
        points = points[~((points >= low) & (points <= high)).all(axis=1)]
    return points


def _thinned(points: np.ndarray, most: int) -> np.ndarray:
    """One point per 5 cm, and no more than ``most``: the time this takes must not
    depend on how fine the scanner is."""
    _, first = np.unique(np.floor(points / 0.05).astype(int), axis=0, return_index=True)
    points = points[np.sort(first)]
    return points[:: len(points) // most + 1]


def _with_normals(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direction across the surface, from the neighbours within 0.3 m. Lone points
    have none and are left out."""
    points = _thinned(points, 500)
    away = points[:, None, :] - points[None, :, :]
    close = (away**2).sum(axis=2) < 0.3**2
    enough = close.sum(axis=1) >= 3
    points_out, normals = points[enough], []
    for row in close[enough]:
        some = points[row] - points[row].mean(axis=0)
        _, vectors = np.linalg.eigh(some.T @ some)
        normals.append(vectors[:, 0])
    return points_out, np.array(normals).reshape(-1, 2)


def _align(points: np.ndarray, guess: Odometry, near: list[_Kept]) -> tuple[Shift, Match]:
    """The small shift that lays ``points`` on the kept ones, point to surface."""
    near = sorted(near, key=lambda k: math.hypot(k.x - guess.x, k.y - guess.y))[:6]
    known = np.concatenate([k.points for k in near])
    normals = np.concatenate([k.normals for k in near])
    points = _thinned(points, 250)
    centre = np.array([guess.x, guess.y])
    table = _Nearest(known, config.LOCALIZE_REACH_METRES)
    total = Shift()
    share = 0.0
    for i in range(_ROUNDS):
        moved = total.apply(points)
        reach = max(
            config.LOCALIZE_FINE_METRES,
            config.LOCALIZE_REACH_METRES * (1.0 - i / (_ROUNDS * 0.6)),
        )
        partner, distance = table.find(moved)
        good = distance < reach
        share = float((distance < config.LOCALIZE_FINE_METRES).mean())
        if good.sum() < config.LOCALIZE_MIN_POINTS:
            return Shift(), Match(False, "does not look like the map", share)
        n, p = normals[partner[good]], moved[good] - centre
        off = ((known[partner[good]] - moved[good]) * n).sum(axis=1)
        # Unknowns: move x, move y, turn about the vehicle (in metres at 3 m).
        rows = np.column_stack([n, (p[:, 0] * n[:, 1] - p[:, 1] * n[:, 0]) / 3.0])
        weight = 1.0 / (1.0 + (off / 0.05) ** 2)
        held, directions = np.linalg.eigh((rows * weight[:, None]).T @ rows / weight.sum())
        pull = directions.T @ ((rows * weight[:, None]).T @ off / weight.sum())
        # Directions that nothing holds stay as the vehicle counted them.
        fixed = held > config.LOCALIZE_MIN_HOLD
        x, y, turn = directions @ np.where(fixed, pull / np.maximum(held, 1e-9), 0.0)
        turn /= 3.0
        swung = Shift(yaw=turn).apply(centre[None])[0]
        about = Shift(float(centre[0] - swung[0]), float(centre[1] - swung[1]), float(turn))
        total = Shift(float(x), float(y)).after(about).after(total)
        if abs(x) + abs(y) + abs(turn) < 1e-4 and reach <= config.LOCALIZE_FINE_METRES:
            break
    here = total.apply(centre[None])[0] - centre
    if share < config.LOCALIZE_MIN_SHARE:
        return Shift(), Match(False, "does not look like the map", share)
    if (
        math.hypot(*here) > config.LOCALIZE_MAX_STEP_METRES
        or abs(total.yaw) > math.radians(config.LOCALIZE_MAX_STEP_DEG)
    ):
        return Shift(), Match(False, "too far from what was expected", share)
    return total, Match(True, share=share)


class _Nearest:
    """Nearest known point, looked up on squares of side ``reach``."""

    def __init__(self, known: np.ndarray, reach: float) -> None:
        self._reach = reach
        self._known = known
        self._somewhere = np.vstack([known, np.full((1, 2), np.inf)])
        self._squares: dict[tuple[int, int], list[int]] = {}
        for i, (a, b) in enumerate(np.floor(known / reach).astype(int).tolist()):
            self._squares.setdefault((a, b), []).append(i)
        self._around: dict[tuple[int, int], np.ndarray] = {}

    def find(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        squares, which = np.unique(
            np.floor(points / self._reach).astype(int), axis=0, return_inverse=True
        )
        near = [self._candidates(a, b) for a, b in squares.tolist()]
        # One row of candidates for every square, filled up with a place that is nowhere.
        table = np.full((len(near), max(1, *map(len, near), 0)), len(self._known))
        for row, some in zip(table, near, strict=True):
            row[: len(some)] = some
        mine = table[which.reshape(-1)]
        apart = points[:, None, :] - self._somewhere[mine]
        square = apart[:, :, 0] ** 2 + apart[:, :, 1] ** 2
        best = square.argmin(axis=1)
        every = np.arange(len(points))
        partner, distance = mine[every, best], np.sqrt(square[every, best])
        return np.where(np.isfinite(distance), partner, 0), distance

    def _candidates(self, a: int, b: int) -> np.ndarray:
        if (a, b) not in self._around:
            self._around[(a, b)] = np.array(
                [
                    i for da in (-1, 0, 1) for db in (-1, 0, 1)
                    for i in self._squares.get((a + da, b + db), ())
                ],
                dtype=int,
            )
        return self._around[(a, b)]
