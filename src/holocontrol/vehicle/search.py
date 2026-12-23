"""Where a recognized person can have got to: pure, no clock, no OS.

The camera says who, roughly where, and only now and then. A scan at the height of legs
says many times a second where nobody is. So: start with everywhere along the camera's
view, let that grow as fast as people walk, and take away whatever the scans see free.
Nobody crosses a place that is being watched without being seen there. Someone who walks
away takes the nearest of these places with them.

Only for people the camera shows upright: a scan passes over someone who lies there.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from holocontrol import config
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.grid import CELL, LocalGrid, shifted

_REMEMBERED_SECONDS = 1.0  # scans, for pictures that arrive late
_MOST_SEARCHED = 4  # people
# Sightings brought up to date by one scan, in one control step. Whoever has to wait
# counts by the camera alone until then. About a quarter of a millisecond each.
_MOST_WORK = 30


@dataclass(frozen=True)
class _Scan:
    t: float
    corner: np.ndarray
    nobody: np.ndarray


@dataclass
class _Places:
    """Cells one person can have been in at ``t``."""

    t: float
    corner: np.ndarray
    cells: np.ndarray
    lost: bool = False
    """Partly beyond what is remembered: only the camera counts."""
    nowhere: bool = False
    """The scans saw every place free that the camera can have meant."""
    each: list[Being] | None = None
    """What ``_each`` made of them."""


class Search:
    def __init__(self) -> None:
        self._scans: deque[_Scan] = deque()
        self._before: dict[str, _Scan] = {}
        self._places: dict[Being, _Places] = {}
        self._work_left = _MOST_WORK

    def scan(self, reading: RangeReading, grid: LocalGrid) -> None:
        """Take a reading that ``grid`` has just taken. Of no use here: scans that are
        tilted, or higher than legs."""
        t = reading.t
        if reading.height is None or reading.height > config.BEING_LEG_HEIGHT_METRES:
            return
        last = self._before.get(reading.sensor)
        if last is not None and t < last.t:
            # The clock was set back, or a reading overtaken: begin again.
            self._scans.clear()
            self._before.clear()
            self._places.clear()
            return
        if self._scans and t < self._scans[-1].t:
            return  # late: what came after it has been used already
        seen = _Scan(t, grid.corner.copy(), grid.nobody_seen_by(reading))
        before, self._before[reading.sensor] = self._before.get(reading.sensor), seen
        if before is None or not 0.0 < t - before.t <= config.BEING_SCAN_SECONDS:
            return
        # One scan may miss a leg; two in a row have to agree.
        both = seen.nobody & shifted(before.nobody, seen.corner - before.corner, False)
        self._scans.append(replace(seen, nobody=both))
        while t - self._scans[0].t > _REMEMBERED_SECONDS:
            self._scans.popleft()

    def everywhere(
        self, around: list[Being], grid: LocalGrid, t: float, x: float = 0.0, y: float = 0.0
    ) -> list[list[Being]]:
        """For each of ``around``: one for every place at which they may be. None at all
        if they are nowhere, themselves if a scan is no help. ``x, y``: the vehicle. Only
        the nearest are searched for, there is no time for a crowd."""
        self._work_left = _MOST_WORK
        near = self._nearest(around, x, y)
        out: list[list[Being]] = []
        for one in around:
            places = self._follow(one, grid) if one in near else None
            if places is None:
                out.append([one])
                continue
            if places.nowhere:
                found = [one] if t - one.seen_at <= config.BEING_UNCONFIRMED_SECONDS else []
            else:
                found = list(_each(one, places))
            for i, earlier in enumerate(one.before):
                if t - earlier.seen_at > config.BEING_MEMORY_SECONDS:
                    continue
                there = self._follow(earlier, grid)
                if there is None:
                    found.append(earlier)
                # Was it the same one? One sighting alone may be of nobody, or of someone
                # else, so those it replaced itself always count. Of the others those that
                # cannot have come to where this one is.
                elif not there.nowhere and (i < one.direct or not _meet(there, places)):
                    found += _each(earlier, there)
            out.append(found)
        return out

    def located(
        self, around: list[Being], grid: LocalGrid, t: float, x: float = 0.0, y: float = 0.0
    ) -> list[Being]:
        """For planning and showing, which want one place each: the first thing the camera
        looks at."""
        near = self._nearest(around, x, y)
        out: list[Being] = []
        for one in around:
            places = self._follow(one, grid) if one in near else None
            if places is None or places.nowhere or one.eye is None:
                if places is None or t - one.seen_at <= config.BEING_UNCONFIRMED_SECONDS:
                    out.append(one)
                continue
            body, points = config.BEING_BODY_METRES, _centres(places, places.cells)
            first = points[np.hypot(*(points - np.array(one.eye)).T).argmin()]
            there = points[np.hypot(*(points - first).T) <= 2.0 * body]
            middle = there.mean(axis=0)
            reach = float(np.hypot(*(there - middle).T).max()) + body
            out.append(replace(one, x=float(middle[0]), y=float(middle[1]), reach=reach))
        return out

    # -- following one person ----------------------------------------------

    def _nearest(self, around: list[Being], x: float, y: float) -> list[Being]:
        # Of the others the places are kept: someone may be among the nearest again soon.
        everyone = {*around, *(b for one in around for b in one.before)}
        self._places = {b: p for b, p in self._places.items() if b in everyone}
        return sorted(around, key=lambda b: math.hypot(b.x - x, b.y - y))[:_MOST_SEARCHED]

    def _follow(self, one: Being, grid: LocalGrid) -> _Places | None:
        """``None``: a scan is no help, or not yet: only the camera counts."""
        if one.eye is None or not self._scans:
            return None
        if one not in self._places:
            self._places[one] = _seen_at(one, one.eye, grid)
        places = self._places[one]
        for scan in self._scans:
            if scan.t > places.t and not places.lost and not places.nowhere:
                if self._work_left <= 0:
                    return None
                self._work_left -= 1
                _advance(places, scan)
        return None if places.lost else places


def _each(one: Being, places: _Places) -> list[Being]:
    """One for every place. Those with others on all four sides are left out: the vehicle
    would meet the edge first."""
    if places.each is None:
        c = np.pad(places.cells, 1)
        inside = c[:-2, 1:-1] & c[2:, 1:-1] & c[1:-1, :-2] & c[1:-1, 2:]
        edge = _centres(places, places.cells & ~inside).tolist()
        places.each = [
            Being(one.kind, x, y, config.BEING_BODY_METRES, places.t) for x, y in edge
        ]
    return places.each


def _meet(a: _Places, b: _Places) -> bool:
    cells = shifted(a.cells, b.corner - a.corner, False)
    return bool((cells & b.cells).any())


def _centres(places: _Places, cells: np.ndarray) -> np.ndarray:
    ix, iy = np.nonzero(cells)
    return np.column_stack(
        [(ix + places.corner[0] + 0.5) * CELL, (iy + places.corner[1] + 0.5) * CELL]
    )


def _seen_at(one: Being, eye: tuple[float, float], grid: LocalGrid) -> _Places:
    """Everywhere along the camera's view where they can have been in the picture."""
    out = _Places(
        one.seen_at, grid.corner.copy(), np.zeros((grid.cells, grid.cells), dtype=bool)
    )
    away = math.hypot(one.x - eye[0], one.y - eye[1])
    aside = config.BEING_RADIUS_METRES + config.BEING_BEARING_ERROR * away
    along = config.BEING_RADIUS_METRES + config.BEING_DISTANCE_ERROR * away
    middle, most = np.array([one.x, one.y]), max(aside, along) + CELL
    edge = grid.corner * CELL
    beyond = (middle - most < edge).any() or (middle + most > edge + grid.cells * CELL).any()
    if away < 0.1 or beyond:
        out.lost = True
        return out
    x = (np.arange(grid.cells)[:, None] + grid.corner[0] + 0.5) * CELL - eye[0]
    y = (np.arange(grid.cells)[None, :] + grid.corner[1] + 0.5) * CELL - eye[1]
    ux, uy = (one.x - eye[0]) / away, (one.y - eye[1]) / away
    out.cells = (np.abs(x * ux + y * uy - away) <= along) & (np.abs(y * ux - x * uy) <= aside)
    return out


def _advance(places: _Places, scan: _Scan) -> None:
    step = scan.corner - places.corner
    if step.any():
        before = places.cells.sum()
        places.cells, places.corner = shifted(places.cells, step, False), scan.corner
        places.lost = bool(places.cells.sum() < before)
    # One cell more than they can walk: cells are coarse, and a leg swings ahead.
    cells = _spread(places.cells, config.BEING_WALKING_SPEED * (scan.t - places.t) + CELL)
    rim = cells[0].any() or cells[-1].any() or cells[:, 0].any() or cells[:, -1].any()
    places.lost = places.lost or bool(rim)
    places.cells, places.t = cells & ~scan.nobody, scan.t
    places.nowhere, places.each = not places.cells.any(), None


def _spread(cells: np.ndarray, metres: float) -> np.ndarray:
    """Every cell within ``metres`` of a marked one."""
    ix, iy = np.nonzero(cells)
    if not len(ix):
        return cells
    reach, n = math.ceil(metres / CELL), len(cells)
    a, b = max(0, int(ix.min()) - reach), min(n, int(ix.max()) + reach + 1)
    c, d = max(0, int(iy.min()) - reach), min(n, int(iy.max()) + reach + 1)
    part = np.pad(cells[a:b, c:d], reach)
    found = np.zeros((b - a, d - c), dtype=bool)
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            if math.hypot(i, j) * CELL <= metres + 1e-9:
                found |= part[reach + i : reach + i + b - a, reach + j : reach + j + d - c]
    out = np.zeros_like(cells)
    out[a:b, c:d] = found
    return out
