"""Remembers walls for longer than the governor's grid does, to choose the way.

The grid holds 12 m around the vehicle and forgets the rest, which is right for what must
not be hit: only what was seen lately counts. But a vehicle that has left a dead end must
not believe, once its end is out of sight, that it leads somewhere. This keeps a coarser
picture of a larger area and finds out through which side of the grid the goal is reached.

For the way only. The governor never hears of it, and a remembered wall is dear, not
closed: somebody who stood in a door has not closed it for ever.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from holocontrol import config
from holocontrol.vehicle.commands import Odometry, VehicleProfile
from holocontrol.vehicle.grid import CELL, LocalGrid, shifted

_STEP = 0.2
# Every look counts for or against something being there. From afar, light that brushes
# along a wall seems to pass through it, so such a look counts little against what was seen
# often; and somebody who walks by is forgotten after a few looks.
_SEEN, _SEEN_THROUGH, _SEEN_THROUGH_NEAR = 2, -1, -5
_NEAR = 4.0  # metres
_WALL_FROM, _MOST = 5, 20
_UNKNOWN_PRICE = 1.3
_WALL_PRICE = 1000.0
"""Per cell: any way round that is known or possible is better. Without one it goes to the
wall and has another look, instead of giving up because of what it once saw."""
_DOOR_PRICE, _FAILED_PRICE = 8.0, 60.0
_CHOSEN_SHARE = 0.75
_LOOKS_BETWEEN = 2
_DETOUR_FROM, _DETOUR_CELLS = 1.1, 10
"""So much longer than the straight way, and two metres: something is in between."""
_ROUNDS = 2  # of sweeps in one call: about 15 ms in the simulator's container


class Memory:
    def __init__(self, profile: VehicleProfile) -> None:
        self.cells = 2 * round(config.VEHICLE_MEMORY_METRES / _STEP)
        self.corner = np.zeros(2, dtype=int)
        self._sure = np.zeros((self.cells, self.cells), dtype=np.int8)
        """How sure it is that something is there."""
        self._known = np.zeros((self.cells, self.cells), dtype=bool)
        self._centred = False
        # Cells are coarse and cover more than the wall already: rounded up, a door 1.2 m
        # wide would be closed to a vehicle of 0.4 m.
        self._reach = math.floor((profile.footprint.width / 2.0 + profile.margin) / _STEP)
        self._to_go: np.ndarray | None = None
        """Steps to the goal from every cell, as of the last time it was worked out."""
        self._to_go_corner = self.corner
        self._detour = False
        """Whether the way chosen was much longer than a straight one. Then it is followed
        until the goal is near: left half way, the straight one would lead back."""
        self._work: _Sweeps | None = None
        self.avoid: list[tuple[float, float, float]] = []
        """x, y and reach (on the map) of places that turned out not to be passable."""
        self._looks = 0
        """How often it has learned since it last began to work out the way."""
        self._chosen: list[tuple[int, int]] = []
        """Cells of the world along the way last chosen."""

    # -- taking in ---------------------------------------------------------

    def learn(self, grid: LocalGrid, here: Odometry, on_map: Odometry, t: float) -> None:
        """Take over what the grid holds now. Twice a second is enough. ``here``: where the vehicle counts itself to
        be; ``on_map``: where it is on the map, which does not drift."""
        self._looks += 1
        self._follow(on_map.x, on_map.y)
        n = grid.cells // 2
        blocks = (n, 2, n, 2)
        size = 2 * n
        walls = grid.occupied[:size, :size].reshape(blocks).any(axis=(1, 3))
        # What moves is no wall, nor is the trail behind it: it would be taken round the
        # front of a ship because the way behind it seemed closed.
        passing = np.zeros_like(walls)
        for mover in grid.movers(t):
            mx, my, inside = grid.index(mover.points[:, 0], mover.points[:, 1])
            mx, my = mx[inside] // 2, my[inside] // 2
            fits = (mx < n) & (my < n)
            passing[mx[fits], my[fits]] = True
        if passing.any():
            for _ in range(2):
                passing = _wider(passing)
            walls &= ~passing
        # Seen free just now. The grid also loses marks to light that only brushes by.
        free = (t - grid.free_at[:size, :size] < 1.0).reshape(blocks).all(axis=(1, 3)) & ~walls
        x = ((np.arange(n) * 2 + 1 + grid.corner[0]) * CELL)[:, None] - here.x
        y = ((np.arange(n) * 2 + 1 + grid.corner[1]) * CELL)[None, :] - here.y
        turn = on_map.yaw - here.yaw
        c, s = math.cos(turn), math.sin(turn)
        ix = np.floor((on_map.x + c * x - s * y) / _STEP).astype(int) - self.corner[0]
        iy = np.floor((on_map.y + s * x + c * y) / _STEP).astype(int) - self.corner[1]
        inside = (ix >= 0) & (iy >= 0) & (ix < self.cells) & (iy < self.cells)
        # Beside something that is seen, a place seen through is more likely light that
        # brushed along it than a gap. That says nothing against the wall, but the place
        # itself is known.
        known = free & inside
        self._known[ix[known], iy[known]] = True
        free &= ~_wider(walls)
        near = np.hypot(x, y) <= _NEAR
        for marked, change in (
            (passing, _SEEN_THROUGH_NEAR),
            (free & near, _SEEN_THROUGH_NEAR), (free & ~near, _SEEN_THROUGH), (walls, _SEEN),
        ):
            at = ix[marked & inside], iy[marked & inside]
            self._sure[at] = np.clip(self._sure[at] + change, 0, _MOST)
            self._known[at] = True

    def _follow(self, x: float, y: float) -> None:
        wanted = np.floor(np.array([x, y]) / _STEP).astype(int) - self.cells // 2
        step = wanted - self.corner
        if self._centred and np.abs(step).max() <= self.cells // 8:
            return
        self._centred, self.corner = True, wanted
        self._sure = shifted(self._sure, step, 0)
        self._known = shifted(self._known, step, False)

    @property
    def walls(self) -> np.ndarray:
        return np.asarray(self._sure >= _WALL_FROM)

    def wall_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Whether something is remembered at these places (on the map)."""
        i = np.floor(x / _STEP).astype(int) - self.corner[0]
        j = np.floor(y / _STEP).astype(int) - self.corner[1]
        inside = (i >= 0) & (j >= 0) & (i < self.cells) & (j < self.cells)
        out = np.zeros(i.shape, dtype=bool)
        out[inside] = self.walls[i[inside], j[inside]]
        return out

    # -- finding the way ---------------------------------------------------

    def think(self, x: float, y: float, goal: tuple[float, float]) -> None:
        """Work on the way from ``x, y`` to ``goal`` (on the map) for a moment. Until it is
        done, the last one worked out counts."""
        if self._work is None:
            if self._to_go is not None and self._looks < _LOOKS_BETWEEN:
                return  # little can have changed
            self._looks = 0
            self._work = _Sweeps(self._prices(), self._cell(*goal))
            self._work_corner = self.corner
        if self._work.go_on(_ROUNDS):
            self._to_go, self._to_go_corner = self._work.steps, self._work_corner
            self._work = None
            self._chosen = way = self._walk(x, y, 4 * self.cells)
            if way:
                gone = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in pairwise(way))
                straight = abs(way[-1][0] - way[0][0]) + abs(way[-1][1] - way[0][1])
                self._detour = self._detour or gone > _DETOUR_FROM * straight + _DETOUR_CELLS

    def _prices(self) -> np.ndarray:
        solid = walls = self.walls
        for _ in range(self._reach):
            walls = _wider(walls)
        price = np.where(self._known, 1.0, _UNKNOWN_PRICE)
        if self._chosen:
            # Stay with the way chosen unless another one is clearly better.
            along = np.zeros_like(walls)
            i, j = np.array(self._chosen).T - self.corner[:, None]
            inside = (i >= 0) & (j >= 0) & (i < self.cells) & (j < self.cells)
            along[i[inside], j[inside]] = True
            for _ in range(3):
                along = _wider(along)
            price = np.where(along, _CHOSEN_SHARE * price, price)
        price = np.where(_wider(walls), 2.0 * price, price)  # a tight fit
        # Cells are coarse. Beside a wall, what was seen to be free may be a door only just
        # wide enough: dear. What was never seen there is rather a bit of the wall that was
        # not: closed.
        price = np.where(walls, np.where(self._known & ~solid, _DOOR_PRICE, _WALL_PRICE), price)
        axis_x, axis_y = ((np.arange(self.cells) + c + 0.5) * _STEP for c in self.corner)
        for x, y, reach in self.avoid:
            there = np.hypot(axis_x[:, None] - x, axis_y[None, :] - y) <= reach
            price[there] = np.maximum(price[there], _FAILED_PRICE)
        return np.asarray(price)

    def _cell(self, x: float, y: float) -> tuple[int, int]:
        i = math.floor(x / _STEP) - int(self.corner[0])
        j = math.floor(y / _STEP) - int(self.corner[1])
        return min(self.cells - 1, max(0, i)), min(self.cells - 1, max(0, j))

    def towards(self, x: float, y: float, reach: float) -> list[tuple[float, float]]:
        """The way from ``x, y`` to the goal as far as it stays within ``reach`` of there on
        both axes; empty if the goal itself does, if nothing is known, or if nothing is in
        the way: then the planner does better by itself."""
        far = math.floor(reach / _STEP)
        if not self._detour:
            return []
        way = self._walk(x, y, 8 * far)
        if not way:
            return []
        end = next(
            (k for k, c in enumerate(way) if max(abs(c[0] - way[0][0]), abs(c[1] - way[0][1])) > far), None
        )
        if end is None:
            self._detour = False
            return []
        return [((i + 0.5) * _STEP, (j + 0.5) * _STEP) for i, j in way[:end]]

    def _walk(self, x: float, y: float, most: int) -> list[tuple[int, int]]:
        """Cells of the world, downhill to the goal, at most so many."""
        field = self._to_go
        if field is None:
            return []
        n, (ci, cj) = self.cells, (int(v) for v in self._to_go_corner)
        i, j = math.floor(x / _STEP) - ci, math.floor(y / _STEP) - cj
        way: list[tuple[int, int]] = []
        while 0 < i < n - 1 and 0 < j < n - 1 and len(way) < most:
            way.append((i + ci, j + cj))
            di, dj = divmod(int(field[i - 1 : i + 2, j - 1 : j + 2].argmin()), 3)
            if (di, dj) == (1, 1):
                break
            i, j = i + di - 1, j + dj - 1
        return way


class _Sweeps:
    """Fewest steps to one cell from all others, along rows and columns. One sweep carries
    a value along a whole row at once, so it takes about as many rounds as the longest way
    has corners, not as many as it has cells."""

    def __init__(self, price: np.ndarray, goal: tuple[int, int]) -> None:
        self.steps = np.full(price.shape, 1e9)
        self.steps[goal] = 0.0
        # What it costs to get from the start of the row to the middle of each cell.
        self._along = [np.cumsum(price, axis=a) - price / 2.0 for a in (0, 1)]

    def go_on(self, rounds: int) -> bool:
        """Whether nothing changes any more."""
        steps = self.steps
        for _ in range(rounds):
            before = steps
            for axis, along in enumerate(self._along):
                there = np.minimum.accumulate(steps - along, axis=axis) + along
                back = np.flip(np.minimum.accumulate(np.flip(steps + along, axis), axis=axis), axis) - along
                steps = np.minimum(steps, np.minimum(there, back))
            if np.abs(steps - before).max() < 1e-6:
                self.steps = steps
                return True
        self.steps = steps
        return False


def _wider(cells: np.ndarray) -> np.ndarray:
    """With the eight around each."""
    padded, (n, m) = np.pad(cells, 1), cells.shape
    return np.asarray(np.logical_or.reduce([
        padded[1 + i : n + 1 + i, 1 + j : m + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)
    ]))
