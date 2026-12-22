"""What has been seen around the vehicle, remembered while it moves.

A square of cells that stays put in the world and follows the vehicle in whole
steps. Free space is only as good as its age. An obstacle stays until the same
cell is seen free, so one that slips out of a sensor's view is not forgotten.
"""

from __future__ import annotations

import math

import numpy as np

from holocontrol import config
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.commands import Odometry

CELL = config.VEHICLE_GRID_CELL_METRES


class LocalGrid:
    def __init__(self, size_metres: float = config.VEHICLE_GRID_SIZE_METRES) -> None:
        self.cells = max(8, round(size_metres / CELL))
        self.free_at = np.full((self.cells, self.cells), -np.inf)
        """When each cell was last seen free; index [ix, iy]."""
        self.occupied = np.zeros((self.cells, self.cells), dtype=bool)
        self.corner = np.zeros(2, dtype=int)
        """World cell number of index [0, 0]."""
        self._centred = False

    def follow(self, x: float, y: float) -> None:
        """Keep the vehicle near the middle; what scrolls out is forgotten."""
        wanted = np.floor(np.array([x, y]) / CELL).astype(int) - self.cells // 2
        step = wanted - self.corner
        if self._centred and np.abs(step).max() <= self.cells // 8:
            return
        self._centred = True
        self.corner = wanted
        self.free_at = _shifted(self.free_at, step, -np.inf)
        self.occupied = _shifted(self.occupied, step, False)

    def add(self, reading: RangeReading, at: Odometry) -> None:
        """Take a reading made when the vehicle was at ``at``."""
        cos, sin = math.cos(at.yaw), math.sin(at.yaw)
        ox, oy = reading.origin
        eye = np.array([at.x + cos * ox - sin * oy, at.y + sin * ox + cos * oy])
        clear_to = _clear_distance(reading)

        axis = (np.arange(self.cells) + 0.5) * CELL
        dx = axis[:, None] + self.corner[0] * CELL - eye[0]
        dy = axis[None, :] + self.corner[1] * CELL - eye[1]
        distance = np.hypot(dx, dy)
        degree = np.round(np.degrees(np.arctan2(dy, dx) - at.yaw)).astype(int) % 360
        # Half a cell's diagonal short, so that no part of the cell is unseen.
        free = distance + CELL * 0.71 < clear_to[degree]
        self.free_at[free] = np.maximum(self.free_at[free], reading.t)
        self.occupied[free] = False

        points = reading.points[:, :2]
        ix, iy, inside = self.index(
            at.x + cos * points[:, 0] - sin * points[:, 1],
            at.y + sin * points[:, 0] + cos * points[:, 1],
        )
        self.occupied[ix[inside], iy[inside]] = True

    def index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell numbers of world points, and which of them lie in the grid."""
        ix = np.floor(np.asarray(x) / CELL).astype(int) - self.corner[0]
        iy = np.floor(np.asarray(y) / CELL).astype(int) - self.corner[1]
        return ix, iy, (ix >= 0) & (iy >= 0) & (ix < self.cells) & (iy < self.cells)

    def look(self, x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """For world points: occupied, and not known to be free at time ``t``."""
        ix, iy, inside = self.index(x, y)
        occupied = np.zeros(ix.shape, dtype=bool)
        unknown = np.ones(ix.shape, dtype=bool)
        occupied[inside] = self.occupied[ix[inside], iy[inside]]
        age = t - self.free_at[ix[inside], iy[inside]]
        unknown[inside] = ~((age >= -1e-6) & (age <= config.VEHICLE_FREE_VALID_SECONDS))
        return occupied, unknown


def _shifted(cells: np.ndarray, step: np.ndarray, empty: float | bool) -> np.ndarray:
    """The same cells after the grid's corner moved by ``step``."""
    out = np.full_like(cells, empty)
    n = len(cells)
    if np.abs(step).max() >= n:
        return out
    (sx, sy) = (int(step[0]), int(step[1]))
    out[max(0, -sx) : n - max(0, sx), max(0, -sy) : n - max(0, sy)] = cells[
        max(0, sx) : n - max(0, -sx), max(0, sy) : n - max(0, -sy)
    ]
    return out


def _clear_distance(reading: RangeReading) -> np.ndarray:
    """(360,) metres seen to be free from the sensor in each whole degree."""
    ox, oy = reading.origin
    solid = np.full(360, np.inf)
    degree, distance = _polar(reading.points, ox, oy)
    np.minimum.at(solid, degree, distance * (1.0 - reading.relative_error))
    reach = np.zeros(360)
    degree, distance = _polar(reading.passed, ox, oy)
    np.maximum.at(reach, degree, distance * (1.0 - reading.relative_error))
    reach[_whole(reading.open_bearings)] = reading.max_range
    clear = np.where(np.isfinite(solid), solid, reach)

    # Between measured degrees that are close together, as far as the nearer one.
    looked = np.flatnonzero(np.isfinite(solid) | (reach > 0))
    if len(looked) > 1:
        everywhere = np.arange(360)
        after = np.searchsorted(looked, everywhere) % len(looked)
        left, right = looked[after - 1], looked[after]
        gap = (right - left) % 360
        fill = (clear == 0) & (gap <= config.SPATIAL_FAILED_GAP_DEG)
        clear[fill] = np.minimum(clear[left], clear[right])[fill]
    clear[_whole(reading.unsure_bearings)] = 0.0
    return clear


def _polar(points: np.ndarray, ox: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = points[:, 0] - ox, points[:, 1] - oy
    return _whole(np.arctan2(dy, dx)), np.hypot(dx, dy)


def _whole(bearings: np.ndarray) -> np.ndarray:
    return np.round(np.degrees(bearings)).astype(int) % 360
