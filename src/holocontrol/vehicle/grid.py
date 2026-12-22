"""What has been seen around the vehicle, remembered while it moves.

A square of cells that stays put in the world and follows the vehicle in whole
steps. Every sensor has a layer of its own:

- An obstacle stays until *the sensor that saw it* sees the same cell free in a
  newer reading. Another one may be unable to see it: a flat lidar looks over a
  low box, and light passes through glass that sound does not.
- Free space expires, and does not outlive the sensor that vouched for it.
- A place is free if some living sensor saw it free and none remembers anything
  there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from holocontrol import config
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.commands import Odometry
from holocontrol.vehicle.movers import Mover, MoverTracker

CELL = config.VEHICLE_GRID_CELL_METRES

# Directions are kept in quarters of a degree.
_BINS = 1440
_BIN = 2.0 * math.pi / _BINS


@dataclass
class _Layer:
    """One sensor's view."""

    free_at: np.ndarray
    occupied: np.ndarray
    newest: float = -math.inf
    """Time of the newest reading taken."""
    measured_at: float = -math.inf
    """Time of the newest one that measured anything at all."""
    valid_for: float = 0.0
    movers: MoverTracker = field(default_factory=MoverTracker)
    failing: np.ndarray = field(default_factory=lambda: np.zeros(_BINS, dtype=int))
    """For each direction in the world: readings in a row whose rays failed."""


@dataclass
class LocalGrid:
    size_metres: float = config.VEHICLE_GRID_SIZE_METRES
    corner: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=int))
    """World cell number of index [0, 0]."""

    def __post_init__(self) -> None:
        self.cells = max(8, round(self.size_metres / CELL))
        self._layers: dict[str, _Layer] = {}
        self._centred = False
        self.free_at = np.full((self.cells, self.cells), -np.inf)
        """When each cell was last seen free, by sensors alive at the last
        ``refresh``; index [ix, iy]."""
        self.occupied = np.zeros((self.cells, self.cells), dtype=bool)

    # -- taking in ---------------------------------------------------------

    def follow(self, x: float, y: float) -> None:
        """Keep the vehicle near the middle; what scrolls out is forgotten."""
        wanted = np.floor(np.array([x, y]) / CELL).astype(int) - self.cells // 2
        step = wanted - self.corner
        if self._centred and np.abs(step).max() <= self.cells // 8:
            return
        self._centred = True
        self.corner = wanted
        for layer in self._layers.values():
            layer.free_at = _shifted(layer.free_at, step, -np.inf)
            layer.occupied = _shifted(layer.occupied, step, False)
        self.free_at = _shifted(self.free_at, step, -np.inf)
        self.occupied = _shifted(self.occupied, step, False)

    def layer(self, sensor: str) -> _Layer:
        if sensor not in self._layers:
            self._layers[sensor] = _Layer(
                np.full((self.cells, self.cells), -np.inf),
                np.zeros((self.cells, self.cells), dtype=bool),
            )
        return self._layers[sensor]

    def add(self, reading: RangeReading, at: Odometry) -> None:
        """Take a reading made when the vehicle was at ``at``."""
        layer = self.layer(reading.sensor)
        if reading.t < layer.newest:
            return  # late: this sensor has looked again since
        # A second part of the same scan adds what it found, but must not take
        # back what the first part marked.
        same_scan = reading.t == layer.newest
        layer.newest, layer.valid_for = reading.t, reading.valid_for
        if len(reading.points) or len(reading.passed) or len(reading.open_bearings):
            layer.measured_at = reading.t

        cos, sin = math.cos(at.yaw), math.sin(at.yaw)
        ox, oy = reading.origin
        eye = np.array([at.x + cos * ox - sin * oy, at.y + sin * ox + cos * oy])
        axis = (np.arange(self.cells) + 0.5) * CELL
        dx = axis[:, None] + self.corner[0] * CELL - eye[0]
        dy = axis[None, :] + self.corner[1] * CELL - eye[1]
        distance = np.hypot(dx, dy)
        towards = _bins(np.arctan2(dy, dx) - at.yaw)
        # The whole cell has to be seen: every direction it covers, and to its
        # far corner. A close cell covers many rays, and a post may be in any.
        half = CELL * 0.71
        covers = np.ceil(np.arcsin(np.minimum(1.0, half / np.maximum(distance, half))) / _BIN)
        clear, through = _views(reading)
        along = distance
        if reading.axis is not None and reading.blind_within > 0.0:
            along = distance * np.cos(towards * _BIN - reading.axis)
        in_view = along >= reading.blind_within
        shortest = _shortest_within(clear, towards, covers.astype(int))
        free = (distance + half < shortest) & in_view
        # To take back its own mark it is enough that a ray of this sensor now
        # passes through the cell: if the thing is still there, the reading
        # marks it again below.
        longest = -_shortest_within(-through, towards, covers.astype(int))
        gone = (distance + half < longest) & in_view
        blinded = np.zeros(_BINS, dtype=bool)
        blinded[_bins(reading.unsure_bearings)] = True
        lost = _spread(blinded, 4) | self._failing_again(layer, reading, at, clear > 0.0)
        lost_cells = -_shortest_within(-lost.astype(float), towards, covers.astype(int)) > 0
        layer.free_at[lost_cells] = -np.inf
        free &= ~lost_cells
        layer.free_at[free] = reading.t
        if not same_scan:
            layer.occupied[gone] = False

        x, y = reading.points[:, 0], reading.points[:, 1]
        solid = np.hypot(x - ox, y - oy) < reading.max_range
        x, y = x[solid], y[solid]
        ix, iy, inside = self.index(at.x + cos * x - sin * y, at.y + sin * x + cos * y)
        ix, iy = ix[inside], iy[inside]
        layer.occupied[ix, iy] = True
        layer.movers.update(
            np.stack([ix, iy], axis=1) + self.corner, reading.t - layer.free_at[ix, iy], reading.t
        )

    def movers(self, t: float) -> list[Mover]:
        """Everything any living sensor sees moving."""
        return [
            mover for layer in self._layers.values() if self._is_alive(layer, t)
            for mover in layer.movers.moving(t)
        ]

    @staticmethod
    def _is_alive(layer: _Layer, t: float) -> bool:
        patience = min(layer.valid_for, config.VEHICLE_SENSOR_SILENT_SECONDS)
        return -1e-6 <= t - layer.measured_at <= patience

    @staticmethod
    def _failing_again(
        layer: _Layer, reading: RangeReading, at: Odometry, measured: np.ndarray
    ) -> np.ndarray:
        """Directions from the sensor whose rays have failed several times running."""
        turn = round(at.yaw / _BIN)
        failed = np.zeros(_BINS, dtype=bool)
        failed[_bins(reading.failed_bearings)] = True
        # Counted by direction in the world, so that turning does not matter, and
        # allowing for some drift as the vehicle drives past.
        drift = round(math.radians(config.VEHICLE_FAILED_DRIFT_DEG) / _BIN)
        before = -_shortest_within(-layer.failing, np.arange(_BINS), np.full(_BINS, drift))
        now = np.roll(_spread(failed, 2), turn)
        # Only where this reading measured something is the count over: scanners
        # that send a turn in pieces look elsewhere in between.
        layer.failing[np.roll(measured, turn) & ~now] = 0
        layer.failing[now] = before[now] + 1
        return np.roll(layer.failing >= config.VEHICLE_FAILED_IN_A_ROW, -turn)

    def refresh(self, t: float) -> bool:
        """Combine the layers as of time ``t``; whether any sensor is alive."""
        self.free_at = np.full((self.cells, self.cells), -np.inf)
        self.occupied = np.zeros((self.cells, self.cells), dtype=bool)
        alive = False
        for layer in self._layers.values():
            self.occupied |= layer.occupied
            if self._is_alive(layer, t):
                alive = True
                np.maximum(self.free_at, layer.free_at, out=self.free_at)
        return alive

    # -- looking up --------------------------------------------------------

    def index(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cell numbers of world points, and which of them lie in the grid."""
        ix = np.floor(np.asarray(x) / CELL).astype(int) - self.corner[0]
        iy = np.floor(np.asarray(y) / CELL).astype(int) - self.corner[1]
        return ix, iy, (ix >= 0) & (iy >= 0) & (ix < self.cells) & (iy < self.cells)

    def look(self, x: np.ndarray, y: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
        """For world points, as of the last ``refresh``: whether something is
        there, and seconds since it was seen free (infinity: not known)."""
        ix, iy, inside = self.index(x, y)
        occupied = np.zeros(ix.shape, dtype=bool)
        age = np.full(ix.shape, np.inf)
        occupied[inside] = self.occupied[ix[inside], iy[inside]]
        age[inside] = t - self.free_at[ix[inside], iy[inside]]
        age[age < -1e-6] = np.inf  # the clock was set back
        return occupied, age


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


def _views(reading: RangeReading) -> tuple[np.ndarray, np.ndarray]:
    """Two (_BINS,) arrays of metres from the sensor in each direction: how far
    everything was seen to be free, and how far single rays reached.

    Between two rays, only as far as the gap between them is narrower than a
    cell: beyond that a post could stand there unseen. A failed ray vouches for
    nothing, however alone it is; the cells keep what earlier readings showed.
    """
    ox, oy = reading.origin
    sure = 1.0 - reading.relative_error
    solid = np.full(_BINS, np.inf)
    reach = np.zeros(_BINS)
    towards, distance = _polar(reading.points, ox, oy)
    near = distance < reading.max_range
    np.minimum.at(solid, towards[near], distance[near] * sure)
    grazed_towards, grazed = _polar(reading.grazed, ox, oy)
    np.minimum.at(solid, grazed_towards, grazed * sure)
    np.maximum.at(reach, towards[~near], reading.max_range)
    towards, distance = _polar(reading.passed, ox, oy)
    np.maximum.at(reach, towards, np.minimum(distance, reading.max_range) * sure)
    reach[_bins(reading.open_bearings)] = reading.max_range

    looked = np.flatnonzero(np.isfinite(solid) | (reach > 0))
    if len(looked) < 2:
        return np.zeros(_BINS), np.zeros(_BINS)
    value = np.where(np.isfinite(solid), solid, reach)
    everywhere = np.arange(_BINS)
    after = np.searchsorted(looked, everywhere) % len(looked)
    left, right = looked[after - 1], looked[after]
    gap = ((right - left) % _BINS) * _BIN
    between = np.minimum(np.minimum(value[left], value[right]), CELL / np.maximum(gap, _BIN))
    between[gap > math.radians(config.SPATIAL_FAILED_GAP_DEG) + _BIN] = 0.0
    clear = np.minimum(value, between)
    clear = np.where(np.isfinite(solid) | (reach > 0), clear, between)
    failed = np.zeros(_BINS, dtype=bool)
    failed[_bins(reading.failed_bearings)] = True
    clear[_spread(failed, 2)] = 0.0
    return clear, value


def _shortest_within(clear: np.ndarray, towards: np.ndarray, covers: np.ndarray) -> np.ndarray:
    """The smallest ``clear`` within ``covers`` directions either side of each."""
    # table[k][i] is the smallest of the 2**k values from i on.
    table = [clear]
    while (1 << len(table)) <= _BINS:
        table.append(np.minimum(table[-1], np.roll(table[-1], -(1 << (len(table) - 1)))))
    stacked = np.stack(table)
    width = np.minimum(2 * covers + 1, _BINS)
    level = np.floor(np.log2(width)).astype(int)
    first = (towards - covers) % _BINS
    last = (first + width - (1 << level)) % _BINS
    return np.asarray(np.minimum(stacked[level, first], stacked[level, last]))


def _spread(marked: np.ndarray, by: int) -> np.ndarray:
    """Marks widened by ``by`` directions on both sides."""
    if not marked.any():
        return marked
    return np.asarray(np.any([np.roll(marked, k) for k in range(-by, by + 1)], axis=0))


def _polar(points: np.ndarray, ox: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = points[:, 0] - ox, points[:, 1] - oy
    return _bins(np.arctan2(dy, dx)), np.hypot(dx, dy)


def _bins(bearings: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(bearings) / _BIN).astype(int) % _BINS
