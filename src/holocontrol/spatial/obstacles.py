"""Fuses readings from any sensors into eight directions around the vehicle.

Rules (the design document gives the reasons):

1. A direction no working sensor covers is ``unknown``, never ``clear``.
2. The nearest warning wins, after subtracting each sensor's expected error.
3. Old readings expire.
4. ``near`` is reported at once and withdrawn slowly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.spatial.readings import RangeReading

#: Counter-clockwise from straight ahead, 45 degrees each.
SECTOR_NAMES = (
    "ahead", "ahead-left", "left", "behind-left",
    "behind", "behind-right", "right", "ahead-right",
)

UNKNOWN = "unknown"
CLEAR = "clear"
OBSTACLE = "obstacle"
NEAR = "near"

# Coverage is counted in 5-degree slices, nine to a sector.
_SLICES = 9
_SLICE_DEG = 45.0 / _SLICES


@dataclass(frozen=True)
class SectorState:
    name: str
    state: str
    """``unknown``, ``clear`` (seen, nothing in range), ``obstacle`` or ``near``."""
    distance: float | None = None
    """Metres to the nearest obstacle, as measured (error not subtracted)."""
    sensor: str | None = None
    """Which sensor that distance came from."""


@dataclass(frozen=True)
class ObstacleEvent:
    kind: str
    """``near``, ``cleared``, or ``lost`` (was near, no longer visible)."""
    sector: str
    t: float
    distance: float | None = None
    sensor: str | None = None


@dataclass(frozen=True)
class ObstacleSnapshot:
    sectors: tuple[SectorState, ...] = tuple(SectorState(n, UNKNOWN) for n in SECTOR_NAMES)
    events: tuple[ObstacleEvent, ...] = ()
    """New since the previous ``evaluate``."""


@dataclass(frozen=True)
class _Scan:
    """One reading reduced to what the sectors need."""

    reading: RangeReading
    nearest: np.ndarray
    """(8,) metres; infinity where nothing is in range."""
    covered: np.ndarray
    """(8, slices) bool."""


class ObstacleMap:
    def __init__(self, near_metres: float = config.SPATIAL_NEAR_METRES) -> None:
        self._near = near_metres
        self._scans: dict[str, _Scan] = {}
        self._is_near = [False] * len(SECTOR_NAMES)
        self._far_since: list[float | None] = [None] * len(SECTOR_NAMES)

    def add(self, reading: RangeReading) -> None:
        """Take a reading; it replaces the same sensor's previous one."""
        self._scans[reading.sensor] = _scan(reading)

    def remove(self, sensor: str) -> None:
        self._scans.pop(sensor, None)

    def evaluate(self, t: float) -> ObstacleSnapshot:
        """The picture at time ``t``, from the readings still valid then."""
        scans = [
            s for s in self._scans.values()
            # A negative age means the source's clock restarted.
            if -1e-6 <= t - s.reading.t <= s.reading.valid_for
        ]
        sectors, events = [], []
        for i in range(len(SECTOR_NAMES)):
            sector, event = self._sector(i, scans, t)
            sectors.append(sector)
            if event is not None:
                events.append(event)
        return ObstacleSnapshot(tuple(sectors), tuple(events))

    def _sector(
        self, i: int, scans: list[_Scan], t: float
    ) -> tuple[SectorState, ObstacleEvent | None]:
        name = SECTOR_NAMES[i]
        hits = [
            (float(s.nearest[i]) * (1.0 - s.reading.relative_error), s)
            for s in scans
            if np.isfinite(s.nearest[i])
        ]
        if hits:
            bound, scan = min(hits, key=lambda hit: hit[0])
            sensor, distance = scan.reading.sensor, float(scan.nearest[i])
            state = OBSTACLE
        else:
            bound, sensor, distance = float("inf"), None, None
            covered = np.any([s.covered[i] for s in scans], axis=0) if scans else np.zeros(1)
            state = CLEAR if covered.mean() >= config.SPATIAL_CLEAR_COVERAGE else UNKNOWN

        was_near = self._is_near[i]
        if state == UNKNOWN:
            self._is_near[i], self._far_since[i] = False, None
            event = ObstacleEvent("lost", name, t) if was_near else None
            return SectorState(name, UNKNOWN), event
        if bound < self._near:
            self._is_near[i], self._far_since[i] = True, None
            event = None if was_near else ObstacleEvent("near", name, t, distance, sensor)
            return SectorState(name, NEAR, distance, sensor), event
        if was_near and not self._has_cleared(i, bound, t):
            return SectorState(name, NEAR, distance, sensor), None
        self._is_near[i], self._far_since[i] = False, None
        event = ObstacleEvent("cleared", name, t, distance, sensor) if was_near else None
        return SectorState(name, state, distance, sensor), event

    def _has_cleared(self, i: int, bound: float, t: float) -> bool:
        if bound < self._near * config.SPATIAL_CLEAR_FACTOR:
            self._far_since[i] = None
            return False
        since = self._far_since[i]
        if since is None or t < since:
            self._far_since[i] = since = t
        return t - since >= config.SPATIAL_CLEAR_SECONDS


def _scan(reading: RangeReading) -> _Scan:
    points = reading.points
    distance = np.hypot(points[:, 0], points[:, 1])
    slices = _slice_of(np.arctan2(points[:, 1], points[:, 0]))
    counts = np.bincount(slices, minlength=len(SECTOR_NAMES) * _SLICES) + np.bincount(
        _slice_of(reading.seen_bearings), minlength=len(SECTOR_NAMES) * _SLICES
    )
    in_range = distance <= config.SPATIAL_MAX_RANGE_METRES
    nearest = np.full(len(SECTOR_NAMES), np.inf)
    for i in range(len(SECTOR_NAMES)):
        here = distance[in_range & (slices // _SLICES == i)]
        if len(here) >= reading.min_points:
            nearest[i] = np.partition(here, reading.min_points - 1)[reading.min_points - 1]
    return _Scan(reading, nearest, (counts > 0).reshape(len(SECTOR_NAMES), _SLICES))


def _slice_of(bearings: np.ndarray) -> np.ndarray:
    from_first_edge = (np.degrees(bearings) + 22.5) % 360.0
    return np.minimum(
        (from_first_edge / _SLICE_DEG).astype(int), len(SECTOR_NAMES) * _SLICES - 1
    )
