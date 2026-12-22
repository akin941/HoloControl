"""Fuses readings from any sensors into eight directions around the vehicle.

Rules (the design document gives the reasons):

1. ``clear`` has to be earned: nearly all of the direction must be seen to be
   free beyond the near distance. Anything less is ``unknown``: no sensor there,
   rays that failed, or a few near points too weak to call an obstacle.
2. The nearest warning wins, after subtracting each sensor's expected error.
3. Old readings expire.
4. ``near`` is reported at once and withdrawn slowly, and only the sensor that
   saw the obstacle can withdraw it. If that sensor falls silent the direction
   is ``unknown``, whatever the others say: they may be unable to see it.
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
    """``unknown``, ``clear``, ``obstacle`` (further than near) or ``near``."""
    distance: float | None = None
    """Metres from the vehicle's edge to the nearest obstacle, as measured
    (error not subtracted)."""
    sensor: str | None = None
    """Which sensor that distance came from."""


@dataclass(frozen=True)
class ObstacleEvent:
    kind: str
    """``near``, ``cleared``, or ``lost`` (was near, its sensor cannot see it now)."""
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
class Footprint:
    """The vehicle's outline, centred on the origin. Zero: a point."""

    length: float = 0.0
    width: float = 0.0

    def edge(self, bearings: np.ndarray) -> np.ndarray:
        """Metres from the origin to the outline in each direction."""
        with np.errstate(divide="ignore", invalid="ignore"):
            along = self.length / 2.0 / np.abs(np.cos(bearings))
            across = self.width / 2.0 / np.abs(np.sin(bearings))
        return np.asarray(np.fmin(along, across))


@dataclass(frozen=True)
class Scan:
    """One reading reduced to eight directions; cheap to fuse on every frame."""

    sensor: str
    t: float
    relative_error: float
    valid_for: float
    nearest: np.ndarray
    """(8,) metres; infinity where no obstacle was found."""
    free: np.ndarray
    """(8, slices) bool: seen to be free beyond the near distance."""
    doubtful: np.ndarray
    """(8,) bool: something is there, too weak to call an obstacle."""

    def sees(self, i: int) -> bool:
        """Whether this scan says anything definite about direction ``i``."""
        return bool(np.isfinite(self.nearest[i]) or (self.free[i].any() and not self.doubtful[i]))


class ObstacleMap:
    def __init__(
        self,
        near_metres: float = config.SPATIAL_NEAR_METRES,
        footprint: Footprint | None = None,
    ) -> None:
        self._near = near_metres
        self._footprint = footprint or Footprint()
        self._scans: dict[str, Scan] = {}
        self._is_near = [False] * len(SECTOR_NAMES)
        self._near_by: list[set[str]] = [set() for _ in SECTOR_NAMES]
        self._far_since: list[float | None] = [None] * len(SECTOR_NAMES)

    def reduce(self, reading: RangeReading) -> Scan:
        """The slow half of ``add``. Uses no changing state, so any thread may
        call it and hand the result over."""
        return _reduce(reading, self._near * config.SPATIAL_CLEAR_FACTOR, self._footprint)

    def add(self, reading: RangeReading | Scan) -> None:
        """Take a reading; it replaces the same sensor's previous one."""
        scan = reading if isinstance(reading, Scan) else self.reduce(reading)
        self._scans[scan.sensor] = scan

    def remove(self, sensor: str) -> None:
        """Drop a failed sensor's data. What it last saw near stays unknown."""
        self._scans.pop(sensor, None)

    def evaluate(self, t: float) -> ObstacleSnapshot:
        """The picture at time ``t``, from the readings still valid then."""
        scans = [
            s for s in self._scans.values()
            # A negative age means the source's clock restarted.
            if -1e-6 <= t - s.t <= s.valid_for
        ]
        sectors, events = [], []
        for i in range(len(SECTOR_NAMES)):
            sector, event = self._sector(i, scans, t)
            sectors.append(sector)
            if event is not None:
                events.append(event)
        return ObstacleSnapshot(tuple(sectors), tuple(events))

    def _sector(
        self, i: int, scans: list[Scan], t: float
    ) -> tuple[SectorState, ObstacleEvent | None]:
        name, was_near = SECTOR_NAMES[i], self._is_near[i]
        hits = sorted(
            ((float(s.nearest[i]) * (1.0 - s.relative_error), s) for s in scans
             if np.isfinite(s.nearest[i])),
            key=lambda hit: hit[0],
        )
        warning = {s.sensor for bound, s in hits if bound < self._near}
        silent = self._near_by[i] - {s.sensor for s in scans if s.sees(i)}
        if warning:
            nearest = hits[0][1]
            distance = float(nearest.nearest[i])
            self._is_near[i], self._far_since[i] = True, None
            self._near_by[i] = warning | silent
            event = (
                None if was_near else ObstacleEvent("near", name, t, distance, nearest.sensor)
            )
            return SectorState(name, NEAR, distance, nearest.sensor), event
        if silent or not (hits or self._is_free(i, scans)):
            self._is_near[i], self._far_since[i] = False, None
            self._near_by[i] = silent
            return SectorState(name, UNKNOWN), ObstacleEvent("lost", name, t) if was_near else None
        if hits:
            bound, found = hits[0]
            state = SectorState(name, OBSTACLE, float(found.nearest[i]), found.sensor)
        else:
            bound, state = float("inf"), SectorState(name, CLEAR)
        if was_near and not self._has_cleared(i, bound, t):
            return SectorState(name, NEAR, state.distance, state.sensor), None
        self._is_near[i], self._far_since[i] = False, None
        self._near_by[i] = set()
        event = (
            ObstacleEvent("cleared", name, t, state.distance, state.sensor) if was_near else None
        )
        return state, event

    def _is_free(self, i: int, scans: list[Scan]) -> bool:
        if not scans or any(s.doubtful[i] for s in scans):
            return False
        free = np.any([s.free[i] for s in scans], axis=0)
        return bool(free.mean() >= config.SPATIAL_CLEAR_COVERAGE)

    def _has_cleared(self, i: int, bound: float, t: float) -> bool:
        if bound < self._near * config.SPATIAL_CLEAR_FACTOR:
            self._far_since[i] = None
            return False
        since = self._far_since[i]
        if since is None or t < since:
            self._far_since[i] = since = t
        return t - since >= config.SPATIAL_CLEAR_SECONDS


def _reduce(reading: RangeReading, free_beyond: float, footprint: Footprint) -> Scan:
    sectors, slices = len(SECTOR_NAMES), len(SECTOR_NAMES) * _SLICES
    distance, where = _polar(reading.points, footprint)
    passed_distance, passed_where = _polar(reading.passed, footprint)

    in_range = distance <= config.SPATIAL_MAX_RANGE_METRES
    nearest = np.full(sectors, np.inf)
    doubtful = np.zeros(sectors, dtype=bool)
    for i in range(sectors):
        here = distance[in_range & (where // _SLICES == i)]
        if len(here) >= reading.min_points:
            nearest[i] = np.partition(here, reading.min_points - 1)[reading.min_points - 1]
        doubtful[i] = 0 < len(here) < reading.min_points

    # How far each slice was seen: to the furthest surface, or without limit.
    reach = np.zeros(slices)
    np.maximum.at(reach, where, distance)
    np.maximum.at(reach, passed_where, passed_distance)
    reach[_slice_of(reading.open_bearings)] = np.inf
    free = reach > free_beyond
    free[_slice_of(reading.unsure_bearings)] = False
    return Scan(
        reading.sensor, reading.t, reading.relative_error, reading.valid_for,
        nearest, free.reshape(sectors, _SLICES), doubtful,
    )


def _polar(points: np.ndarray, footprint: Footprint) -> tuple[np.ndarray, np.ndarray]:
    """Distance from the vehicle's edge, and slice number, of each point."""
    bearings = np.arctan2(points[:, 1], points[:, 0])
    distance = np.hypot(points[:, 0], points[:, 1]) - footprint.edge(bearings)
    return np.maximum(distance, 0.0), _slice_of(bearings)


def _slice_of(bearings: np.ndarray) -> np.ndarray:
    from_first_edge = (np.degrees(bearings) + 22.5) % 360.0
    return np.minimum(
        (from_first_edge / _SLICE_DEG).astype(int), len(SECTOR_NAMES) * _SLICES - 1
    )
