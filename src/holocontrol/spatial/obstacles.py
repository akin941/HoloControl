"""Fuses readings from any sensors into eight directions around the vehicle.

Rules (the design document gives the reasons):

1. ``clear`` has to be earned: nearly all of the direction must be seen to be
   free, all the way from the vehicle's edge to beyond the near distance.
   Anything less is ``unknown``: no sensor there, rays that failed, or a few near
   points too weak to call an obstacle. The last two also replace a further
   obstacle by ``unknown``, because its distance would promise free space.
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

    def distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Metres from the outline to each point; 0 inside it."""
        return np.asarray(
            np.hypot(
                np.maximum(np.abs(x) - self.length / 2.0, 0.0),
                np.maximum(np.abs(y) - self.width / 2.0, 0.0),
            )
        )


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
    """(8, slices) bool: seen free from the vehicle's edge past near."""
    unsure: np.ndarray
    """(8, slices) bool: looked at, but could not be measured."""
    doubtful: np.ndarray
    """(8,) bool: something near is there, too weak to call an obstacle."""

    def sees(self, i: int) -> bool:
        """Whether this scan can judge direction ``i`` and so withdraw a warning."""
        return not _failed(i, [self]) and bool(
            np.isfinite(self.nearest[i]) or self.free[i].any() or self.doubtful[i]
        )


def _failed(i: int, scans: list[Scan]) -> bool:
    """Whether too much of direction ``i`` was looked at but not measured."""
    unsure = np.any([s.unsure[i] for s in scans], axis=0)
    return bool(unsure.mean() > 1.0 - config.SPATIAL_CLEAR_COVERAGE)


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
        doubtful = any(s.doubtful[i] for s in scans)
        if was_near and doubtful and not silent:
            # The last few points of something that was near: still near.
            self._far_since[i] = None
            return SectorState(name, NEAR), None
        if (
            silent or doubtful or not scans or _failed(i, scans)
            or not (hits or _is_free(i, scans))
        ):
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

    def _has_cleared(self, i: int, bound: float, t: float) -> bool:
        if bound < self._near * config.SPATIAL_CLEAR_FACTOR:
            self._far_since[i] = None
            return False
        since = self._far_since[i]
        if since is None or t < since:
            self._far_since[i] = since = t
        return t - since >= config.SPATIAL_CLEAR_SECONDS


def _is_free(i: int, scans: list[Scan]) -> bool:
    free = np.any([s.free[i] for s in scans], axis=0)
    unsure = np.any([s.unsure[i] for s in scans], axis=0)
    return bool((free & ~unsure).mean() >= config.SPATIAL_CLEAR_COVERAGE)


def _reduce(reading: RangeReading, free_beyond: float, footprint: Footprint) -> Scan:
    sectors = len(SECTOR_NAMES)
    x, y = reading.points[:, 0], reading.points[:, 1]
    distance = footprint.distance(x, y)
    where = _slice_of(np.arctan2(y, x)) // _SLICES
    in_range = distance <= config.SPATIAL_MAX_RANGE_METRES
    enough = reading.min_points
    weak = max(1, enough // config.SPATIAL_WEAK_SUPPORT_DIVISOR)

    nearest = np.full(sectors, np.inf)
    doubtful = np.zeros(sectors, dtype=bool)
    for i in range(sectors):
        here = np.sort(distance[in_range & (where == i)])
        if len(here) >= enough:
            nearest[i] = here[enough - 1]
        if len(here) >= weak:
            doubtful[i] = here[weak - 1] < min(
                free_beyond, nearest[i] * config.SPATIAL_WEAK_DISTANCE_SHARE
            )
    free, unsure = _visibility(reading, free_beyond, footprint)
    return Scan(
        reading.sensor, reading.t, reading.relative_error, reading.valid_for,
        nearest, free, unsure, doubtful,
    )


# The way from the vehicle's edge to ``free_beyond`` is cut into this many rings.
_RINGS = 8


def _visibility(
    reading: RangeReading, free_beyond: float, footprint: Footprint
) -> tuple[np.ndarray, np.ndarray]:
    """Which slices were seen along their whole length, and which not measured.

    A measurement shows the line between the sensor and what it met. A slice is
    free only if such lines cross every one of its rings, so a sensor on one
    corner of a long vehicle cannot vouch for the middle of its side.
    """
    origin = np.array(reading.origin)
    ends = np.concatenate([reading.points[:, :2], reading.passed[:, :2]]) - origin
    bearings = np.concatenate([np.arctan2(ends[:, 1], ends[:, 0]), reading.open_bearings])
    reaches = np.concatenate(
        [np.hypot(ends[:, 0], ends[:, 1]), np.full(len(reading.open_bearings), np.inf)]
    )
    # One line per degree is enough, and keeps a camera's thousands of pixels
    # cheap: the furthest one in each degree.
    degree = np.round(np.degrees(bearings)).astype(int) % 360
    reach = np.zeros(360)
    np.maximum.at(reach, degree, reaches)
    seen = _crossed(origin, np.radians(np.arange(360)), reach, free_beyond, footprint)

    # Rings nearer than the sensor itself, for one mounted just outside the
    # outline. The rig file refuses more than half a metre of that.
    start = float(footprint.distance(origin[:1], origin[1:])[0])
    first = 0 if start == 0.0 else int(start / free_beyond * _RINGS) + 1
    free = seen[:, first:].all(axis=1) if first < _RINGS else np.zeros(len(seen), dtype=bool)

    failed = reading.unsure_bearings
    unsure = _crossed(
        origin, failed, np.full(len(failed), np.inf), free_beyond, footprint
    )[:, first:].any(axis=1)
    shape = (len(SECTOR_NAMES), _SLICES)
    return free.reshape(shape), unsure.reshape(shape)


def _crossed(
    origin: np.ndarray, bearings: np.ndarray, reach: np.ndarray, free_beyond: float,
    footprint: Footprint,
) -> np.ndarray:
    """(slices, rings) bool: the cells that lines from ``origin`` pass through."""
    longest = free_beyond + 2.0 * float(np.hypot(footprint.length, footprint.width) + np.hypot(*origin))
    steps = np.arange(0.5, np.ceil(longest / free_beyond * _RINGS * 2.0)) * free_beyond / _RINGS / 2.0
    line, step = np.nonzero(steps[None, :] <= reach[:, None])
    x = origin[0] + np.cos(bearings[line]) * steps[step]
    y = origin[1] + np.sin(bearings[line]) * steps[step]
    distance = footprint.distance(x, y)
    keep = (distance > 0.0) & (distance < free_beyond)
    ring = (distance[keep] / free_beyond * _RINGS).astype(int)
    cells = np.zeros((len(SECTOR_NAMES) * _SLICES, _RINGS), dtype=bool)
    cells[_slice_of(np.arctan2(y[keep], x[keep])), ring] = True
    return cells


def _slice_of(bearings: np.ndarray) -> np.ndarray:
    from_first_edge = (np.degrees(bearings) + 22.5) % 360.0
    return np.minimum(
        (from_first_edge / _SLICE_DEG).astype(int), len(SECTOR_NAMES) * _SLICES - 1
    )
