"""One format for every distance measurement, and the conversions into it.

Fusion sees only ``RangeReading``. A new kind of sensor needs a function here
(or in its own adapter) and nothing else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount, blind_metres

_NOTHING = np.empty(0)
_NO_POINTS = np.empty((0, 3))

# Metres below the height band in which a camera's points may still belong to an
# obstacle that just reaches into it: two picture rows apart at 2 m.
_GRAZE = 0.05


@dataclass(frozen=True)
class RangeReading:
    """What one sensor measured at one moment, in the vehicle frame."""

    sensor: str
    t: float
    points: np.ndarray
    """(N, 3) metres: surfaces at a height that is in the way."""
    passed: np.ndarray
    """(N, 3) metres: surfaces that are not in the way (floor, ceiling). They
    show that the path is free as far as they are, and no further."""
    origin: tuple[float, float]
    """x and y of the sensor: every measurement also shows the line from here."""
    open_bearings: np.ndarray
    """Radians, seen from ``origin``: rays that met nothing within ``max_range``."""
    unsure_bearings: np.ndarray
    """Radians, seen from ``origin``: directions the sensor looked in but could not measure, often
    because something is too close. Never evidence that the way is clear."""
    relative_error: float
    """Expected error as a share of the distance; 0.2 means 20 %."""
    min_points: int
    """This many points must be as near as a distance before it counts."""
    valid_for: float
    """Seconds until the reading is too old to use."""
    max_range: float
    """Metres the sensor can see. An open ray proves nothing beyond this."""
    blind_within: float = 0.0
    """Metres from ``origin`` within which something at a height that is in the
    way could be outside its view."""
    axis: float | None = None
    """Radians: where a camera looks. ``blind_within`` is then measured along
    this direction, as the edges of a picture are straight; else, all round."""
    grazed: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    """(N, 3) metres: surfaces just below the height that is in the way. Not an
    obstacle, but no reason either to forget the one they may be part of."""
    failed_bearings: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Radians, seen from ``origin``: every ray that could not measure, single
    ones too. ``unsure_bearings`` are those that matter by themselves."""
    height: float | None = None
    """Metres above the ground of a flat, level scan that may tell where nobody is.
    ``None``: it may not."""
    single_rays: bool = False
    """Every bearing is one ray of a flat scan, so that a failed one lies between the
    measured ones beside it. Not so in a picture: there a dark thing fails in the
    same direction in which the wall above it is measured."""


def from_depth_map(
    sensor: str,
    t: float,
    depth: np.ndarray,
    view: CameraView,
    mount: Mount,
    band: HeightBand,
    *,
    valid_for: float = config.SPATIAL_CAMERA_VALID_SECONDS,
) -> RangeReading:
    """A camera's depth image in metres. NaN, zero and negative pixels are unknown."""
    good = np.isfinite(depth) & (depth > 0)
    points = mount.to_vehicle(view.to_points(np.where(good, depth, 1.0)))
    unsure = _bearings(points[~good.ravel()] - np.array([mount.x, mount.y, 0.0]))
    points = points[good.ravel()]
    inside = band.contains(points[:, 2])
    grazed = ~inside & (points[:, 2] >= band.low - _GRAZE) & (points[:, 2] < band.low)
    return RangeReading(
        sensor, t, points[inside], points[~inside & ~grazed], (mount.x, mount.y), _NOTHING, unsure, config.SPATIAL_CAMERA_ERROR,
        max(1, round(depth.size * config.SPATIAL_CAMERA_SUPPORT)), valid_for,
        config.SPATIAL_MAX_RANGE_METRES,
        view.blind_metres(mount, band, depth.shape[0] / depth.shape[1]),
        math.radians(mount.yaw_deg), points[grazed], unsure,
    )


def from_point_cloud(
    sensor: str, t: float, points: np.ndarray, mount: Mount, band: HeightBand,
    *, down_deg: float | None = None, up_deg: float | None = None,
) -> RangeReading:
    """A 3D lidar or depth camera: (N, 3) points in the sensor's x-forward frame.

    ``down_deg`` and ``up_deg`` say how far below and above the horizontal it
    looks. Without them it still finds obstacles, but vouches for no free space.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = mount.to_vehicle(points[np.isfinite(points).all(axis=1)])
    inside = band.contains(points[:, 2])
    blind = math.inf
    if down_deg is not None and up_deg is not None:
        blind = max(
            blind_metres(mount.z - band.low, down_deg), blind_metres(band.high - mount.z, up_deg)
        )
    return RangeReading(
        sensor, t, points[inside], points[~inside], (mount.x, mount.y), _NOTHING, _NOTHING, config.SPATIAL_LIDAR_ERROR, 5,
        config.SPATIAL_RANGE_VALID_SECONDS, config.SPATIAL_MAX_RANGE_METRES, blind,
    )


def from_lidar_scan(
    sensor: str, t: float, angles: np.ndarray, ranges: np.ndarray, mount: Mount,
    *, max_range: float, open_is_sure: bool = False,
) -> RangeReading:
    """A flat scan: angles in radians (positive left) and ranges in metres.
    ``max_range`` is how far the scanner reliably sees dark surfaces, which is
    less than the figure on the box.

    Infinity means the ray met nothing. Zero, negative and NaN mean the sensor
    could not tell (often: too close), which is not the same thing as clear.
    Narrow gaps between measured rays are left out: real scans are full of them.

    ``open_is_sure``: this scanner says NaN or 0, and never infinity, when something
    dark gave no echo. Only then is it used to tell where nobody is.

    The height band is not applied: a flat scanner is mounted at the height it
    is meant to watch.
    """
    angles, ranges = np.asarray(angles, dtype=float), np.asarray(ranges, dtype=float)
    fit = open_is_sure and max(abs(mount.pitch_deg), abs(mount.roll_deg)) <= 1.0 and mount.z > 0.0
    hit = np.isfinite(ranges) & (ranges > 0)
    open_ray = np.isposinf(ranges)
    return RangeReading(
        sensor, t, mount.to_vehicle(_rays(angles[hit], ranges[hit])), _NO_POINTS,
        (mount.x, mount.y),
        _ray_bearings(angles[open_ray], mount),
        _ray_bearings(angles[_wide_failures(angles, hit | open_ray)], mount), config.SPATIAL_LIDAR_ERROR, 2,
        config.SPATIAL_RANGE_VALID_SECONDS, max_range,
        failed_bearings=_ray_bearings(angles[~hit & ~open_ray], mount),
        single_rays=True, height=mount.z if fit else None,
    )


def from_distance(
    sensor: str, t: float, distance: float | None, mount: Mount, *, max_range: float,
    beam_deg: float = 20.0,
) -> RangeReading:
    """One ultrasonic, infrared or radar distance. ``None`` or infinity: nothing
    in range. Zero, negative (minus infinity too) and NaN: could not tell.

    Something in the beam could be anywhere across it, so the whole width counts.
    """
    half = math.radians(beam_deg) / 2.0
    angles = np.linspace(-half, half, max(3, math.ceil(beam_deg) + 1))
    points, open_rays, unsure = _NO_POINTS, _NOTHING, _NOTHING
    if distance is None or distance == math.inf:
        open_rays = _ray_bearings(angles, mount)
    elif distance > 0:  # False for NaN too
        points = mount.to_vehicle(_rays(angles, np.full(len(angles), distance)))
    else:
        unsure = _ray_bearings(angles, mount)
    return RangeReading(
        sensor, t, points, _NO_POINTS, (mount.x, mount.y), open_rays, unsure, config.SPATIAL_DISTANCE_SENSOR_ERROR, 1,
        config.SPATIAL_RANGE_VALID_SECONDS, max_range, failed_bearings=unsure,
    )


def _wide_failures(angles: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Failed rays, except where the measured rays on both sides are at most
    ``SPATIAL_FAILED_GAP_DEG`` apart, as seen from the sensor."""
    if measured.all() or not measured.any():
        return ~measured
    order = np.argsort(angles % (2.0 * math.pi))
    turn = angles[order] % (2.0 * math.pi)
    good = turn[measured[order]]
    after = np.searchsorted(good, turn) % len(good)
    gap = (good[after] - good[after - 1]) % (2.0 * math.pi)
    # With one measured ray in all, the gap is the whole turn, not zero.
    gap = np.where(gap == 0.0, 2.0 * math.pi, gap)
    wide = np.empty(len(angles), dtype=bool)
    wide[order] = gap > math.radians(config.SPATIAL_FAILED_GAP_DEG) + 1e-9
    return np.asarray(~measured & wide)


def _rays(angles: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.cos(angles) * ranges, np.sin(angles) * ranges, np.zeros(len(ranges))], axis=1
    )


def _ray_bearings(angles: np.ndarray, mount: Mount) -> np.ndarray:
    """Vehicle-frame directions in which rays point."""
    ends = mount.to_vehicle(_rays(angles, np.ones(len(angles))))
    return _bearings(ends - np.array([mount.x, mount.y, 0.0]))


def _bearings(points: np.ndarray) -> np.ndarray:
    return np.asarray(np.arctan2(points[:, 1], points[:, 0]))
