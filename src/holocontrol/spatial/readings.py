"""One format for every distance measurement, and the conversions into it.

Fusion sees only ``RangeReading``. A new kind of sensor needs a function here
(or in its own adapter) and nothing else.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount

_NO_BEARINGS = np.empty(0)


@dataclass(frozen=True)
class RangeReading:
    """What one sensor measured at one moment, in the vehicle frame."""

    sensor: str
    t: float
    points: np.ndarray
    """(N, 3) metres: surfaces that are in the way."""
    seen_bearings: np.ndarray
    """Radians: directions in which nothing was in the way."""
    relative_error: float
    """Expected error as a share of the distance; 0.2 means 20 %."""
    min_points: int
    """This many points must be as near as a distance before it counts."""
    valid_for: float
    """Seconds until the reading is too old to use."""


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
    points = view.to_points(depth)
    points = points[np.isfinite(points[:, 0]) & (points[:, 0] > 0)]
    solid, seen = _in_the_way(mount.to_vehicle(points), band)
    return RangeReading(
        sensor, t, solid, seen, config.SPATIAL_CAMERA_ERROR,
        max(1, round(depth.size * config.SPATIAL_CAMERA_SUPPORT)), valid_for,
    )


def from_point_cloud(
    sensor: str, t: float, points: np.ndarray, mount: Mount, band: HeightBand
) -> RangeReading:
    """A 3D lidar or depth camera: (N, 3) points in the sensor's x-forward frame."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    solid, seen = _in_the_way(mount.to_vehicle(points[np.isfinite(points).all(axis=1)]), band)
    return RangeReading(
        sensor, t, solid, seen, config.SPATIAL_LIDAR_ERROR, 5,
        config.SPATIAL_RANGE_VALID_SECONDS,
    )


def from_lidar_scan(
    sensor: str, t: float, angles: np.ndarray, ranges: np.ndarray, mount: Mount
) -> RangeReading:
    """A flat scan: angles in radians (positive left) and ranges in metres.

    Infinity means the ray met nothing. Zero, negative and NaN mean the sensor
    could not tell (often: too close), which is not the same thing as clear.

    The height band is not applied: a flat scanner is mounted at the height it
    is meant to watch.
    """
    angles, ranges = np.asarray(angles, dtype=float), np.asarray(ranges, dtype=float)
    hit = np.isfinite(ranges) & (ranges > 0)
    open_ray = np.isposinf(ranges)
    return RangeReading(
        sensor, t, mount.to_vehicle(_rays(angles[hit], ranges[hit])),
        _ray_bearings(angles[open_ray], mount), config.SPATIAL_LIDAR_ERROR, 2,
        config.SPATIAL_RANGE_VALID_SECONDS,
    )


def from_distance(
    sensor: str, t: float, distance: float | None, mount: Mount, *, beam_deg: float = 20.0
) -> RangeReading:
    """One ultrasonic, infrared or radar distance. ``None``: nothing in range.

    Something in the beam could be anywhere across it, so the whole width counts.
    """
    half = math.radians(beam_deg) / 2.0
    angles = np.linspace(-half, half, max(3, math.ceil(beam_deg / 2.0) + 1))
    if distance is None or math.isinf(distance):
        points, seen = np.empty((0, 3)), _ray_bearings(angles, mount)
    elif distance > 0:  # False for NaN too
        points = mount.to_vehicle(_rays(angles, np.full(len(angles), distance)))
        seen = _NO_BEARINGS
    else:
        points, seen = np.empty((0, 3)), _NO_BEARINGS
    return RangeReading(
        sensor, t, points, seen, config.SPATIAL_DISTANCE_SENSOR_ERROR, 1,
        config.SPATIAL_RANGE_VALID_SECONDS,
    )


def _rays(angles: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.cos(angles) * ranges, np.sin(angles) * ranges, np.zeros(len(ranges))], axis=1
    )


def _ray_bearings(angles: np.ndarray, mount: Mount) -> np.ndarray:
    """Vehicle-frame directions of rays that met nothing."""
    ends = mount.to_vehicle(_rays(angles, np.full(len(angles), config.SPATIAL_MAX_RANGE_METRES)))
    return np.asarray(np.arctan2(ends[:, 1], ends[:, 0]))


def _in_the_way(points: np.ndarray, band: HeightBand) -> tuple[np.ndarray, np.ndarray]:
    """Split into points at obstacle height and the bearings of the rest."""
    inside = band.contains(points[:, 2])
    rest = points[~inside]
    return points[inside], np.arctan2(rest[:, 1], rest[:, 0])
