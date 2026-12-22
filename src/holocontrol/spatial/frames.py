"""Coordinates: the vehicle frame, sensor mounts and the camera view.

Vehicle frame (the ROS convention): x forward, y left, z up, in metres, with
the origin on the ground under the vehicle's centre. Bearings are angles in
that plane, zero ahead and positive to the left.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mount:
    """Where a sensor sits and points. All zeros: at the origin, facing ahead."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    """Height above the ground."""
    yaw_deg: float = 0.0
    """Positive turns left; 180 faces backwards."""
    pitch_deg: float = 0.0
    """Positive looks up."""
    roll_deg: float = 0.0
    """Positive leans right."""

    def to_vehicle(self, points: np.ndarray) -> np.ndarray:
        """Move (N, 3) points from the sensor's own x-forward frame."""
        cy, sy = _cos_sin(self.yaw_deg)
        cp, sp = _cos_sin(-self.pitch_deg)
        cr, sr = _cos_sin(self.roll_deg)
        yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        pitch = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        roll = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        rotated = points @ (yaw @ pitch @ roll).T
        return np.asarray(rotated + np.array([self.x, self.y, self.z]))


def _cos_sin(degrees: float) -> tuple[float, float]:
    radians = math.radians(degrees)
    return math.cos(radians), math.sin(radians)


@dataclass(frozen=True)
class HeightBand:
    """The heights at which something would be in the vehicle's way."""

    low: float
    high: float

    def contains(self, z: np.ndarray) -> np.ndarray:
        return np.asarray((z >= self.low) & (z <= self.high))


@dataclass(frozen=True)
class CameraView:
    """An undistorted camera, described by its horizontal field of view."""

    hfov_deg: float

    def across(self, u: np.ndarray | float) -> np.ndarray | float:
        """Metres to the right, per metre ahead, at image position ``u`` (0 to 1)."""
        return (u - 0.5) * 2.0 * math.tan(math.radians(self.hfov_deg) / 2.0)

    def low_blind_metres(self, mount: Mount, low: float, aspect: float = 0.75) -> float:
        """How near something ``low`` metres tall must come to leave the picture
        at the bottom. ``aspect`` is image height over width."""
        half = math.degrees(math.atan(math.tan(math.radians(self.hfov_deg) / 2.0) * aspect))
        below = half - mount.pitch_deg
        if mount.z <= low or below >= 90.0:
            return 0.0
        return math.inf if below <= 0.0 else (mount.z - low) / math.tan(math.radians(below))

    def to_points(self, depth: np.ndarray) -> np.ndarray:
        """Depth image (metres along the view axis) to (N, 3) points, x forward."""
        h, w = depth.shape
        right = np.asarray(self.across((np.arange(w) + 0.5) / w))
        down = np.asarray(self.across((np.arange(h) + 0.5) / h)) * h / w
        return np.stack(
            [depth, -right[None, :] * depth, -down[:, None] * depth], axis=-1
        ).reshape(-1, 3)
