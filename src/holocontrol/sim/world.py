"""Obstacles, simulated sensors and simulated vehicles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from holocontrol import config
from holocontrol.spatial.frames import Mount
from holocontrol.spatial.readings import RangeReading, from_distance, from_lidar_scan
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry, VehicleProfile


@dataclass(frozen=True)
class Obstacle:
    """A circle (``radius``) or a box (``length`` x ``width``), standing or moving."""

    x: float
    y: float
    radius: float = 0.0
    length: float = 0.0
    width: float = 0.0
    yaw: float = 0.0
    path: tuple[tuple[float, float], ...] = ()
    """Further points it walks to and back again, at ``speed``."""
    speed: float = 0.0

    def centre(self, t: float) -> tuple[float, float]:
        stops = [(self.x, self.y), *self.path]
        legs = [math.dist(a, b) for a, b in pairwise(stops)]
        total = sum(legs)
        if self.speed <= 0.0 or total == 0.0:
            return self.x, self.y
        along = (self.speed * t) % (2.0 * total)
        along = min(along, 2.0 * total - along)
        for (a, b), leg in zip(pairwise(stops), legs, strict=True):
            if along <= leg and leg > 0.0:
                share = along / leg
                return a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share
            along -= leg
        return stops[-1]

    def outline(self, t: float) -> np.ndarray:
        """(N, 2) corners: a circle becomes 24 of them."""
        cx, cy = self.centre(t)
        if self.radius > 0.0:
            a = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
            # Corners a little outside, so that the sides do not cut the circle.
            r = self.radius / math.cos(math.pi / 24.0)
            return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)
        half = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [self.length / 2, self.width / 2]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return half @ np.array([[c, s], [-s, c]]) + [cx, cy]


class World:
    def __init__(self, obstacles: list[Obstacle]) -> None:
        self.obstacles = obstacles

    def walls(self, t: float) -> np.ndarray:
        """(N, 4) line segments x0, y0, x1, y1 of every outline."""
        parts = [np.empty((0, 4))]
        for obstacle in self.obstacles:
            corners = obstacle.outline(t)
            parts.append(np.concatenate([corners, np.roll(corners, -1, axis=0)], axis=1))
        return np.concatenate(parts)

    def cast(self, x: float, y: float, angles: np.ndarray, t: float) -> np.ndarray:
        """Metres along each ray to the first wall; infinity if there is none."""
        walls = self.walls(t)
        if not len(walls):
            return np.full(len(angles), np.inf)
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
        ax, ay = walls[:, 0] - x, walls[:, 1] - y
        ex, ey = walls[:, 2] - walls[:, 0], walls[:, 3] - walls[:, 1]
        cross = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (ax * ey - ay * ex) / cross
            across = (ax * dy - ay * dx) / cross
        hit = (np.abs(cross) > 1e-12) & (along >= 0.0) & (across >= 0.0) & (across <= 1.0)
        return np.asarray(np.where(hit, along, np.inf).min(axis=1))

    def clearance(self, profile: VehicleProfile, at: Odometry, t: float) -> float:
        """Metres between the vehicle's outline and the nearest obstacle; 0 is contact."""
        nearest = math.inf
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        for obstacle in self.obstacles:
            corners = obstacle.outline(t)
            ends = np.roll(corners, -1, axis=0)
            longest = float(np.hypot(*(ends - corners).T).max())
            share = np.linspace(0.0, 1.0, max(2, math.ceil(longest / 0.03)))[:, None, None]
            edge = (corners + (ends - corners) * share).reshape(-1, 2) - [at.x, at.y]
            x, y = edge[:, 0] * c + edge[:, 1] * s, -edge[:, 0] * s + edge[:, 1] * c
            nearest = min(nearest, float(profile.footprint.distance(x, y).min()))
        return nearest


# -- sensors ---------------------------------------------------------------


@dataclass
class SimSensor:
    """A lidar, a depth camera or a distance sensor, with their usual faults."""

    name: str
    kind: str
    """``lidar``, ``camera`` or ``distance``."""
    mount: Mount
    fov_deg: float
    max_range: float
    hz: float
    delay: float
    """Seconds from measuring to delivery."""
    silent_from: float = math.inf
    """When it stops working."""
    seed: int = 0
    _next: float = 0.0
    _late: list[tuple[float, RangeReading]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._random = np.random.default_rng(self.seed)
        # A camera's scale is wrong by a fixed share per calibration, and each
        # frame adds its own. Together they stay within the error it declares.
        self._scale = 1.0 + self._random.uniform(-0.10, 0.10) if self.kind == "camera" else 1.0

    def poll(self, world: World, at: Odometry, t: float) -> list[RangeReading]:
        if t + 1e-9 >= self._next and t < self.silent_from:
            self._next = t + 1.0 / self.hz
            self._late.append((t + self.delay, self._measure(world, at, t)))
        ready = [r for due, r in self._late if due <= t + 1e-9]
        self._late = [(due, r) for due, r in self._late if due > t + 1e-9]
        return ready

    def _measure(self, world: World, at: Odometry, t: float) -> RangeReading:
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        x = at.x + c * self.mount.x - s * self.mount.y
        y = at.y + s * self.mount.x + c * self.mount.y
        full = self.fov_deg >= 360.0
        count = max(3, math.ceil(self.fov_deg / (2.0 if self.kind == "distance" else 1.0)))
        half = math.radians(self.fov_deg) / 2.0
        angles = np.linspace(-half, half, count, endpoint=not full)
        ranges = world.cast(x, y, angles + at.yaw + math.radians(self.mount.yaw_deg), t)
        ranges[ranges > self.max_range] = np.inf
        if self.kind == "distance":
            nearest = float(ranges.min())
            return from_distance(
                self.name, t, None if math.isinf(nearest) else nearest, self.mount,
                beam_deg=self.fov_deg, max_range=self.max_range,
            )
        if self.kind == "lidar":
            ranges = ranges * (1.0 + self._random.normal(0.0, 0.007, count).clip(-0.02, 0.02))
            ranges[self._random.random(count) < 0.01] = np.nan
            return from_lidar_scan(
                self.name, t, angles, ranges, self.mount, max_range=self.max_range
            )
        ranges = ranges * self._scale * self._random.uniform(0.95, 1.05)
        reading = from_lidar_scan(
                self.name, t, angles, ranges, self.mount, max_range=self.max_range
            )
        # What a real depth camera declares about itself.
        return RangeReading(
            reading.sensor, reading.t, reading.points, reading.passed, reading.origin,
            reading.open_bearings, reading.unsure_bearings, config.SPATIAL_CAMERA_ERROR, 1,
            config.SPATIAL_CAMERA_VALID_SECONDS, self.max_range,
        )


# -- vehicles ----------------------------------------------------------------


class SimVehicle:
    """Carries out commands with inertia, and stops when they cease."""

    def __init__(
        self, profile: VehicleProfile, x: float, y: float, yaw: float, *, strength: float = 1.0
    ) -> None:
        """``strength`` below 1 accelerates and brakes worse than the profile
        promises, as a real vehicle on a bad day would."""
        self._profile = profile
        self.t = 0.0
        self.x, self.y, self.yaw = x, y, yaw
        self._velocity = STOP
        self._strength = strength
        self._command, self._command_at = STOP, -math.inf

    def odometry(self) -> Odometry:
        return Odometry(
            self.t, self.x, self.y, self.yaw, self._velocity
        )

    def send(self, command: DriveCommand) -> None:
        self._command, self._command_at = command, self.t

    def advance(self, dt: float) -> None:
        p = self._profile
        fresh = self.t - self._command_at <= config.VEHICLE_COMMAND_VALID_SECONDS
        wanted = p.limited(self._command) if fresh else STOP
        self._velocity = v = p.next_velocity(self._velocity, wanted, dt * self._strength)
        yaw = self.yaw + v.turn * dt / 2.0
        self.x += (math.cos(yaw) * v.forward - math.sin(yaw) * v.left) * dt
        self.y += (math.sin(yaw) * v.forward + math.cos(yaw) * v.left) * dt
        self.yaw = math.remainder(self.yaw + v.turn * dt, 2.0 * math.pi)
        self.t += dt
