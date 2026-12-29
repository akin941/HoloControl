"""Obstacles, simulated sensors and simulated vehicles."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import pairwise

import numpy as np

from holocontrol import config
from holocontrol.spatial.frames import CameraView, HeightBand, Mount
from holocontrol.spatial.readings import (
    RangeReading,
    from_depth_map,
    from_distance,
    from_lidar_scan,
)
from holocontrol.vehicle.anchor import PositionFix
from holocontrol.vehicle.beings import Sighting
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
    height: float = 2.0
    """A flat scanner mounted higher than this looks over it."""
    surface: str = "plain"
    """``dark``: a lidar gets no echo. ``glass``: it sees straight through."""
    being: str = ""
    """``person`` or ``animal``: what a detector would call it."""
    attentive: bool = False
    """Waits rather than walk into the vehicle. Others look out for nobody."""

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


def _when_still(make: Callable[[Obstacle, float], np.ndarray]) -> Callable[[Obstacle, float], np.ndarray]:
    """What stands still looks the same at all times: worked out once. Nobody may write
    into the result."""
    kept = lru_cache(maxsize=4096)(lambda one: make(one, 0.0))

    def look(one: Obstacle, t: float) -> np.ndarray:
        return make(one, t) if one.path and one.speed > 0.0 else kept(one)

    return look


@_when_still
def _corners(one: Obstacle, t: float) -> np.ndarray:
    return one.outline(t)


@_when_still
def _edge(one: Obstacle, t: float) -> np.ndarray:
    """Points 3 cm apart along all sides."""
    corners = _corners(one, t)
    ends = np.roll(corners, -1, axis=0)
    longest = float(np.hypot(*(ends - corners).T).max())
    share = np.linspace(0.0, 1.0, max(2, math.ceil(longest / 0.03)))[:, None, None]
    return np.asarray((corners + (ends - corners) * share).reshape(-1, 2))


# How near an attentive person walks up to the vehicle.
_POLITE_METRES = 0.4


class World:
    def __init__(self, obstacles: list[Obstacle]) -> None:
        self.obstacles = obstacles
        self._waited: dict[Obstacle, float] = {}

    def time_of(self, obstacle: Obstacle, t: float) -> float:
        """How long it has been walking at time ``t``."""
        return t - self._waited.get(obstacle, 0.0)

    def outline(self, obstacle: Obstacle, t: float) -> np.ndarray:
        return _corners(obstacle, self.time_of(obstacle, t))

    def look_out(self, profile: VehicleProfile, at: Odometry, dt: float) -> None:
        """Whoever is attentive and would come too near in the next ``dt`` waits."""
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        for one in self.obstacles:
            if not one.attentive:
                continue
            gaps = []
            for t in (at.t, at.t + dt):
                x, y = one.centre(self.time_of(one, t))
                x, y = x - at.x, y - at.y
                gaps.append(float(profile.footprint.distance(
                    np.array([c * x + s * y]), np.array([-s * x + c * y])
                )[0]) - one.radius)
            if gaps[1] < gaps[0] and gaps[1] < _POLITE_METRES:
                self._waited[one] = self._waited.get(one, 0.0) + dt

    def cast(
        self, x: float, y: float, angles: np.ndarray, t: float, obstacles: list[Obstacle] | None = None
    ) -> np.ndarray:
        """Metres along each ray to the first outline; infinity if there is none."""
        return self.cast_each(x, y, angles, t, obstacles).min(axis=0, initial=np.inf)

    def cast_each(
        self, x: float, y: float, angles: np.ndarray, t: float, obstacles: list[Obstacle] | None = None
    ) -> np.ndarray:
        """(obstacles, rays) metres to each obstacle by itself."""
        obstacles = self.obstacles if obstacles is None else obstacles
        dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
        out = np.full((len(obstacles), len(angles)), np.inf)
        for i, obstacle in enumerate(obstacles):
            corners = self.outline(obstacle, t)
            ends = np.roll(corners, -1, axis=0)
            ax, ay = corners[:, 0] - x, corners[:, 1] - y
            ex, ey = ends[:, 0] - corners[:, 0], ends[:, 1] - corners[:, 1]
            cross = dx * ey - dy * ex
            with np.errstate(divide="ignore", invalid="ignore"):
                along = (ax * ey - ay * ex) / cross
                across = (ax * dy - ay * dx) / cross
            hit = (np.abs(cross) > 1e-12) & (along >= 0.0) & (across >= 0.0) & (across <= 1.0)
            out[i] = np.where(hit, along, np.inf).min(axis=1)
        return out

    def clearance(self, profile: VehicleProfile, at: Odometry, t: float) -> float:
        """Metres between the vehicle's outline and the nearest obstacle; 0 is contact."""
        nearest = math.inf
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        for obstacle in self.obstacles:
            edge = _edge(obstacle, self.time_of(obstacle, t)) - [at.x, at.y]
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
    step_deg: float = 1.0
    """Between the rays of a lidar or distance sensor."""
    low: float | None = None
    """A camera ignores what is lower than this; ``None``: the usual height."""
    high: float | None = None
    """And what is higher than this, because the vehicle passes under it."""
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
        if self.kind == "camera":
            return self._picture(world, x, y, at.yaw, t)
        full = self.fov_deg >= 360.0
        count = max(3, math.ceil(self.fov_deg / self.step_deg))
        half = math.radians(self.fov_deg) / 2.0
        angles = np.linspace(-half, half, count, endpoint=not full)
        # What is lower than the sensor passes under it.
        tall = [o for o in world.obstacles if o.height > self.mount.z]
        if self.kind == "lidar":
            tall = [o for o in tall if o.surface != "glass"]
        each = world.cast_each(x, y, angles + at.yaw + math.radians(self.mount.yaw_deg), t, tall)
        ranges = each.min(axis=0, initial=np.inf)
        ranges[ranges > self.max_range] = np.inf
        if self.kind == "distance":
            nearest = float(ranges.min())
            return from_distance(
                self.name, t, None if math.isinf(nearest) else nearest, self.mount,
                beam_deg=self.fov_deg, max_range=self.max_range,
            )
        if len(tall):
            dark = np.array([o.surface == "dark" for o in tall])[each.argmin(axis=0)]
            ranges[dark & np.isfinite(ranges)] = np.nan
        ranges = ranges * (1.0 + self._random.normal(0.0, 0.007, count).clip(-0.02, 0.02))
        ranges[self._random.random(count) < 0.01] = np.nan
        return from_lidar_scan(
            self.name, t, angles, ranges, self.mount, max_range=self.max_range,
            open_is_sure=True,
        )

    def _picture(self, world: World, x: float, y: float, yaw: float, t: float) -> RangeReading:
        """A depth image, turned into a reading by the code a real camera uses.
        Pitch and roll of the mount are not simulated: it looks level."""
        view = CameraView(self.fov_deg)
        columns, rows = 84, 63
        right = np.asarray(view.across((np.arange(columns) + 0.5) / columns))
        down = np.asarray(view.across((np.arange(rows) + 0.5) / rows)) * rows / columns
        ways = np.arctan2(-right, 1.0) + yaw + math.radians(self.mount.yaw_deg)
        # Depth is measured along the view axis, not along the ray.
        ahead = world.cast_each(x, y, ways, t) / np.hypot(1.0, right)
        with np.errstate(divide="ignore"):
            floor = np.where(down > 0, self.mount.z / np.maximum(down, 1e-9), np.inf)
        depth = np.repeat(floor[:, None], columns, axis=1)
        for obstacle, distance in zip(world.obstacles, ahead, strict=True):
            # Height at which each row's ray meets it.
            distance = np.minimum(distance, 1e6)  # far away instead of infinity
            meets = self.mount.z - down[:, None] * distance[None, :]
            depth = np.where((meets <= obstacle.height) & (meets >= 0.0), np.minimum(depth, distance), depth)
        depth = np.minimum(depth * self._scale * self._random.uniform(0.95, 1.05), 50.0)
        band = HeightBand(config.SPATIAL_MIN_HEIGHT_METRES, config.SPATIAL_MAX_HEIGHT_METRES)
        band = HeightBand(
            band.low if self.low is None else self.low,
            band.high if self.high is None else self.high,
        )
        reading = from_depth_map(self.name, t, depth, view, self.mount, band)
        return replace(reading, max_range=self.max_range)


@dataclass
class SimDetector:
    """A camera whose pictures are searched for people and animals. It misses some,
    sees some that are not there, and is wrong about distances."""

    name: str
    mount: Mount
    fov_deg: float = 90.0
    max_range: float = 8.0
    hz: float = 5.0
    delay: float = 0.25
    miss: float = 0.3
    """Share of the pictures in which someone in view is overlooked."""
    invent: float = 0.01
    """Share of the pictures in which someone is seen who is not there."""
    silent_from: float = math.inf
    seed: int = 0

    def __post_init__(self) -> None:
        self._random = np.random.default_rng(self.seed + 7)
        self._next = 0.0
        self._late: list[tuple[float, list[Sighting]]] = []

    def poll(self, world: World, at: Odometry, t: float) -> list[Sighting]:
        if t + 1e-9 >= self._next and t < self.silent_from:
            self._next = t + 1.0 / self.hz
            self._late.append((t + self.delay, self._look(world, at, t)))
        ready = [s for due, found in self._late if due <= t + 1e-9 for s in found]
        self._late = [(due, found) for due, found in self._late if due > t + 1e-9]
        return ready

    def _look(self, world: World, at: Odometry, t: float) -> list[Sighting]:
        c, s = math.cos(at.yaw), math.sin(at.yaw)
        eye_x = at.x + c * self.mount.x - s * self.mount.y
        eye_y = at.y + s * self.mount.x + c * self.mount.y
        way, half = at.yaw + math.radians(self.mount.yaw_deg), math.radians(self.fov_deg) / 2.0
        found = []
        for i, one in enumerate(world.obstacles):
            if not one.being:
                continue
            x, y = one.centre(world.time_of(one, t))
            bearing = math.remainder(math.atan2(y - eye_y, x - eye_x) - way, 2.0 * math.pi)
            distance = math.hypot(x - eye_x, y - eye_y)
            if abs(bearing) > half or distance > self.max_range:
                continue
            first = world.cast_each(eye_x, eye_y, np.array([way + bearing]), t)[:, 0]
            if int(first.argmin()) == i and self._random.random() >= self.miss:
                found.append(self._sighting(one.being, bearing, distance, t, one.height >= max(1.2, self.mount.z)))
        if self._random.random() < self.invent:
            found.append(self._sighting(
                "person", self._random.uniform(-half, half), self._random.uniform(1.0, self.max_range), t, True
            ))
        return found

    def _sighting(
        self, being: str, bearing: float, distance: float, t: float, upright: bool
    ) -> Sighting:
        # Off by 14 % typically, as measured for the depth model.
        told = distance * max(0.3, 1.0 + self._random.normal(0.0, 0.14))
        a = bearing + self._random.normal(0.0, 0.02)
        place = self.mount.to_vehicle(np.array([[told * math.cos(a), told * math.sin(a), 0.0]]))[0]
        return Sighting(
            t, being, float(place[0]), float(place[1]), config.SPATIAL_CAMERA_ERROR * told,
            detector=self.name, eye=(self.mount.x, self.mount.y), upright=upright,
        )


# -- vehicles ----------------------------------------------------------------


@dataclass(frozen=True)
class Drift:
    """How wrongly the vehicle measures its own motion. Errors add up."""

    distance: float = 0.0
    """0.05: it believes it went 5 % further than it did."""
    turn: float = 0.0
    """0.05: it believes it turned 5 % further than it did."""
    pull: float = 0.0
    """Radians per metre it turns without noticing."""


class SimGps:
    """A satellite receiver: noise, a slowly wandering error, and gaps."""

    def __init__(
        self, noise: float = 0.5, wander: float = 1.0, hz: float = 5.0,
        gaps: tuple[tuple[float, float], ...] = (), seed: int = 0,
    ) -> None:
        self.noise, self.wander, self.hz, self.gaps = noise, wander, hz, gaps
        self._random = np.random.default_rng(seed)
        self._error = self._random.normal(0.0, wander, 2)
        self._due = 0.0

    def poll(self, true: Odometry) -> list[PositionFix]:
        if true.t + 1e-9 < self._due:
            return []
        self._due = true.t + 1.0 / self.hz
        # Hangs together for about a minute.
        keep = math.exp(-1.0 / (self.hz * 60.0))
        self._error = keep * self._error + self._random.normal(
            0.0, self.wander * math.sqrt(1.0 - keep * keep), 2
        )
        if any(start <= true.t <= end for start, end in self.gaps):
            return []
        x, y = np.array([true.x, true.y]) + self._error + self._random.normal(0.0, self.noise, 2)
        return [PositionFix(true.t, float(x), float(y), math.hypot(self.noise, self.wander))]


class SimVehicle:
    """Carries out commands with inertia, and stops when they cease."""

    def __init__(
        self,
        profile: VehicleProfile,
        x: float,
        y: float,
        yaw: float,
        *,
        strength: float = 1.0,
        delay: float = 0.15,
        drift: Drift | None = None,
    ) -> None:
        """``strength`` below 1 accelerates and brakes worse than the profile
        promises. ``delay`` is how long a command takes to have an effect. The
        profile's reaction time has to cover both this and one control step."""
        self._delay = delay
        self._sent: list[tuple[float, DriveCommand]] = []
        self._profile = profile
        self.t = 0.0
        self.x, self.y, self.yaw = x, y, yaw
        self._drift = drift or Drift()
        self._believed = (x, y, yaw)
        self._velocity = STOP
        self._strength = strength
        self._command, self._command_at = STOP, -math.inf

    def truth(self) -> Odometry:
        """Where it really is. For the world and the report only."""
        return Odometry(self.t, self.x, self.y, self.yaw, self._velocity)

    def odometry(self) -> Odometry:
        """Where it believes to be."""
        return Odometry(self.t, *self._believed, self._measured(self._velocity))

    def _measured(self, v: DriveCommand) -> DriveCommand:
        d = self._drift
        turn = v.turn * (1.0 + d.turn) - d.pull * v.forward
        return DriveCommand(v.forward * (1.0 + d.distance), turn, v.left * (1.0 + d.distance))

    def send(self, command: DriveCommand) -> None:
        self._sent.append((self.t, command))

    def advance(self, dt: float) -> None:
        p = self._profile
        while self._sent and self._sent[0][0] + self._delay <= self.t + 1e-9:
            self._command_at, self._command = self._sent.pop(0)
        fresh = self.t - self._command_at <= config.VEHICLE_COMMAND_VALID_SECONDS + self._delay
        wanted = p.limited(self._command) if fresh else STOP
        self._velocity = v = p.next_velocity(self._velocity, wanted, dt * self._strength)
        self.x, self.y, self.yaw = _moved(self.x, self.y, self.yaw, v, dt)
        self._believed = _moved(*self._believed, self._measured(v), dt)
        self.t += dt


def _moved(
    x: float, y: float, yaw: float, v: DriveCommand, dt: float
) -> tuple[float, float, float]:
    middle = yaw + v.turn * dt / 2.0
    return (
        x + (math.cos(middle) * v.forward - math.sin(middle) * v.left) * dt,
        y + (math.sin(middle) * v.forward + math.cos(middle) * v.left) * dt,
        math.remainder(yaw + v.turn * dt, 2.0 * math.pi),
    )
