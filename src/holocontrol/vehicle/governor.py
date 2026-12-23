"""The last word on every command: it may slow it or stop it, never add to it."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.spatial.obstacles import Footprint
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.beings import Being, Beings, Sighting, gaps
from holocontrol.vehicle.commands import (
    STOP,
    DriveCommand,
    Odometry,
    VehicleProfile,
    body_outline,
)
from holocontrol.vehicle.grid import CELL, LocalGrid
from holocontrol.vehicle.movers import Mover, nearest_approach
from holocontrol.vehicle.search import Search

GO = "go"
OBSTACLE = "obstacle"
UNSEEN = "unseen"
CREEPING = "creeping"
CAREFUL = "careful"
STOPPED = "stopped"


@dataclass(frozen=True)
class Decision:
    command: DriveCommand
    """What the vehicle is told."""
    wanted: DriveCommand
    limit: str
    """``go``, ``obstacle``, ``unseen``, ``creeping``, ``careful`` or ``stopped``."""
    reason: str = ""


class Governor:
    def __init__(self, profile: VehicleProfile) -> None:
        self.profile = profile
        self.grid = LocalGrid()
        steps = math.ceil(profile.margin / CELL)
        margins = sorted({
            0.0, min(CELL / 2.0, profile.margin), *(min(k * CELL, profile.margin) for k in range(1, steps + 1))
        })
        self._outlines = [
            (m, np.array(body_outline(profile.footprint, m, CELL * 0.9))) for m in margins
        ]
        self._emergency = ""
        self._tight = True
        self.beings = Beings(profile.footprint)
        self.search = Search()
        self._everywhere: list[list[Being]] = []
        """For each of those minded now: every place at which they may be."""
        self.movers: list[Mover] = []
        """What was seen moving at the last decision."""

    # -- what it knows -----------------------------------------------------

    def see(self, reading: RangeReading, at: Odometry) -> None:
        """Take a sensor reading, with the vehicle's position when it was made."""
        self.grid.follow(at.x, at.y)
        self.grid.add(reading, at)
        # From the air a scan may pass over people's heads.
        if not self.profile.flies:
            self.search.scan(reading, self.grid)

    def notice(self, sightings: Iterable[Sighting], at: Odometry) -> None:
        """People and animals someone recognized when the vehicle was at ``at``.
        This can only make it more careful."""
        self.beings.see(sightings, at)

    def emergency_stop(self, reason: str) -> None:
        """Stop, and stay stopped until ``release`` is called."""
        self._emergency = reason or "emergency stop"

    def release(self) -> None:
        self._emergency = ""

    # -- what it allows ----------------------------------------------------

    def decide(
        self, wanted: DriveCommand, wanted_at: float, now: Odometry | None, t: float
    ) -> Decision:
        """``wanted_at`` is when the command was given; old ones do not count."""
        if self._emergency:
            return Decision(STOP, wanted, STOPPED, self._emergency)
        if not wanted.is_finite:
            return Decision(STOP, STOP, STOPPED, "the command is not a number")
        if not 0.0 <= t - wanted_at + 1e-6 <= config.VEHICLE_COMMAND_VALID_SECONDS:
            return Decision(STOP, wanted, STOPPED, "no recent command")
        if now is None or not usable(now) or not (
            0.0 <= t - now.t + 1e-6 <= config.VEHICLE_ODOMETRY_VALID_SECONDS
        ):
            return Decision(STOP, wanted, STOPPED, "no recent position")
        if not self.grid.refresh(t):
            return Decision(STOP, wanted, STOPPED, "no recent sensor data")

        command = self.profile.limited(wanted)
        if command.is_stop:
            return Decision(STOP, wanted, GO)
        self._tight = self._something_beside(now)
        self.movers = self.grid.movers(t)
        near = self.beings.around(t)
        self._everywhere = self.search.everywhere(near, self.grid, t, now.x, now.y)
        # Whatever is decided now takes effect only after the reaction time, so
        # carrying on as it moves already has to be possible first.
        carrying_on = self._foresee(now.velocity, now, t)
        moving = self._pace(now.velocity)
        if moving >= config.VEHICLE_MIN_SPEED and carrying_on.occupied:
            return Decision(STOP, wanted, OBSTACLE, "braking for an obstacle")
        if moving > self.profile.creep_speed * 1.1 and not carrying_on.is_free:
            return Decision(STOP, wanted, UNSEEN, "braking: the way is no longer seen free")

        limit, creep = GO, None
        for share in (1.0, *_SHARES):
            slower = command.scaled(share)
            if self._pace(slower) < config.VEHICLE_MIN_SPEED:
                break
            if near and not self._minds(near, slower, now, t):
                limit = CAREFUL if limit == GO else limit
                continue
            path = self._foresee(slower, now, t)
            if limit == GO and not path.is_free:
                limit = OBSTACLE if path.occupied else UNSEEN
            if path.is_free:
                return Decision(slower, wanted, limit, _WHY[limit])
            if not path.occupied and share * self._pace(command) <= self.profile.creep_speed:
                if creep is None:
                    creep = self._may_creep(command, now, t)
                if creep:
                    return Decision(slower, wanted, CREEPING, _WHY[CREEPING])
        return Decision(STOP, wanted, limit, _WHY[limit] or "slower than it can go")

    # -- people and animals ------------------------------------------------

    def located(self, t: float, x: float = 0.0, y: float = 0.0) -> list[Being]:
        """Everyone minded at ``t``, for the planner and the picture. ``x, y``:
        the vehicle."""
        return self.search.located(self.beings.around(t), self.grid, t, x, y)

    def _minds(
        self, near: list[Being], command: DriveCommand, now: Odometry, t: float
    ) -> bool:
        """Whether obeying ``command`` keeps enough distance from everyone. There are two
        ways to be sure of that, and either will do: from where the camera saw them they
        cannot have got near, or from none of the places the scans leave open. Each for
        all of them together: a sighting may have been credited to the wrong person, and
        only their own way of counting covers that."""
        if self._far_enough(near, command, now, t).all():
            return True
        # Those a scan is no help with stand there as the camera saw them.
        everywhere = [place for places in self._everywhere for place in places]
        return bool(self._far_enough(everywhere, command, now, t).all())

    def _far_enough(
        self, near: list[Being], command: DriveCommand, now: Odometry, t: float
    ) -> np.ndarray:
        """The same for each of ``near`` alone."""
        if not near:
            return np.ones(0, dtype=bool)
        route = self._route(command, now.velocity, self.profile.reaction)
        if route is None:
            return np.zeros(len(near), dtype=bool)
        x, y, yaw = route
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        x = np.concatenate([[0.0], x])
        y, yaw = np.concatenate([[0.0], y]), np.concatenate([[0.0], yaw])
        gap = gaps(
            near, self.profile.footprint.distance,
            now.x + c * x - s * y, now.y + s * x + c * y, now.yaw + yaw,
        )
        keep = config.BEING_KEEP_METRES
        if self._pace(command) <= config.BEING_REDUCED_SPEED:
            # Slowly it may pass, and always leave, but not come too near.
            # Only rounding is forgiven: millimetres would add up, step by step.
            return np.asarray(((gap >= keep) | (gap >= gap[:, :1] - 1e-6)).all(axis=1))
        places = gap.shape[1] - 1 - _AHEAD_POINTS  # those have no time of their own
        after = np.concatenate([
            np.arange(places + 1) / places * self._route_seconds,
            np.full(_AHEAD_POINTS, self._route_seconds),
        ])
        # They may have set off when they were last seen, not just now.
        since = np.array([t - one.seen_at for one in near])[:, None]
        return np.asarray(
            (gap >= keep + config.BEING_WALKING_SPEED * (since + after)).all(axis=1)
        )

    # -- looking ahead -----------------------------------------------------

    def _pace(self, command: DriveCommand) -> float:
        """Metres per second of the fastest point of the body."""
        return math.hypot(command.forward, command.left) + abs(command.turn) * self.profile.radius

    def _foresee(self, command: DriveCommand, now: Odometry, t: float) -> _Path:
        """Obey ``command`` for the reaction time, then brake: is the way free?

        Predicted from the present velocity with the vehicle's own limits, since
        while speeding up, turning in and braking it does not follow the curve
        that was asked for. If the whole of this is free, braking at the next
        step will still be possible.

        What may have changed since a place was last seen is not known, so the
        age of the oldest place on the way counts as reaction time: slow or
        failing sensors make a slow vehicle.
        """
        lag = 0.0
        for _ in range(4):
            route = self._route(command, now.velocity, self.profile.reaction + lag)
            if route is None:
                break
            path = self._sweep(*route, now, t)
            if self._will_meet(route, now, t):
                return _Path(True, path.oldest, path.oldest_beyond)
            if path.occupied:
                return path
            if self._enters_doubt(*route, now, t):
                return _Path(False, math.inf, math.inf)
            if path.oldest <= lag + _FORESEE_SECONDS:
                return path
            if path.oldest > config.VEHICLE_FREE_VALID_SECONDS:
                return path
            lag = path.oldest
        return _Path(False, math.inf, math.inf)

    def _will_meet(
        self, route: tuple[np.ndarray, np.ndarray, np.ndarray], now: Odometry, t: float
    ) -> bool:
        """Whether something that moves would be touched before standing still."""
        if not self.movers:
            return False
        places = len(route[0]) - _AHEAD_POINTS  # those have no time of their own
        x, y, yaw = (part[:places] for part in route)
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        gap = nearest_approach(
            self.movers, self.profile.footprint.distance,
            now.x + c * x - s * y, now.y + s * x + c * y, now.yaw + yaw,
            np.arange(1, places + 1) / places * self._route_seconds, t,
        )
        return gap <= self.profile.margin / 2.0

    def _route(
        self, command: DriveCommand, velocity: DriveCommand, reaction: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Places on the way to a standstill, in the vehicle's present frame;
        ``None`` if it would still be moving after the longest time looked at."""
        dt = _FORESEE_SECONDS
        x = y = yaw = 0.0
        places = []
        reacting = math.ceil(reaction / dt)
        for step in range(_FORESEE_STEPS):
            velocity = self.profile.next_velocity(
                velocity, command if step < reacting else STOP, dt
            )
            if step >= reacting and self._pace(velocity) < 1e-3:
                break
            middle = yaw + velocity.turn * dt / 2.0
            x += (math.cos(middle) * velocity.forward - math.sin(middle) * velocity.left) * dt
            y += (math.sin(middle) * velocity.forward + math.cos(middle) * velocity.left) * dt
            yaw += velocity.turn * dt
            places.append((x, y, yaw))
        else:
            return None
        route = np.array(places)
        self._route_seconds = len(places) * dt
        # Fill in between, so that a fast vehicle does not step over a post.
        gaps = np.abs(np.diff(route, axis=0, prepend=0.0)) @ [1.0, 1.0, self.profile.radius]
        parts = max(1, math.ceil(float(gaps.max()) / (CELL * 0.5)))
        if parts > 1:
            at = np.arange(len(route) + 1.0)
            fine = np.arange(1, len(route) * parts + 1) / parts
            known = np.vstack([np.zeros(3), route])
            route = np.stack([np.interp(fine, at, known[:, k]) for k in range(3)], axis=1)
        # At least one cell ahead, however slow: otherwise a crawl would only
        # ever be checked against ground it already stands on.
        pace = self._pace(command)
        ahead = _drive(command, np.arange(1, _AHEAD_POINTS + 1) / _AHEAD_POINTS * CELL / max(pace, 1e-6))
        return (
            np.concatenate([route[:, 0], ahead[0]]), np.concatenate([route[:, 1], ahead[1]]),
            np.concatenate([route[:, 2], ahead[2]]),
        )

    def _may_creep(self, command: DriveCommand, now: Odometry, t: float) -> bool:
        """Whether only cells beside the body are in doubt."""
        pace = self._pace(command)
        seconds = np.arange(0.0, (_CREEP_VIEW + CELL) / pace, CELL * 0.5 / pace)
        way = _drive(command, seconds)
        path = self._sweep(*way, now, t, creeping=True)
        if path.occupied or self._enters_doubt(*way, now, t, creeping=True):
            return False
        if path.oldest_beyond > -math.inf:
            return path.oldest_beyond <= config.VEHICLE_FREE_VALID_SECONDS
        # Turning on the spot or in a tight circle never leaves the doubtful
        # cells, so there is no way beyond them to have been seen. They
        # themselves must have been, a while ago.
        return path.oldest <= config.VEHICLE_CREEP_MEMORY_SECONDS

    def _sweep(
        self, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, now: Odometry, t: float,
        creeping: bool = False,
    ) -> _Path:
        """Move the outline through these places (in the vehicle's frame)."""
        foot = self.profile.footprint
        occupied, oldest, beyond = False, -math.inf, -math.inf
        # Several outlines, one inside the other. For each, what it covers now
        # is no news. So a vehicle that stands too close to something can still
        # leave, and yet not come any nearer: one of the inner outlines would
        # then reach it.
        for margin, outline in self._outlines if self._tight else self._outlines[-1:]:
            px, py = _placed(outline, x, y, yaw)
            away = _outside(px, py, foot, margin)
            blocked, age = self._look(px, py, now, t, creeping)
            entered = away > _ENTERED
            occupied |= bool((blocked & entered).any())
            if margin == self.profile.margin:
                oldest = float(age[entered].max(initial=-math.inf))
                beyond = float(age[away > _CREEP_RING].max(initial=-math.inf))
        return _Path(occupied, oldest, beyond)

    def _enters_doubt(
        self, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, now: Odometry, t: float,
        creeping: bool = False,
    ) -> bool:
        """Whether an outline gets to where a sensor keeps failing. That is worse
        than unseen: something may be there that swallows its light. The inner
        outlines count too, for things that stand within the margin already."""
        if not self.grid.uncertain.any():
            return False
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        for margin, outline in self._outlines:
            px, py = _placed(outline, x, y, yaw)
            entered = _outside(px, py, self.profile.footprint, margin) > _ENTERED
            px, py = px[entered], py[entered]
            if self.grid.doubted(
                now.x + c * px - s * py, now.y + s * px + c * py, t, creeping
            ).any():
                return True
        return False

    def _something_beside(self, now: Odometry) -> bool:
        """Whether anything is within the margin already (or a cell beyond it).
        Only then do the inner outlines have anything to add."""
        foot, reach = self.profile.footprint, self.profile.margin + CELL * 1.5
        ix, iy = np.nonzero(self.grid.occupied)
        dx = (ix + self.grid.corner[0] + 0.5) * CELL - now.x
        dy = (iy + self.grid.corner[1] + 0.5) * CELL - now.y
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        ahead, left = c * dx + s * dy, -s * dx + c * dy
        return bool((foot.distance(ahead, left) <= reach).any())

    def _look(
        self, px: np.ndarray, py: np.ndarray, now: Odometry, t: float, creeping: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        return self.grid.look(now.x + c * px - s * py, now.y + s * px + c * py, t, creeping)


# Cells up to this far beside the body may be entered unseen, creeping, if the
# way is seen free until at least _CREEP_VIEW. A nose camera with a 65-degree
# view first covers a 1 m wide vehicle's full width 0.8 m ahead; wider ones need
# more sensors.
_CREEP_RING = 0.8
_CREEP_VIEW = 1.2

# A point this far outside the present outline is a new place. Much smaller than
# a cell on purpose: the outline moves on with every step, so anything ignored
# here could be crossed bit by bit at low speed.
_ENTERED = 0.005

# Slower versions of a command that are tried, fastest first.
_SHARES = (0.85, 0.7, 0.55, 0.42, 0.3, 0.2, 0.13, 0.08, 0.04, 0.02)

# Places checked in the first cell ahead, whatever the speed.
_AHEAD_POINTS = 4

# Prediction step, and a limit on how many: 20 seconds of braking.
_FORESEE_SECONDS = 0.05
_FORESEE_STEPS = 400

_WHY = {
    GO: "",
    CREEPING: "beside the body is unseen",
    OBSTACLE: "an obstacle is in the way",
    UNSEEN: "the way has not been seen free",
    CAREFUL: "slowly: a person or an animal is near",
}


@dataclass(frozen=True)
class _Path:
    """What the outline would meet on its way."""

    occupied: bool
    oldest: float
    """Seconds since the place seen longest ago was seen free; infinity if one
    never was."""
    oldest_beyond: float
    """The same, not counting cells right beside the body."""

    @property
    def is_free(self) -> bool:
        return not self.occupied and self.oldest <= config.VEHICLE_FREE_VALID_SECONDS


def _placed(
    outline: np.ndarray, x: np.ndarray, y: np.ndarray, yaw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(places, points) coordinates of the outline at each place."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    ox, oy = outline[:, 0], outline[:, 1]
    return x[:, None] + c * ox - s * oy, y[:, None] + s * ox + c * oy


def _outside(px: np.ndarray, py: np.ndarray, foot: Footprint, margin: float) -> np.ndarray:
    """Metres from the body as it stands now, grown by ``margin``."""
    return np.asarray(
        np.hypot(
            np.maximum(np.abs(px) - foot.length / 2.0 - margin, 0.0),
            np.maximum(np.abs(py) - foot.width / 2.0 - margin, 0.0),
        )
    )


def _drive(
    command: DriveCommand, seconds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position after each time at a steady command, from (0, 0) facing x."""
    yaw = command.turn * seconds
    if abs(command.turn) < 1e-6:
        return command.forward * seconds, command.left * seconds, yaw
    s, c = np.sin(yaw) / command.turn, (1.0 - np.cos(yaw)) / command.turn
    return command.forward * s - command.left * c, command.forward * c + command.left * s, yaw


def usable(now: Odometry) -> bool:
    return all(math.isfinite(v) for v in (now.t, now.x, now.y, now.yaw)) and now.velocity.is_finite
