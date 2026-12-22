"""The last word on every command: it may slow it or stop it, never add to it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from holocontrol import config
from holocontrol.spatial.obstacles import Footprint
from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.commands import (
    STOP,
    DriveCommand,
    Odometry,
    VehicleProfile,
    body_outline,
)
from holocontrol.vehicle.grid import CELL, LocalGrid

GO = "go"
OBSTACLE = "obstacle"
UNSEEN = "unseen"
CREEPING = "creeping"
STOPPED = "stopped"


@dataclass(frozen=True)
class Decision:
    command: DriveCommand
    """What the vehicle is told."""
    wanted: DriveCommand
    limit: str
    """``go``, ``obstacle``, ``unseen``, ``creeping`` or ``stopped``."""
    reason: str = ""


class Governor:
    def __init__(self, profile: VehicleProfile) -> None:
        self.profile = profile
        self.grid = LocalGrid()
        margins = sorted({0.0, min(CELL / 2.0, profile.margin), profile.margin})
        self._outlines = [
            (m, np.array(body_outline(profile.footprint, m, CELL * 0.9))) for m in margins
        ]
        self._heard: dict[str, tuple[float, float]] = {}
        self._emergency = ""
        self._reaction = profile.reaction

    # -- what it knows -----------------------------------------------------

    def see(self, reading: RangeReading, at: Odometry) -> None:
        """Take a sensor reading, with the vehicle's position when it was made."""
        self.grid.follow(at.x, at.y)
        self.grid.add(reading, at)
        self._heard[reading.sensor] = (reading.t, reading.valid_for)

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
        if now is None or not _usable(now) or not (
            0.0 <= t - now.t + 1e-6 <= config.VEHICLE_ODOMETRY_VALID_SECONDS
        ):
            return Decision(STOP, wanted, STOPPED, "no recent position")
        ages = [t - at for at, valid in self._heard.values() if -1e-6 <= t - at <= valid]
        if not ages:
            return Decision(STOP, wanted, STOPPED, "no recent sensor data")

        # What has changed since the newest reading is not known yet, so its age
        # is part of the reaction time: slow sensors make a slow vehicle.
        self._reaction = self.profile.reaction + max(0.0, min(ages))

        command = self.profile.limited(wanted)
        if command.is_stop:
            return Decision(STOP, wanted, GO)

        full = self._foresee(command, now, t)
        if not full.occupied and not full.unseen:
            return Decision(command, wanted, GO)
        limit = OBSTACLE if full.occupied else UNSEEN
        creep = self._creep_share(command, now, t)
        for share in _SHARES:
            slower = command.scaled(share)
            if self._pace(slower) < config.VEHICLE_MIN_SPEED:
                break
            path = self._foresee(slower, now, t)
            if path.occupied:
                continue
            if not path.unseen:
                return Decision(slower, wanted, limit, _WHY[limit])
            if share <= creep and not path.unseen_beyond:
                return Decision(slower, wanted, CREEPING, _WHY[CREEPING])
        return Decision(STOP, wanted, limit, _WHY[limit])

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
        """
        dt = _FORESEE_SECONDS
        x = y = yaw = 0.0
        velocity, places = now.velocity, []
        reacting = math.ceil(self._reaction / dt)
        for step in range(_FORESEE_STEPS):
            velocity = self.profile.next_velocity(velocity, command if step < reacting else STOP, dt)
            if step >= reacting and self._pace(velocity) < 1e-3:
                break
            middle = yaw + velocity.turn * dt / 2.0
            x += (math.cos(middle) * velocity.forward - math.sin(middle) * velocity.left) * dt
            y += (math.sin(middle) * velocity.forward + math.cos(middle) * velocity.left) * dt
            yaw += velocity.turn * dt
            places.append((x, y, yaw))
        route = np.array(places)
        # Fill in between, so that a fast vehicle does not step over a post.
        gaps = np.abs(np.diff(route, axis=0, prepend=0.0)) @ [1.0, 1.0, self.profile.radius]
        parts = max(1, math.ceil(float(gaps.max()) / (CELL * 0.5)))
        if parts > 1:
            at = np.arange(len(route) + 1.0)
            fine = np.arange(1, len(route) * parts + 1) / parts
            known = np.vstack([np.zeros(3), route])
            route = np.stack([np.interp(fine, at, known[:, k]) for k in range(3)], axis=1)
        return self._sweep(route[:, 0], route[:, 1], route[:, 2], now, t)

    def _creep_share(self, command: DriveCommand, now: Odometry, t: float) -> float:
        """Share allowed when only cells beside the body are in doubt; 0 if the
        way beyond them has not been seen free either."""
        pace = self._pace(command)
        seconds = np.arange(0.0, (_CREEP_VIEW + CELL) / pace, CELL * 0.5 / pace)
        path = self._sweep(*_drive(command, seconds), now, t)
        return 0.0 if path.occupied or path.unseen_beyond else self.profile.creep_speed / pace

    def _sweep(
        self, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, now: Odometry, t: float
    ) -> _Path:
        """Move the outline through these places (in the vehicle's frame)."""
        foot = self.profile.footprint
        occupied = unseen = beyond = False
        # Several outlines, one inside the other. For each, what it covers now
        # is no news. So a vehicle that stands too close to something can still
        # leave, and yet not come any nearer: one of the inner outlines would
        # then reach it.
        for margin, outline in self._outlines:
            px, py = _placed(outline, x, y, yaw)
            away = _outside(px, py, foot, margin)
            blocked, unknown = self._look(px, py, now, t)
            occupied |= bool((blocked & (away > _ENTERED)).any())
            if margin == self.profile.margin:
                unseen = bool((unknown & (away > _ENTERED)).any())
                beyond = bool((unknown & (away > _CREEP_RING)).any())
        return _Path(occupied, unseen, beyond)

    def _look(
        self, px: np.ndarray, py: np.ndarray, now: Odometry, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(now.yaw), math.sin(now.yaw)
        return self.grid.look(now.x + c * px - s * py, now.y + s * px + c * py, t)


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

# Prediction step, and a limit on how many: 20 seconds of braking.
_FORESEE_SECONDS = 0.05
_FORESEE_STEPS = 400

_WHY = {
    CREEPING: "beside the body is unseen",
    OBSTACLE: "an obstacle is in the way",
    UNSEEN: "the way has not been seen free",
}


@dataclass(frozen=True)
class _Path:
    """Whether the outline meets something on its way."""

    occupied: bool
    unseen: bool
    unseen_beyond: bool
    """As ``unseen``, not counting cells right beside the body."""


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


def _usable(now: Odometry) -> bool:
    return all(math.isfinite(v) for v in (now.x, now.y, now.yaw)) and now.velocity.is_finite
