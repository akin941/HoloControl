"""What a vehicle can be told, what it can do, and what it reports back."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from holocontrol.spatial.obstacles import Footprint


@dataclass(frozen=True)
class DriveCommand:
    """Speeds in the vehicle's own frame (x forward, y left)."""

    forward: float = 0.0
    """Metres per second; negative is backwards."""
    turn: float = 0.0
    """Radians per second; positive turns left."""
    left: float = 0.0
    """Metres per second sideways. Only a drone can do this."""

    def scaled(self, factor: float) -> DriveCommand:
        """The same curve, slower."""
        return DriveCommand(self.forward * factor, self.turn * factor, self.left * factor)

    @property
    def is_stop(self) -> bool:
        return self.forward == 0.0 and self.turn == 0.0 and self.left == 0.0

    @property
    def is_finite(self) -> bool:
        return all(math.isfinite(v) for v in (self.forward, self.turn, self.left))


STOP = DriveCommand()


@dataclass(frozen=True)
class Odometry:
    """Where the vehicle says it is and how it moves."""

    t: float
    x: float
    y: float
    yaw: float
    """Radians, positive to the left."""
    velocity: DriveCommand = STOP
    """Measured, in the vehicle's frame."""


@dataclass(frozen=True)
class VehicleProfile:
    name: str
    footprint: Footprint
    max_speed: float
    max_turn: float
    """Radians per second."""
    accel: float
    brake: float
    """Metres per second squared it can be relied on to slow down by."""
    turn_accel: float
    """Radians per second squared, for speeding up and slowing down a turn."""
    reaction: float
    """Seconds from a decision to the start of braking: one control step, the
    link and the actuators. The age of the sensor data is added to it."""
    margin: float
    """Metres to keep between the outline and anything else."""
    creep_speed: float
    """Speed beside the body where sensors cannot see; 0 forbids it."""
    min_turn_radius: float = 0.0
    """Metres; 0 can turn on the spot."""
    sideways: bool = False
    flies: bool = False
    """How high above the ground its sensors are is then not known."""

    def __post_init__(self) -> None:
        positive = (
            self.footprint.length, self.footprint.width, self.max_speed, self.max_turn,
            self.accel, self.brake, self.turn_accel, self.reaction,
        )
        if not all(math.isfinite(v) and v > 0 for v in positive):
            raise ValueError(f"vehicle {self.name!r}: sizes, speeds and limits must be above 0")
        if min(self.margin, self.creep_speed, self.min_turn_radius) < 0:
            raise ValueError(f"vehicle {self.name!r}: margin, creep and radius cannot be negative")

    @property
    def radius(self) -> float:
        """From the centre to a corner."""
        return math.hypot(self.footprint.length, self.footprint.width) / 2.0

    def next_velocity(self, now: DriveCommand, wanted: DriveCommand, dt: float) -> DriveCommand:
        """How the velocity changes in ``dt`` seconds. The governor predicts with
        this and the simulator moves with it."""
        speed_up, slow_down = self.accel * dt, self.brake * dt
        forward = _towards(now.forward, wanted.forward, speed_up, slow_down)
        left = _towards(now.left, wanted.left, speed_up, slow_down)
        turn = _towards(now.turn, wanted.turn, self.turn_accel * dt, self.turn_accel * dt)
        if self.min_turn_radius > 0:
            most = abs(forward) / self.min_turn_radius
            turn = max(-most, min(most, turn))
        return DriveCommand(forward, turn, left)

    def limited(self, command: DriveCommand) -> DriveCommand:
        """The nearest command this vehicle can carry out."""
        if not command.is_finite:
            return STOP
        command = replace(command, left=command.left if self.sideways else 0.0)
        speed = math.hypot(command.forward, command.left)
        if speed > self.max_speed:
            share = self.max_speed / speed
            command = replace(command, forward=command.forward * share, left=command.left * share)
        most = self.max_turn
        if self.min_turn_radius > 0:
            most = min(most, abs(command.forward) / self.min_turn_radius)
        return replace(command, turn=max(-most, min(most, command.turn)))


def _towards(value: float, wanted: float, faster: float, slower: float) -> float:
    slowing = abs(wanted) < abs(value) or value * wanted < 0.0
    step = slower if slowing else faster
    return value + max(-step, min(step, wanted - value))


#: INVENTED, plausible sizes and limits for the simulator. A real vehicle needs
#: its own profile with a MEASURED braking distance.
PROFILES: dict[str, VehicleProfile] = {
    p.name: p
    for p in (
        VehicleProfile("rover", Footprint(0.6, 0.4), 0.8, 1.5, 0.8, 1.0, 3.0, 0.3, 0.10, 0.10),
        VehicleProfile(
            "car", Footprint(4.4, 1.8), 4.0, 0.6, 1.5, 3.0, 1.5, 0.4, 0.30, 0.20,
            min_turn_radius=5.0,
        ),
        VehicleProfile("boat", Footprint(3.0, 1.2), 1.5, 0.5, 0.4, 0.4, 0.5, 0.5, 0.50, 0.15),
        VehicleProfile(
            "drone", Footprint(0.5, 0.5), 2.0, 1.5, 2.0, 2.0, 4.0, 0.3, 0.25, 0.15,
            sideways=True, flies=True,
        ),
    )
}


class VehicleAdapter(Protocol):
    """One real or simulated vehicle.

    ``send`` must be repeated. The vehicle has to stop by itself when commands
    stop arriving, without this program's help: a crash here must not leave it
    moving. Balance and emergency stop stay in the vehicle's own controller.
    """

    def odometry(self) -> Odometry: ...
    def send(self, command: DriveCommand) -> None: ...


def body_outline(footprint: Footprint, margin: float, spacing: float) -> Sequence[tuple[float, float]]:
    """Points around the outline, grown by ``margin``, no further apart than ``spacing``."""
    half_l, half_w = footprint.length / 2.0 + margin, footprint.width / 2.0 + margin
    along = max(2, math.ceil(2.0 * half_l / spacing) + 1)
    across = max(2, math.ceil(2.0 * half_w / spacing) + 1)
    xs = [-half_l + 2.0 * half_l * i / (along - 1) for i in range(along)]
    ys = [-half_w + 2.0 * half_w * i / (across - 1) for i in range(across)]
    return [(x, side) for x in xs for side in (-half_w, half_w)] + [
        (end, y) for y in ys for end in (-half_l, half_l)
    ]
