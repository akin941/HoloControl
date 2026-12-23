"""Runs a scenario: the world and the vehicle layer, step by step."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from holocontrol import config
from holocontrol.sim.scenario import Scenario
from holocontrol.sim.world import SimVehicle, World
from holocontrol.vehicle.commands import STOP, DriveCommand
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.follower import Follower
from holocontrol.vehicle.governor import Decision
from holocontrol.vehicle.navigator import Navigator

CONTROL_SECONDS = 0.05
_PHYSICS_STEPS = 5

ARRIVED = "arrived"
# Whatever the vehicle's speed, touching something that stands still is its fault.
COLLISION = "collision"
# With something that moves, who ran into whom is not decided here: the speed the
# vehicle still had is reported instead.
MET_MOVING = "touched something moving while driving"
WAS_HIT = "touched by something moving while standing"
MISSED = "stopped away from the goal, believing to be there"
BLOCKED = "blocked"
TIME_UP = "time up"
FINISHED = "finished"

# This close to the goal it has been found; times its length for a long vehicle.
_FOUND_METRES = 0.6

# Standing still this long with somewhere to go means there is no way.
_BLOCKED_SECONDS = 15.0


@dataclass
class Report:
    outcome: str = ""
    seconds: float = 0.0
    metres: float = 0.0
    top_speed: float = 0.0
    nearest: float = math.inf
    """Smallest gap to an obstacle while the vehicle was moving at all."""
    contact_speed: float = 0.0
    """The vehicle's own speed when it touched something."""
    goal_error: float | None = None
    """Metres from where it really is to the goal."""
    limits: Counter[str] = field(default_factory=Counter)
    """Control steps by what limited them."""

    def lines(self) -> list[str]:
        gap = "none met" if math.isinf(self.nearest) else f"{self.nearest:.2f} m"
        steps = max(1, sum(self.limits.values()))
        shares = ", ".join(f"{k} {n / steps:.0%}" for k, n in self.limits.most_common())
        return [
            f"outcome      {self.outcome} after {self.seconds:.1f} s and {self.metres:.1f} m",
            f"top speed    {self.top_speed:.2f} m/s",
            f"nearest gap  {gap}",
            *([f"off goal by  {self.goal_error:.2f} m"] if self.goal_error is not None else []),
            f"limited by   {shares}",
            *([f"contact at   {self.contact_speed:.2f} m/s"] if self._touched else []),
        ]

    @property
    def _touched(self) -> bool:
        return self.outcome in (COLLISION, MET_MOVING, WAS_HIT)


class Simulation:
    """Iterate over it to advance one control step at a time."""

    def __init__(
        self, scenario: Scenario, driver: Callable[[float], DriveCommand] | None = None
    ) -> None:
        """``driver``: somebody who steers, in place of the scenario's goal or commands."""
        self.scenario = scenario
        self._driver = driver
        # Sensors have a state of their own; a scenario may be run again.
        self._sensors = copy.deepcopy(scenario.sensors)
        self._gps = copy.deepcopy(scenario.gps)
        self._detectors = copy.deepcopy(scenario.detectors)
        self.world = World(list(scenario.obstacles))
        self.vehicle = SimVehicle(scenario.profile, *scenario.start, drift=scenario.drift)
        self.controller = VehicleController(self.vehicle, scenario.profile)
        self.navigator = (
            Navigator(self.controller, scenario.goal, _scanner(scenario))
            if scenario.goal and driver is None else None
        )
        self.follower = (
            Follower(self.controller, scenario.follow)
            if scenario.follow is not None and driver is None else None
        )
        guide = self.navigator or self.follower
        self.planner = guide.planner if guide else None
        self.report = Report()

    def __iter__(self) -> Iterator[Decision]:
        moved_at = 0.0
        while not self.report.outcome:
            t = self.vehicle.t
            here = self.vehicle.truth()
            readings = [r for s in self._sensors for r in s.poll(self.world, here, t)]
            self.controller.want(self._wish(t), t)
            sightings = [s for d in self._detectors for s in d.poll(self.world, here, t)]
            decision = self.controller.step(readings, t, sightings)
            if self.navigator is not None:
                self.navigator.see(readings, t, self._gps.poll(here) if self._gps else ())
            self.report.limits[decision.limit] += 1
            yield decision
            self.world.look_out(self.scenario.profile, here, CONTROL_SECONDS)
            for _ in range(_PHYSICS_STEPS):
                self.vehicle.advance(CONTROL_SECONDS / _PHYSICS_STEPS)
            if self._measure(here.x, here.y):
                moved_at = self.vehicle.t
            self._judge(moved_at)

    def run(self) -> Report:
        for _ in self:
            pass
        return self.report

    def _wish(self, t: float) -> DriveCommand:
        if self._driver is not None:
            return self._driver(t)
        if self.navigator is not None:
            return self.navigator.wish(t)
        if self.follower is not None:
            return self.follower.wish(t)
        due = [c.command for c in self.scenario.commands if c.t <= t]
        return due[-1] if due else STOP

    def _measure(self, x: float, y: float) -> bool:
        """Update the report; whether the vehicle moved."""
        now, r = self.vehicle.truth(), self.report
        r.seconds = now.t
        r.metres += math.hypot(now.x - x, now.y - y)
        speed = math.hypot(now.velocity.forward, now.velocity.left)
        r.top_speed = max(r.top_speed, speed)
        pace = speed + abs(now.velocity.turn) * self.scenario.profile.radius
        gap = self.world.clearance(self.scenario.profile, now, now.t)
        if pace > 0.001:
            r.nearest = min(r.nearest, gap)
        if gap <= 0.0:
            r.contact_speed = pace
            still = [o for o in self.world.obstacles if o.speed == 0.0 or not o.path]
            if World(still).clearance(self.scenario.profile, now, now.t) <= 0.0:
                r.outcome = COLLISION
            else:
                r.outcome = MET_MOVING if pace > config.VEHICLE_MIN_SPEED else WAS_HIT
        return pace > config.VEHICLE_MIN_SPEED

    def _judge(self, moved_at: float) -> None:
        r, now = self.report, self.vehicle.truth()
        if r.outcome:
            return
        if self.scenario.goal is not None:
            off = r.goal_error = math.dist(self.scenario.goal, (now.x, now.y))
        still = math.hypot(now.velocity.forward, now.velocity.left) < 0.02
        if self.follower is not None:
            # Standing is right while the other one stands.
            r.outcome = FINISHED if now.t >= self.scenario.seconds else ""
        elif self.planner is not None and self.planner.arrived(self.vehicle.odometry()) and still:
            r.outcome = ARRIVED if off <= _FOUND_METRES * max(
                1.0, self.scenario.profile.footprint.length
            ) else MISSED
        elif self.planner is not None and now.t - moved_at > _BLOCKED_SECONDS:
            r.outcome = BLOCKED
        elif now.t >= self.scenario.seconds:
            r.outcome = TIME_UP if self.planner is not None else FINISHED


def _scanner(scenario: Scenario) -> str | None:
    """The sensor to find the position with."""
    if not scenario.localize:
        return None
    return next((s.name for s in scenario.sensors if s.kind == "lidar" and s.fov_deg >= 180), None)
