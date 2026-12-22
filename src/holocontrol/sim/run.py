"""Runs a scenario: the world and the vehicle layer, step by step."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

from holocontrol.sim.scenario import Scenario
from holocontrol.sim.world import SimVehicle, World
from holocontrol.vehicle.commands import STOP, DriveCommand
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.governor import Decision
from holocontrol.vehicle.planner import Planner

CONTROL_SECONDS = 0.05
_PHYSICS_STEPS = 5

ARRIVED = "arrived"
COLLISION = "collision"
WAS_HIT = "hit by something moving"
BLOCKED = "blocked"
TIME_UP = "time up"
FINISHED = "finished"

# Standing still this long with somewhere to go means there is no way.
_BLOCKED_SECONDS = 15.0


@dataclass
class Report:
    outcome: str = ""
    seconds: float = 0.0
    metres: float = 0.0
    top_speed: float = 0.0
    nearest: float = math.inf
    """Smallest gap to an obstacle while the vehicle itself was moving."""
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
            f"limited by   {shares}",
        ]


class Simulation:
    """Iterate over it to advance one control step at a time."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.world = World(list(scenario.obstacles))
        self.vehicle = SimVehicle(scenario.profile, *scenario.start)
        self.controller = VehicleController(self.vehicle, scenario.profile)
        self.planner = Planner(scenario.profile, scenario.goal) if scenario.goal else None
        self.report = Report()

    def __iter__(self) -> Iterator[Decision]:
        moved_at = 0.0
        while not self.report.outcome:
            t = self.vehicle.t
            here = self.vehicle.odometry()
            readings = [r for s in self.scenario.sensors for r in s.poll(self.world, here, t)]
            self.controller.want(self._wish(t), t)
            decision = self.controller.step(readings, t)
            self.report.limits[decision.limit] += 1
            yield decision
            for _ in range(_PHYSICS_STEPS):
                self.vehicle.advance(CONTROL_SECONDS / _PHYSICS_STEPS)
            if self._measure(here.x, here.y, t):
                moved_at = self.vehicle.t
            self._judge(moved_at)

    def run(self) -> Report:
        for _ in self:
            pass
        return self.report

    def _wish(self, t: float) -> DriveCommand:
        if self.planner is not None:
            here = self.controller.position or self.vehicle.odometry()
            return self.planner.command(self.controller.governor.grid, here, t)
        due = [c.command for c in self.scenario.commands if c.t <= t]
        return due[-1] if due else STOP

    def _measure(self, x: float, y: float, before: float) -> bool:
        """Update the report; whether the vehicle moved."""
        now, r = self.vehicle.odometry(), self.report
        r.seconds = now.t
        r.metres += math.hypot(now.x - x, now.y - y)
        speed = math.hypot(now.velocity.forward, now.velocity.left)
        r.top_speed = max(r.top_speed, speed)
        moving = speed > 0.02 or abs(now.velocity.turn) > 0.02
        gap = self.world.clearance(self.scenario.profile, now, now.t)
        if moving:
            r.nearest = min(r.nearest, gap)
        if gap <= 0.0:
            # With the obstacles where they were a step ago, does the vehicle
            # still touch? Then it moved into them; otherwise they came to it.
            if moving and self.world.clearance(self.scenario.profile, now, before) <= 0.0:
                r.outcome = COLLISION
            else:
                r.outcome = WAS_HIT
        return moving

    def _judge(self, moved_at: float) -> None:
        r, now = self.report, self.vehicle.odometry()
        if r.outcome:
            return
        still = math.hypot(now.velocity.forward, now.velocity.left) < 0.02
        if self.planner is not None and self.planner.arrived(now) and still:
            r.outcome = ARRIVED
        elif self.planner is not None and now.t - moved_at > _BLOCKED_SECONDS:
            r.outcome = BLOCKED
        elif now.t >= self.scenario.seconds:
            r.outcome = TIME_UP if self.planner is not None else FINISHED
