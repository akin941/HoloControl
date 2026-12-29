"""Takes the vehicle to a point: finding the position, then the way.

Only asks. What it asks for goes through the governor, which knows nothing of the
corrected position (docs/superpowers/specs/2026-12-22-localization-design.md).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.anchor import Anchor, PositionFix
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.grid import CELL
from holocontrol.vehicle.localizer import Localizer
from holocontrol.vehicle.memory import Memory
from holocontrol.vehicle.planner import Planner

_LEARN_SECONDS = 0.5


class Navigator:
    def __init__(
        self, controller: VehicleController, goal: tuple[float, float], scanner: str | None = None
    ) -> None:
        """``goal`` in the frame of the satellite positions; without those, in the
        map, which begins where the vehicle's own count does.
        ``scanner``: the sensor to find the position with, one that sees all round;
        without one the vehicle's own count is all there is."""
        self.goal = goal
        self.planner = Planner(controller.profile, goal)
        self.localizer = Localizer() if scanner is not None else None
        self.anchor: Anchor | None = None
        """There from the first satellite position on."""
        self.memory: Memory | None = Memory(controller.profile)
        self._learned_at = -math.inf
        self._waited = False
        self._controller, self._scanner = controller, scanner

    def on_map(self, here: Odometry) -> Odometry:
        """``here`` as the vehicle counts it, corrected by the lidar."""
        return self.localizer.to_map(here) if self.localizer else here

    def see(
        self, readings: list[RangeReading], t: float, fixes: Sequence[PositionFix] = ()
    ) -> None:
        """Call after the controller has taken the same readings."""
        # A step with a new scan has enough to do. Whatever can wait is left for the others.
        quiet = not readings
        try:
            self._recognize(readings, t)
            if fixes and self.anchor is None:
                self.anchor = Anchor()
            x, y = self.goal
            here = self._controller.position
            if self.anchor is not None and here is not None:
                recognized = self.localizer is not None and self.localizer.last.believed
                self.anchor.move(self.on_map(here), recognized)
                for fix in fixes:
                    at = self._controller.where_at(fix.t)
                    if at is not None:
                        self.anchor.fix(fix, self.on_map(at))
                x, y = self.anchor.from_earth(x, y)
            self.planner.goal = self.localizer.from_map(x, y) if self.localizer else (x, y)
            if self.memory is not None and here is not None:
                self._remember(self.memory, here, (x, y), t, quiet)
            if quiet and here is not None:
                governor = self._controller.governor
                self.planner.think_ahead(
                    governor.grid, here, t, governor.located(t, here.x, here.y)
                )
        except Exception:
            self._controller.halt()
            raise

    def _remember(
        self, memory: Memory, here: Odometry, goal: tuple[float, float], t: float, quiet: bool
    ) -> None:
        grid, at = self._controller.governor.grid, self.on_map(here)
        if not 0.0 <= t - self._learned_at < _LEARN_SECONDS:
            self._learned_at = t
            memory.learn(grid, here, at, t)
        elif self.planner.searching:
            pass  # it stands, and thinks about something else
        elif quiet or self._waited:
            self._waited = False
            failures = self.planner.failures
            memory.avoid = [
                (*(self.localizer.point_on_map(x, y) if self.localizer else (x, y)), failures.reach)
                for x, y in failures.places(t)
            ]
            memory.think(at.x, at.y, goal)
        else:
            self._waited = True  # but not for ever: a scan may come every time
        # Well inside the grid, which the vehicle is seldom exactly in the middle of.
        way = memory.towards(at.x, at.y, 0.3 * grid.cells * CELL)
        if self.localizer is not None:
            way = [self.localizer.from_map(*p) for p in way]
        self.planner.by_way_of = way
        c, s = math.cos(at.yaw - here.yaw), math.sin(at.yaw - here.yaw)
        self.planner.remembered = lambda x, y: memory.wall_at(
            at.x + c * (x - here.x) - s * (y - here.y), at.y + s * (x - here.x) + c * (y - here.y)
        )

    def _recognize(self, readings: list[RangeReading], t: float) -> None:
        if self.localizer is None:
            return
        for reading in readings:
            if reading.sensor != self._scanner:
                continue
            at = self._controller.where_at(reading.t)
            if at is not None:
                self.localizer.see(
                    reading, at, self._controller.governor.grid.restless(reading.sensor, t)
                )

    def wish(self, t: float) -> DriveCommand:
        here = self._controller.position
        if here is None:
            return STOP
        try:
            governor = self._controller.governor
            return self.planner.command(governor.grid, here, t, governor.located(t, here.x, here.y))
        except Exception:
            self._controller.halt()
            raise

    def arrived(self, here: Odometry) -> bool:
        """``here`` as the vehicle counts it."""
        return self.planner.arrived(here)
