"""Takes the vehicle to a point: finding the position, then the way.

Only asks. What it asks for goes through the governor, which knows nothing of the
corrected position (docs/superpowers/specs/2026-12-22-localization-design.md).
"""

from __future__ import annotations

from collections.abc import Sequence

from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.anchor import Anchor, PositionFix
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.localizer import Localizer
from holocontrol.vehicle.planner import Planner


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
        self._controller, self._scanner = controller, scanner

    def on_map(self, here: Odometry) -> Odometry:
        """``here`` as the vehicle counts it, corrected by the lidar."""
        return self.localizer.to_map(here) if self.localizer else here

    def see(
        self, readings: list[RangeReading], t: float, fixes: Sequence[PositionFix] = ()
    ) -> None:
        """Call after the controller has taken the same readings."""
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
        except Exception:
            self._controller.halt()
            raise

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
