"""One control step: readings in, one allowed command out."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from collections.abc import Sequence

from holocontrol.spatial.readings import RangeReading
from holocontrol.vehicle.beings import Sighting, usable_sighting
from holocontrol.vehicle.commands import (
    STOP,
    DriveCommand,
    Odometry,
    VehicleAdapter,
    VehicleProfile,
)
from holocontrol.vehicle.governor import Decision, Governor, usable

# Seconds of past positions kept: longer than any sensor's delay.
_HISTORY_SECONDS = 3.0
# Pictures searched for people that are taken in one step, the newest: a bound on time.
_MOST_PICTURES = 8


class VehicleController:
    """Joins sensors, governor and vehicle. Call ``step`` at least 10 times a second."""

    def __init__(self, vehicle: VehicleAdapter, profile: VehicleProfile) -> None:
        self._vehicle = vehicle
        self.profile = profile
        self.governor = Governor(profile)
        self._history: deque[Odometry] = deque()
        self._wanted, self._wanted_at = STOP, -math.inf

    def want(self, command: DriveCommand, t: float) -> None:
        """Ask for a motion. It lapses unless repeated."""
        self._wanted, self._wanted_at = command, t

    @property
    def position(self) -> Odometry | None:
        return self._history[-1] if self._history else None

    def step(
        self, readings: list[RangeReading], t: float, sightings: Sequence[Sighting] = ()
    ) -> Decision:
        """Any error on the way stops the vehicle and is then raised."""
        try:
            now = self._vehicle.odometry()
            if not usable(now):
                raise ValueError("the vehicle reported a position that is not a number")
            if self._history and now.t < self._history[-1].t:
                self._history.clear()  # its clock restarted
            self._history.append(now)
            while t - self._history[0].t > _HISTORY_SECONDS and len(self._history) > 1:
                self._history.popleft()
            for reading in readings:
                at = self.where_at(reading.t)
                if at is not None:
                    self.governor.see(reading, at)
            pictures: dict[float, list[Sighting]] = {}
            for sighting in filter(usable_sighting, sightings or ()):
                pictures.setdefault(sighting.t, []).append(sighting)
            for taken_at in sorted(pictures)[-_MOST_PICTURES:]:
                at = self.where_at(taken_at)
                if at is not None:
                    self.governor.notice(pictures[taken_at], at)
            decision = self.governor.decide(self._wanted, self._wanted_at, now, t)
        except Exception:
            self._vehicle.send(STOP)
            raise
        self._vehicle.send(decision.command)
        return decision

    def halt(self) -> None:
        """Stop now. For errors outside ``step``; the next step may go on."""
        self._wanted, self._wanted_at = STOP, -math.inf
        self._vehicle.send(STOP)

    def where_at(self, t: float) -> Odometry | None:
        """The position when a reading was made; ``None`` if that is not known.

        A camera's depth arrives a few tenths of a second late. Placed at the
        current position instead, every obstacle would be drawn ahead of itself.
        """
        times = [p.t for p in self._history]
        i = bisect_left(times, t)
        if i == len(times):
            # Newer than the last position: only a moment newer is believable.
            return self._history[-1] if t - times[-1] <= 0.05 else None
        after = self._history[i]
        if after.t == t:
            return after
        if i == 0:
            return None
        before = self._history[i - 1]
        share = (t - before.t) / (after.t - before.t)
        swing = math.remainder(after.yaw - before.yaw, 2.0 * math.pi)
        return Odometry(
            t,
            before.x + (after.x - before.x) * share,
            before.y + (after.y - before.y) * share,
            before.yaw + swing * share,
            after.velocity,
        )

