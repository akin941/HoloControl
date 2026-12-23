"""Goes after somebody and keeps its distance.

It follows a place that moves like a person: whoever stood nearest in front when it was told
to. It knows no name, no face and no clothes, so two people who walk through each other may
be swapped; then it follows the wrong one, as carefully as the right one. Told to follow and
seeing nobody, or having lost them, it goes to where they were last, looks round once, and
stands. It does not begin again by itself.

Only asks, like the planner and with its help. Everything goes through the governor, whose
distance from people counts here as well: close by it goes slowly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from holocontrol import config
from holocontrol.environment import PERSON
from holocontrol.vehicle.beings import Being
from holocontrol.vehicle.commands import STOP, DriveCommand, Odometry
from holocontrol.vehicle.controller import VehicleController
from holocontrol.vehicle.planner import Planner

WAITING, FOLLOWING, LOOKING, LOST = "nobody to follow yet", "following", "looking for them", "lost them"

_IN_FRONT = math.radians(60.0)
_NEW_SHARE = 0.4  # of a new sighting in where they are taken to be
_LOOK_SECONDS = 9.0
_EXPECTED_METRES = 1.2
_AFTER_SECONDS = 1.5
_GIVE_UP_SECONDS = 40.0
_THERE_METRES = 1.0  # not closer: beside a wall it could not turn round to look


class Follower:
    def __init__(self, controller: VehicleController, distance: float) -> None:
        if not config.BEING_KEEP_METRES <= distance <= 10.0:
            raise ValueError(f"the distance must be within {config.BEING_KEEP_METRES:g} to 10 metres")
        self._controller = controller
        self._distance = distance + controller.profile.footprint.length / 2.0
        self.planner = Planner(controller.profile, (0.0, 0.0))
        self.state = WAITING
        self.at: tuple[float, float] | None = None
        """Where they are taken to be, or were last."""
        self._way = (0.0, 0.0)
        self._seen_at = -math.inf
        self._looked_since: float | None = None
        self._doubtful: Being | None = None

    def wish(self, t: float) -> DriveCommand:
        here = self._controller.position
        if here is None:
            return STOP
        try:
            governor = self._controller.governor
            # Where the camera saw them, not where the governor fears they might be.
            seen = governor.beings.around(t)
            self._watch(seen, here, t)
            if self.at is None or self.state in (WAITING, LOST):
                return STOP
            self.planner.goal = self._goal(here)
            if self.state == LOOKING and math.dist(self.planner.goal, (here.x, here.y)) <= _THERE_METRES:
                return self._look_round(t)
            # Round everybody else in a wide berth, but not round the one it goes to: it
            # would zigzag behind them. The governor minds them all the same.
            them = {
                (b.seen_at, b.detector) for b in seen
                if b.kind == PERSON and math.dist((b.x, b.y), self.at) <= _EXPECTED_METRES + b.reach
            }
            others = [
                b for b in governor.located(t, here.x, here.y) if (b.seen_at, b.detector) not in them
            ]
            if t - self._seen_at > _GIVE_UP_SECONDS:
                self.state = LOST
                return STOP
            wish = self.planner.command(governor.grid, here, t, others)
            if self.state == FOLLOWING and wish.forward == 0.0 and wish.turn == 0.0:
                return self._face(here)
            return wish
        except Exception:
            self._controller.halt()
            raise

    # -- who ---------------------------------------------------------------

    def _watch(self, beings: Iterable[Being], here: Odometry, t: float) -> None:
        people = [b for b in beings if b.kind == PERSON and b.seen_at > self._seen_at]
        if self.state == LOST:
            return
        if self.at is None:
            ahead = [
                b for b in people if abs(math.remainder(
                    math.atan2(b.y - here.y, b.x - here.x) - here.yaw, 2.0 * math.pi)) <= _IN_FRONT
            ]
            if ahead:
                first = min(ahead, key=lambda b: math.dist((b.x, b.y), (here.x, here.y)))
                self.at, self._seen_at, self.state = (first.x, first.y), first.seen_at, FOLLOWING
            return
        gone = max(0.0, t - self._seen_at)
        ahead_of = min(gone, 1.0)  # nobody walks straight on for long
        x, y = self.at[0] + self._way[0] * ahead_of, self.at[1] + self._way[1] * ahead_of
        could = 0.8 + config.BEING_WALKING_SPEED * min(gone, 3.0)
        near = [b for b in people if math.dist((b.x, b.y), (x, y)) <= could]
        one = min(near, key=lambda b: math.dist((b.x, b.y), (x, y)), default=None)
        if one is not None and self._believable(one, math.dist((one.x, one.y), (x, y))):
            since = max(0.05, one.seen_at - self._seen_at)
            new = x + _NEW_SHARE * (one.x - x), y + _NEW_SHARE * (one.y - y)
            way = tuple(0.8 * w + 0.2 * (n - a) / since for w, n, a in zip(self._way, new, self.at, strict=True))
            pace = math.hypot(*way)
            slower = min(1.0, config.BEING_WALKING_SPEED / pace) if pace > 0.0 else 1.0
            self._way = way[0] * slower, way[1] * slower
            self.at, self._seen_at, self._looked_since = new, one.seen_at, None
            self.state = FOLLOWING
        elif gone > config.BEING_MEMORY_SECONDS:
            self.state = LOOKING

    def _believable(self, one: Being, off: float) -> bool:
        """Far from where they should be, one sighting is not enough: a detector sees some
        who are not there."""
        if off <= _EXPECTED_METRES:
            self._doubtful = None
            return True
        before, self._doubtful = self._doubtful, one
        return before is not None and before.seen_at < one.seen_at <= before.seen_at + 1.0 and (
            math.dist((before.x, before.y), (one.x, one.y)) <= _EXPECTED_METRES
        )

    # -- where to ----------------------------------------------------------

    def _goal(self, here: Odometry) -> tuple[float, float]:
        """Behind them, on the side one comes from. Once they are gone, a little further the
        way they went: that is where one sees round the corner."""
        assert self.at is not None
        x, y = self.at
        if self.state == LOOKING:
            seconds = np.linspace(0.0, _AFTER_SECONDS, 16)
            on_x, on_y = x + seconds * self._way[0], y + seconds * self._way[1]
            there = self._controller.governor.grid.look(on_x, on_y, here.t)[0]
            last = int(there.argmax()) - 1 if there.any() else -1  # not through a wall
            return (x, y) if there[0] else (float(on_x[last]), float(on_y[last]))
        away = math.dist((x, y), (here.x, here.y))
        if away <= self._distance:
            return here.x, here.y
        share = self._distance / away
        return x + (here.x - x) * share, y + (here.y - y) * share

    def _face(self, here: Odometry) -> DriveCommand:
        """Near enough. Turning towards them keeps them in the camera's sight."""
        p = self._controller.profile
        assert self.at is not None
        off = math.remainder(math.atan2(self.at[1] - here.y, self.at[0] - here.x) - here.yaw, 2.0 * math.pi)
        if p.min_turn_radius > 0.0 or abs(off) < math.radians(15.0):
            return STOP
        return DriveCommand(0.0, math.copysign(min(0.4 * p.max_turn, abs(off)), off))

    def _look_round(self, t: float) -> DriveCommand:
        p = self._controller.profile
        if self._looked_since is None:
            self._looked_since = t
        if p.min_turn_radius > 0.0 or t - self._looked_since > _LOOK_SECONDS:
            self.state = LOST
            return STOP
        return DriveCommand(0.0, min(0.5 * p.max_turn, 0.8))
