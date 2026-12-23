"""The holographic desktop: panels that float in the air, and what the hands do to them.

Pure: no picture, no clock, no OS. ``vision/holo_view.py`` draws it. Nothing here touches
the computer's own windows. Design: docs/superpowers/specs/2026-12-23-holo-desk-design.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

from holocontrol import config
from holocontrol.app.virtual_windows import Rect, VirtualDesk, VirtualWindow
from holocontrol.gestures.two_hands import DOWN, LEFT, RIGHT, UP, GripFrame
from holocontrol.gestures.types import Action

CLOCK, SOLID, RADAR, HANDS = "CLOCK", "MODEL", "RADAR", "HANDS"
NOTES, PICTURE = "NOTES", "PICTURE"
SHAPES = ("REACTOR", "GLOBE", "CUBE")

_SHELF_Y, _SHELF_W, _SHELF_H, _SHELF_GAP = 0.885, 0.11, 0.065, 0.02


@dataclass
class Solid:
    """The thing in the MODEL panel. Angles in radians."""

    shape: int = 0
    yaw: float = 0.0
    roll: float = 0.0
    spin: float = 0.0
    """Radians per second on top of its own slow turning."""

    def step(self, dt: float) -> None:
        self.yaw = (self.yaw + (config.HOLO_IDLE_SPIN + self.spin) * dt) % (2.0 * math.pi)
        self.spin *= math.exp(-dt / config.HOLO_SPIN_SECONDS)


@dataclass
class Stopwatch:
    started_at: float | None = None
    stood_at: float = 0.0

    def seconds(self, t: float) -> float:
        return self.stood_at if self.started_at is None else max(0.0, t - self.started_at)

    def press(self, t: float) -> None:
        """Start, stop, back to nothing."""
        if self.started_at is not None:
            self.started_at, self.stood_at = None, self.seconds(t)
        elif self.stood_at > 0.0:
            self.stood_at = 0.0
        else:
            self.started_at = t


class HoloDesk(VirtualDesk):
    """Call ``step`` once per frame."""

    thrown_to: ClassVar[dict[str, Rect]] = {
        LEFT: (0.02, 0.07, 0.465, 0.79), RIGHT: (0.515, 0.07, 0.465, 0.79), UP: (0.02, 0.07, 0.96, 0.79),
    }

    def __init__(self) -> None:
        super().__init__([
            VirtualWindow(CLOCK, 0.05, 0.12, 0.24, 0.28),
            VirtualWindow(RADAR, 0.70, 0.12, 0.25, 0.46),
            VirtualWindow(NOTES, 0.05, 0.45, 0.24, 0.38),
            VirtualWindow(SOLID, 0.34, 0.16, 0.32, 0.56),
        ])
        self.names = (CLOCK, NOTES, PICTURE, SOLID, RADAR, HANDS)
        """In the order of the shelf."""
        self.away: dict[str, VirtualWindow] = {
            PICTURE: VirtualWindow(PICTURE, 0.31, 0.12, 0.38, 0.52),
            HANDS: VirtualWindow(HANDS, 0.70, 0.60, 0.25, 0.24),
        }
        self.pages = {NOTES: 0, PICTURE: 0}
        """How often each was pressed: which page or picture it shows."""
        self._leaving: dict[str, Rect] = {}
        """Panels on their way to the shelf, and where they were."""
        self.solid, self.stopwatch = Solid(), Stopwatch()
        self._t: float | None = None

    @property
    def time(self) -> float:
        """That of the last ``step``."""
        return self._t or 0.0

    def shelf(self, name: str) -> Rect:
        n = len(self.names)
        left = 0.5 - (n * _SHELF_W + (n - 1) * _SHELF_GAP) / 2.0
        return left + self.names.index(name) * (_SHELF_W + _SHELF_GAP), _SHELF_Y, _SHELF_W, _SHELF_H

    def step(
        self, grip: GripFrame, cursor: tuple[float, float] | None, action: Action, t: float
    ) -> None:
        """``action``: the pinch of the hand that moves the cursor, as a button sees it."""
        dt = 0.0 if self._t is None else min(max(0.0, t - self._t), 0.2)
        self._t = t
        self.solid.step(dt)
        self.update(grip, cursor)
        if self.held is not None:
            self._leaving.pop(self.held.name, None)  # caught on its way
            if self.held.name == SOLID:
                self.solid.roll = math.remainder(self.solid.roll + grip.turn, 2.0 * math.pi)
        for one in [w for w in self.windows if w.name in self._leaving and w.target is None]:
            one.x, one.y, one.w, one.h = self._leaving.pop(one.name)
            self.windows.remove(one)
            self.away[one.name] = one
        if action is Action.PINCH_START and not grip.holding and cursor is not None:
            self._click(cursor, t)

    def _throw(self, one: VirtualWindow, where: str) -> None:
        if one.name == SOLID and where in (LEFT, RIGHT):
            self.solid.spin = config.HOLO_SPIN if where == RIGHT else -config.HOLO_SPIN
        elif where == DOWN and one.before is None:
            self._put_away(one, self._taken_at)
        else:
            super()._throw(one, where)

    def _put_away(self, one: VirtualWindow, home: Rect) -> None:
        self._leaving[one.name] = home
        one.target = self.shelf(one.name)

    def _click(self, at: tuple[float, float], t: float) -> None:
        for name in self.names:
            x, y, w, h = self.shelf(name)
            if x <= at[0] <= x + w and y <= at[1] <= y + h:
                self._press_shelf(name)
                return
        top = next((w for w in reversed(self.windows) if w.contains(*at)), None)
        if top is None:
            return
        self.windows.remove(top)
        self.windows.append(top)
        if top.name == SOLID:
            self.solid.shape = (self.solid.shape + 1) % len(SHAPES)
        elif top.name == CLOCK:
            self.stopwatch.press(t)
        elif top.name in self.pages:
            # Its left third goes back.
            back = at[0] < top.x + top.w / 3.0
            self.pages[top.name] = max(0, self.pages[top.name] - 1) if back else self.pages[top.name] + 1

    def _press_shelf(self, name: str) -> None:
        """Brings it out, or to the front, or puts it away if it is in front already."""
        if name in self.away:
            one = self.away.pop(name)
            home = (one.x, one.y, one.w, one.h)
            one.x, one.y, one.w, one.h = self.shelf(name)
            one.target = home
            self.windows.append(one)
            return
        one = next(w for w in self.windows if w.name == name)
        if name in self._leaving:
            one.target = self._leaving.pop(name)
        elif one is self.windows[-1]:
            self._put_away(one, one.target or (one.x, one.y, one.w, one.h))
            return
        self.windows.remove(one)
        self.windows.append(one)
