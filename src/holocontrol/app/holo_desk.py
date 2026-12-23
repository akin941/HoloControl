"""The holographic desktop: panels that float in the air, and what the hands do to them.

Pure: no picture, no clock, no OS. ``vision/holo_view.py`` draws it. Nothing here touches
the computer's own windows. Design: docs/superpowers/specs/2026-12-23-holo-desk-design.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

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


class Eye:
    """Where the owner looks from. Makes the screen a window: what lies behind it moves
    along with the head, by the more the deeper it is."""

    def __init__(self) -> None:
        self.x = self.y = 0.0
        """Centimetres to the right of and below where they usually are, as they see it."""
        self.away = 60.0
        """Centimetres from the screen."""
        self._rest: tuple[float, float] | None = None

    def step(self, head: tuple[float, float, float] | None, dt: float) -> None:
        """``head``: right and up as the owner sees it, and distance. ``None``: not seen;
        then everything slowly goes back to its place."""
        if head is None:
            share = 1.0 - math.exp(-dt / (10.0 * config.HOLO_HEAD_SECONDS))
            self.x -= share * self.x
            self.y -= share * self.y
            return
        if self._rest is None:
            self._rest = head[:2]
        slowly = 1.0 - math.exp(-dt / config.HOLO_REST_SECONDS)
        self._rest = (
            self._rest[0] + slowly * (head[0] - self._rest[0]),
            self._rest[1] + slowly * (head[1] - self._rest[1]),
        )
        share = 1.0 - math.exp(-dt / config.HOLO_HEAD_SECONDS)
        self.x += share * (head[0] - self._rest[0] - self.x)
        self.y += share * (self._rest[1] - head[1] - self.y)
        self.away += share * (max(25.0, head[2]) - self.away)

    def shift(self, deep: float) -> tuple[float, float]:
        """Of something ``deep`` centimetres behind the screen, in screen widths and heights."""
        share = deep / (self.away + deep) / config.HOLO_SCREEN_CM
        most = 0.25
        width, height = config.HOLO_SIZE
        return (
            max(-most, min(most, self.x * share)),
            max(-most, min(most, self.y * share * width / height)),
        )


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
        self.eye = Eye()
        self.deep: dict[str, float] = {}
        """Centimetres behind the screen, by panel."""
        self._t: float | None = None

    @property
    def time(self) -> float:
        """That of the last ``step``."""
        return self._t or 0.0

    # -- from one time to the next ---------------------------------------------

    def arrangement(self) -> dict[str, Any]:
        """Where everything is, or is on its way to; the front panel last."""
        out = [w for w in self.windows if w.name not in self._leaving]
        return {
            "out": [_place(w, w.target) for w in out],
            "away": [
                *(_place(w, None) for w in self.away.values()),
                *(_place(w, self._leaving[w.name]) for w in self.windows if w.name in self._leaving),
            ],
            "pages": dict(self.pages),
            "shape": self.solid.shape,
        }

    def arrange(self, data: Any) -> bool:
        """The same again. ``data`` comes from a file: what does not fit changes nothing."""
        try:
            out, away = ([_panel(p) for p in data[key]] for key in ("out", "away"))
            pages = {name: int(data["pages"][name]) for name in self.pages}
            shape = int(data["shape"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if sorted(w.name for w in (*out, *away)) != sorted(self.names):
            return False
        if not (0 <= shape < len(SHAPES) and all(0 <= n < 10**6 for n in pages.values())):
            return False
        self.windows, self.away = out, {w.name: w for w in away}
        self.pages, self.solid.shape = pages, shape
        return True

    # -- places ----------------------------------------------------------------

    def shelf(self, name: str) -> Rect:
        n = len(self.names)
        left = 0.5 - (n * _SHELF_W + (n - 1) * _SHELF_GAP) / 2.0
        return left + self.names.index(name) * (_SHELF_W + _SHELF_GAP), _SHELF_Y, _SHELF_W, _SHELF_H

    def seen_at(self, one: VirtualWindow) -> Rect:
        """Where a panel appears from where the owner looks."""
        dx, dy = self.eye.shift(self.deep.get(one.name, 0.0))
        return one.x + dx, one.y + dy, one.w, one.h

    def _is_at(self, one: VirtualWindow, at: tuple[float, float]) -> bool:
        x, y, w, h = self.seen_at(one)
        return x <= at[0] <= x + w and y <= at[1] <= y + h

    def _settle(self, dt: float) -> None:
        """The front panel lies in the screen, the others behind it, one after the other."""
        share = 1.0 - math.exp(-dt / 0.15)
        for i, one in enumerate(reversed(self.windows)):
            goal = config.HOLO_PANEL_STEP_CM * min(i, config.HOLO_PANEL_STEPS)
            now = self.deep.get(one.name, goal)
            self.deep[one.name] = now + share * (goal - now)

    def step(
        self, grip: GripFrame, cursor: tuple[float, float] | None, action: Action, t: float,
        head: tuple[float, float, float] | None = None,
    ) -> None:
        """``action``: the pinch of the hand that moves the cursor, as a button sees it.
        ``head``: see ``Eye.step``."""
        dt = 0.0 if self._t is None else min(max(0.0, t - self._t), 0.2)
        self._t = t
        self.solid.step(dt)
        self.eye.step(head, dt)
        self._settle(dt)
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
        top = next((w for w in reversed(self.windows) if self._is_at(w, at)), None)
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
            back = at[0] < self.seen_at(top)[0] + top.w / 3.0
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


def _place(one: VirtualWindow, rect: Rect | None) -> dict[str, Any]:
    at = rect or (one.x, one.y, one.w, one.h)
    return {
        "name": one.name, "at": [round(v, 4) for v in at],
        "before": [round(v, 4) for v in one.before] if one.before is not None else None,
    }


def _panel(data: dict[str, Any]) -> VirtualWindow:
    """Raises if it is none that could be seen and taken."""
    def rect(values: Any) -> Rect:
        x, y, w, h = (float(v) for v in values)
        if not (0.05 <= w <= 1.0 and 0.05 <= h <= 1.0 and 0.05 - w <= x <= 0.95 and 0.0 <= y <= 0.95):
            raise ValueError("out of sight")
        return x, y, w, h

    before = data["before"]
    return VirtualWindow(
        str(data["name"]), *rect(data["at"]), before=rect(before) if before is not None else None
    )
