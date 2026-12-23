"""Windows that exist only in the preview, to try the two-handed gestures on.

Pure: nothing on the computer is touched. Coordinates are the virtual cursor's,
0 to 1 across the picture.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from holocontrol.gestures.two_hands import DOWN, LEFT, MOVE, RIGHT, UP, GripFrame

_SMALLEST, _LARGEST = 0.12, 0.95
_KEEP = 0.06
"""So much of a window always stays in the picture."""
Rect = tuple[float, float, float, float]
_GLIDE = 0.35
"""Share of the way that a thrown window covers in one frame."""


@dataclass
class VirtualWindow:
    name: str
    x: float
    y: float
    w: float
    h: float
    target: Rect | None = None
    """Where it is flying to."""
    before: Rect | None = None
    """Place and size before it was first thrown."""

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h


class VirtualDesk:
    """The last window in ``windows`` lies on top."""

    thrown_to: ClassVar[dict[str, Rect]] = {
        LEFT: (0.01, 0.02, 0.485, 0.96), RIGHT: (0.505, 0.02, 0.485, 0.96), UP: (0.01, 0.02, 0.98, 0.96),
    }

    def __init__(self, windows: list[VirtualWindow] | None = None) -> None:
        self.windows = windows if windows is not None else [
            VirtualWindow("Notes", 0.10, 0.16, 0.26, 0.30),
            VirtualWindow("Map", 0.40, 0.34, 0.28, 0.32),
            VirtualWindow("Music", 0.66, 0.12, 0.24, 0.26),
        ]
        self.held: VirtualWindow | None = None
        self._number = 0
        self._taken_at = (0.0, 0.0, 0.0, 0.0)
        self._cursor: tuple[float, float] | None = None

    def update(self, grip: GripFrame, cursor: tuple[float, float] | None) -> None:
        before, self._cursor = self._cursor, cursor
        for window in self.windows:
            _glide(window)
        if not grip.holding:
            if grip.thrown and self.held is not None:
                self._throw(self.held, grip.thrown)
            self.held, self._number = None, grip.number
            return
        if grip.number != self._number:
            self._number = grip.number
            self.held = self._take(cursor)
        one = self.held
        if one is None:
            return
        if grip.scale != 1.0:
            one.before = None  # it has a new size of its own
        scale = max(grip.scale, _SMALLEST / min(one.w, one.h))
        scale = min(scale, _LARGEST / max(one.w, one.h))
        w, h = one.w * scale, one.h * scale
        dx, dy = grip.dx, grip.dy
        if grip.state == MOVE:
            # With the cursor itself, which stops at the edge.
            dx = dy = 0.0
            if before is not None and cursor is not None:
                dx, dy = cursor[0] - before[0], cursor[1] - before[1]
        one.x += (one.w - w) / 2.0 + dx
        one.y += (one.h - h) / 2.0 + dy
        one.w, one.h = w, h
        one.x = min(1.0 - _KEEP, max(_KEEP - w, one.x))
        one.y = min(1.0 - _KEEP, max(0.0, one.y))

    def _take(self, cursor: tuple[float, float] | None) -> VirtualWindow | None:
        if cursor is None:
            return None
        for one in reversed(self.windows):
            if self._is_at(one, cursor):
                self.windows.remove(one)
                self.windows.append(one)
                one.target = None
                self._taken_at = (one.x, one.y, one.w, one.h)
                return one
        return None

    def _is_at(self, one: VirtualWindow, at: tuple[float, float]) -> bool:
        return one.contains(*at)

    def _throw(self, one: VirtualWindow, where: str) -> None:
        if where == DOWN:
            one.target, one.before = one.before, None
            return
        one.before = one.before or self._taken_at
        one.target = self.thrown_to[where]


def _glide(one: VirtualWindow) -> None:
    if one.target is None:
        return
    now = (one.x, one.y, one.w, one.h)
    if max(abs(b - a) for a, b in zip(now, one.target, strict=True)) < 0.003:
        one.x, one.y, one.w, one.h = one.target
        one.target = None
        return
    one.x, one.y, one.w, one.h = (
        a + _GLIDE * (b - a) for a, b in zip(now, one.target, strict=True)
    )
