"""Windows that exist only in the preview, to try the two-handed gestures on.

Pure: nothing on the computer is touched. Coordinates are the virtual cursor's,
0 to 1 across the picture.
"""

from __future__ import annotations

from dataclasses import dataclass

from holocontrol.gestures.two_hands import MOVE, GripFrame

_SMALLEST, _LARGEST = 0.12, 0.95
_KEEP = 0.06
"""So much of a window always stays in the picture."""


@dataclass
class VirtualWindow:
    name: str
    x: float
    y: float
    w: float
    h: float

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h


class VirtualDesk:
    """The last window in ``windows`` lies on top."""

    def __init__(self) -> None:
        self.windows = [
            VirtualWindow("Notes", 0.10, 0.16, 0.26, 0.30),
            VirtualWindow("Map", 0.40, 0.34, 0.28, 0.32),
            VirtualWindow("Music", 0.66, 0.12, 0.24, 0.26),
        ]
        self.held: VirtualWindow | None = None
        self._number = 0
        self._cursor: tuple[float, float] | None = None

    def update(self, grip: GripFrame, cursor: tuple[float, float] | None) -> None:
        before, self._cursor = self._cursor, cursor
        if not grip.holding:
            self.held, self._number = None, grip.number
            return
        if grip.number != self._number:
            self._number = grip.number
            self.held = self._take(cursor)
        one = self.held
        if one is None:
            return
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
            if one.contains(*cursor):
                self.windows.remove(one)
                self.windows.append(one)
                return one
        return None
