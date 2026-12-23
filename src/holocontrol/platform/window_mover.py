"""Moves the window that two hands hold or throw. The pure part and its thread.

The calls to other programs' windows can take long (an app that hangs), so they are
made on a thread of their own; the frame loop only leaves the newest wish. Which calls
those are is the backend's business: ``macos_windows.py``.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from holocontrol import config
from holocontrol.gestures.two_hands import DOWN, LEFT, MOVE, RIGHT, GripFrame
from holocontrol.platform.base import ScreenGeometry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    """A window's place and size in points, y down."""

    x: float
    y: float
    w: float
    h: float


class WindowBackend(Protocol):
    def find(self, x: float, y: float) -> tuple[Any, Frame] | None:
        """The window at a point, if it can be moved."""
        ...

    def raise_window(self, window: Any) -> None: ...
    def move(self, window: Any, x: float, y: float) -> None: ...

    def resize(self, window: Any, w: float, h: float) -> tuple[float, float]:
        """Returns the size it really got: apps have limits of their own."""
        ...

    def areas(self) -> list[Frame]:
        """The part of each display that windows may fill, now. Called by ``update``, on
        the caller's thread."""
        ...


@dataclass(frozen=True)
class _Wish:
    number: int
    at: tuple[float, float]
    """Where the cursor was when the window was taken."""
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    thrown: str = ""
    areas: tuple[Frame, ...] = ()
    """The displays at that moment."""


@dataclass(frozen=True)
class _Thrown:
    window: Any
    before: Frame
    """Where it was before it was first thrown."""
    size: tuple[float, float]
    """The size it got. If it has another one now, somebody else changed it."""


_NO_ANSWER = "that window does not answer"
_MOST_REMEMBERED = 20
"""Thrown windows whose earlier place is known."""


class WindowMover:
    """``update`` from the frame loop, every frame; ``close`` at the end."""

    def __init__(
        self, backend: WindowBackend, geometry: ScreenGeometry, points_per_unit: float,
        *, on_thread: bool = True, wrap: Callable[[], Any] = contextlib.nullcontext,
    ) -> None:
        """``wrap`` gives a context for each round on the thread (macOS wants its
        memory pool there). Without ``on_thread`` every update is carried out at once."""
        self._backend, self._geometry, self._unit = backend, geometry, points_per_unit
        self._wrap = wrap
        self._wish: _Wish | None = None
        self._ended = 0
        """Number of the last grip that was let go: it does not come back."""
        self._cursor: tuple[float, float] | None = None
        self._scales = (0.0, float("inf"))
        """How far the held window can shrink and grow, once that is known."""
        self._lock = threading.Condition()
        self._closed = False
        # Only the worker touches these.
        self._window: Any = None
        self._start: Frame | None = None
        self._now: Frame | None = None
        self._number = 0
        self._before: list[_Thrown] = []
        self.note = ""
        """Why nothing moves, for the overlay."""
        self.moved = 0
        """Windows taken so far."""
        self._thread = threading.Thread(target=self._run, name="window-mover", daemon=True)
        self._on_thread = on_thread
        if on_thread:
            self._thread.start()

    def update(self, grip: GripFrame, cursor: tuple[float, float] | None) -> None:
        areas = self._displays() if grip.thrown else ()
        with self._lock:
            if self._closed:
                return
            wish = self._wish
            if not grip.allowed:
                self._end()  # at once, also what was thrown
            elif not grip.holding:
                if wish is None or wish.thrown:
                    pass  # on its way: that ends by itself
                elif grip.thrown and grip.number == wish.number:
                    self._wish = replace(wish, thrown=grip.thrown, areas=areas)
                else:
                    self._end()
            elif wish is None or wish.number != grip.number:
                if cursor is not None and grip.number > self._ended:
                    self._end()
                    self._wish, self._scales = _Wish(grip.number, cursor), (0.0, float("inf"))
            else:
                dx, dy = grip.dx * self._unit, grip.dy * self._unit
                if grip.state == MOVE:
                    # With the cursor itself, which stops at the edge of the screen.
                    dx = dy = 0.0
                    if cursor is not None and self._cursor is not None:
                        dx, dy = cursor[0] - self._cursor[0], cursor[1] - self._cursor[1]
                least, most = self._scales
                self._wish = replace(
                    wish, dx=wish.dx + dx, dy=wish.dy + dy,
                    # Pulling on beyond the limit is not saved up.
                    scale=min(most, max(least, wish.scale * grip.scale)),
                )
            if cursor is not None:
                self._cursor = cursor
            changed = self._wish != wish
            if changed:
                self._lock.notify()
        if changed and not self._on_thread:
            self._carry_out(self._wish)

    def let_go(self) -> None:
        with self._lock:
            self._end()
            self._lock.notify()

    def _displays(self) -> tuple[Frame, ...]:
        try:
            return tuple(self._backend.areas())
        except Exception as exc:
            logger.warning("the displays are not known: %s", exc)
            return ()

    def _end(self) -> None:
        if self._wish is not None:
            self._ended, self._wish = self._wish.number, None

    def _still_wanted(self, wish: _Wish) -> bool:
        """Asked before every call that changes something: the hand may have let go
        while the one before it took its time."""
        with self._lock:
            return self._wish is not None and self._wish.number == wish.number

    def close(self) -> None:
        with self._lock:
            self._closed, self._wish = True, None
            self._lock.notify()
        if self._on_thread:
            self._thread.join(timeout=config.WINDOW_CALL_SECONDS * 4.0)

    # -- on the thread -----------------------------------------------------

    def _run(self) -> None:
        done: _Wish | None = None
        while True:
            with self._lock:
                while not self._closed and self._wish == done:
                    self._lock.wait()
                if self._closed:
                    return
                done = self._wish
            self._carry_out(done)

    def _carry_out(self, wish: _Wish | None) -> None:
        try:
            with self._wrap():
                self._place(wish)
        except Exception as exc:
            # The app is gone or refuses. Nothing is held that would need releasing.
            logger.warning("window could not be moved: %s", exc)
            self._window, self.note = None, _NO_ANSWER
        if wish is not None and wish.thrown:
            self._window = None
            with self._lock:
                if self._wish == wish:
                    self._end()

    def _place(self, wish: _Wish | None) -> None:
        if wish is None:
            self._window = None
            if self.note != _NO_ANSWER:  # that one is to be seen until the next grip
                self.note = ""
            return
        if wish.number != self._number:
            self._number, self._window = wish.number, None
            found = self._backend.find(*wish.at)
            if not self._still_wanted(wish):
                return
            if found is None:
                self.note = "no window here that can be moved"
                return
            self._window, self._start = found
            self._now, self.note = self._start, ""
            size = (self._start.w, self._start.h)
            if any(
                math.dist(size, b.size) > 2.0 for b in self._before if b.window == self._window
            ):
                self._forget(self._window)
            self._scales = scales(self._start, self._geometry)
            self.moved += 1
            self._backend.raise_window(self._window)
        if self._window is None or self._start is None or self._now is None:
            return
        if not self._still_wanted(wish):
            return
        target = placed(self._start, wish.dx, wish.dy, wish.scale, self._geometry)
        if wish.scale != 1.0:
            self._forget(self._window)  # it has a new size of its own
        if wish.thrown and self._throw(wish, target):
            return
        if abs(target.w - self._now.w) >= 1.0 or abs(target.h - self._now.h) >= 1.0:
            w, h = self._backend.resize(self._window, target.w, target.h)
            if not self._still_wanted(wish):
                return
            # It may not have become as large or small as asked: keep its middle.
            target = Frame(
                target.x + (target.w - w) / 2.0, target.y + (target.h - h) / 2.0, w, h
            )
            target = _reachable(target, self._geometry, self._start)
        if abs(target.x - self._now.x) >= 0.5 or abs(target.y - self._now.y) >= 0.5:
            self._backend.move(self._window, target.x, target.y)
        self._now = target

    def _throw(self, wish: _Wish, carried: Frame) -> bool:
        """``carried``: where it was let go, which it may not have reached yet. False:
        there is nowhere to throw it to, so it belongs there."""
        assert self._start is not None
        earlier = next((b.before for b in self._before if b.window == self._window), None)
        if not wish.areas or (wish.thrown == DOWN and earlier is None):
            return False
        if wish.thrown == DOWN:
            assert earlier is not None
            target = on_a_display(earlier, wish.areas)
        else:
            target = thrown_to(wish.thrown, carried, wish.areas)
        # Its size, its place, and its size again: at the old place it may not have been
        # allowed to become so large.
        before = earlier or (self._start if wish.scale == 1.0 else carried)
        w, h = self._backend.resize(self._window, target.w, target.h)
        self._forget(self._window)
        if wish.thrown != DOWN:
            self._remember(before, (w, h))
        for again in (abs(w - target.w) >= 1.0 or abs(h - target.h) >= 1.0, False):
            if not self._still_wanted(wish):
                return True
            # Larger than asked for: against the edge it was thrown to.
            x = target.x + target.w - w if wish.thrown == RIGHT else target.x
            self._backend.move(self._window, x, target.y)
            if not again or not self._still_wanted(wish):
                return True
            w, h = self._backend.resize(self._window, target.w, target.h)
            if wish.thrown != DOWN:
                self._forget(self._window)
                self._remember(before, (w, h))
        return True

    def _remember(self, before: Frame, size: tuple[float, float]) -> None:
        self._before = [*self._before, _Thrown(self._window, before, size)][-_MOST_REMEMBERED:]

    def _forget(self, window: Any) -> None:
        self._before = [b for b in self._before if b.window != window]


def _nearest(frame: Frame, areas: Sequence[Frame]) -> Frame:
    """The display its middle is on, or nearest to."""
    x, y = frame.x + frame.w / 2.0, frame.y + frame.h / 2.0
    return min(areas, key=lambda a: (
        max(a.x - x, x - a.x - a.w, 0.0) + max(a.y - y, y - a.y - a.h, 0.0)
    ))


def on_a_display(frame: Frame, areas: Sequence[Frame]) -> Frame:
    """Moved so far that its title bar can be reached. Its display may be gone."""
    area, keep = _nearest(frame, areas), min(config.WINDOW_KEEP_POINTS, frame.w)
    return replace(
        frame,
        x=min(area.x + area.w - keep, max(area.x + keep - frame.w, frame.x)),
        y=min(area.y + area.h - config.WINDOW_KEEP_POINTS, max(area.y, frame.y)),
    )


def thrown_to(where: str, now: Frame, areas: Sequence[Frame]) -> Frame:
    """Half of the display the window is on, or all of it."""
    area = _nearest(now, areas)
    if where == LEFT:
        return replace(area, w=area.w / 2.0)
    if where == RIGHT:
        return replace(area, x=area.x + area.w / 2.0, w=area.w / 2.0)
    return area


def placed(start: Frame, dx: float, dy: float, scale: float, screen: ScreenGeometry) -> Frame:
    """``start`` moved, and enlarged about its middle, within reason."""
    least, most = scales(start, screen)
    scale = min(most, max(least, scale))
    w, h = start.w * scale, start.h * scale
    return _reachable(
        Frame(start.x + (start.w - w) / 2.0 + dx, start.y + (start.h - h) / 2.0 + dy, w, h),
        screen, start,
    )


def scales(start: Frame, screen: ScreenGeometry) -> tuple[float, float]:
    """How far a window can shrink and grow."""
    return (
        min(1.0, max(config.WINDOW_MIN_WIDTH / start.w, config.WINDOW_MIN_HEIGHT / start.h)),
        max(1.0, min(screen.width / start.w, screen.height / start.h)),
    )


def _reachable(frame: Frame, screen: ScreenGeometry, start: Frame) -> Frame:
    """Part of the title bar stays on the screen, or nobody could get it back. One that
    was further out already may stay there: taking it must not move it."""
    keep = min(config.WINDOW_KEEP_POINTS, frame.w)
    x = min(
        max(screen.max_x - keep, start.x),
        max(min(screen.min_x + keep, start.x + start.w) - frame.w, frame.x),
    )
    y = min(
        max(screen.max_y - config.WINDOW_KEEP_POINTS, start.y),
        max(min(screen.min_y, start.y), frame.y),
    )
    return replace(frame, x=x, y=y)
