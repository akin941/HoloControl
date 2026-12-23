"""macOS cursor output backend (Phase 4.0) -- the ONLY OS input code.

Moves the real macOS cursor via Quartz / CoreGraphics ``CGEvent``.  No clicks,
no key events, no drag, no scroll.  Quartz is imported lazily and guarded so
that importing this module never fails on a non-macOS host and so that a
normal (virtual) HoloControl session never touches the Accessibility system.

Uses ``CGWarpMouseCursorPosition`` to apply the delta: it warps the cursor to
an absolute logical position (the current one plus the delta, clamped to the
desktop bounds) in exactly one call, with no button state.

Coordinate model (verified at runtime on the target machine):

* ``CGEventGetLocation`` returns logical points in the global display space,
  origin at the TOP-LEFT of the primary display, y increasing downward.
* ``NSScreen.frame()`` returns logical points; ``backingScaleFactor()`` is the
  Retina scale (2.0 on the 1512x982 target).  The desktop bounds are the union
  of all ``NSScreen`` frames converted into that CG (top-left, y-down) space.

The backend talks exclusively in logical points (never physical pixels), so
Retina scaling is handled by CoreGraphics itself.
"""

from __future__ import annotations

import math

from holocontrol.platform.base import ScreenGeometry


def _quartz():
    import Quartz  # lazy: pyobjc-framework-quartz
    return Quartz


def _appkit():
    import AppKit  # lazy: pyobjc-framework-cocoa
    return AppKit


def is_macos() -> bool:
    import sys

    return sys.platform == "darwin"


class MacOSPermissionError(RuntimeError):
    """Cursor control requested but Accessibility (TCC) is unavailable."""


class MacOSUnsupportedError(RuntimeError):
    """Cursor control requested on a non-macOS host."""


def read_screen_geometry() -> ScreenGeometry:
    """Return the unified desktop bounds in CG logical points (y-down).

    CGEvent space has its origin at the TOP-LEFT of the primary display and y
    increasing downward, whereas ``NSScreen.frame()`` is bottom-up.  The
    conversion from an NS frame ``(origin=(ox, oy), size=(w, h))`` to CG is::

        cg_x = ox
        cg_y_top    = primary_height - (oy + h)
        cg_y_bottom = primary_height - oy

    The returned bounds are the union over all screens, so multi-monitor
    setups behave deterministically (a single global coordinate space).  On
    failure returns a fallback primary-only geometry.
    """
    if not is_macos():
        raise MacOSUnsupportedError("macOS cursor output is only available on macOS")
    AppKit = _appkit()
    try:
        screens = list(AppKit.NSScreen.screens() or ())
        if not screens:
            raise RuntimeError("no screens reported")
        # The first one is the primary display, where the coordinates begin.
        # ``mainScreen`` is another thing: the one that has the keyboard focus.
        primary_height = screens[0].frame().size.height
        min_x = max_x = min_y = max_y = None
        for s in screens:
            f = s.frame()
            cx0 = f.origin.x
            cx1 = f.origin.x + f.size.width
            cy_top = primary_height - (f.origin.y + f.size.height)
            cy_bottom = primary_height - f.origin.y
            min_x = cx0 if min_x is None else min(min_x, cx0)
            max_x = cx1 if max_x is None else max(max_x, cx1)
            min_y = cy_top if min_y is None else min(min_y, cy_top)
            max_y = cy_bottom if max_y is None else max(max_y, cy_bottom)
        if min_x is None or min_y is None or max_x is None or max_y is None:
            raise RuntimeError("no screens reported")
        return ScreenGeometry(
            origin_x=min_x,
            origin_y=min_y,
            width=max_x - min_x,
            height=max_y - min_y,
        )
    except Exception:
        # Fallback: bounded primary-only geometry so the cursor still clamps
        # rather than running away.  The caller reports this.
        return ScreenGeometry(origin_x=0.0, origin_y=0.0, width=1000.0, height=1000.0)


def check_cursor_permission() -> bool:
    """Best-effort check that cursor interaction is possible on this host.

    Movement via ``CGWarpMouseCursorPosition`` does NOT require Accessibility
    permission (verified at runtime: warp works without TCC).  This probe
    therefore only verifies that the current mouse location is readable and
    that a warp to the same location leaves the cursor stable.  It returns
    True in the normal, expected case.
    """
    if not is_macos():
        return False
    Quartz = _quartz()
    try:
        before = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        Quartz.CGWarpMouseCursorPosition(Quartz.CGPointMake(before.x, before.y))
        after = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        return abs(after.x - before.x) < 2.0 and abs(after.y - before.y) < 2.0
    except Exception:
        return False


class MacOSCursorOutput:
    """macOS cursor movement backend.

    * Button UP   -> ``move_by`` warps via ``CGWarpMouseCursorPosition`` (no
      generated event; sufficient for plain pointer motion, Phase 4.0).
    * Button DOWN -> ``move_by(dragged=True)`` posts a
      ``kCGEventLeftMouseDragged`` event at the new position, which is what
      target applications require to see a native left-button drag
      (Phase 4.2.1).  ``CGWarpMouseCursorPosition`` moves the pointer WITHOUT
      generating events and is therefore insufficient for dragging.

    All positions are the same global logical-point (top-left, y-down) space
    validated in Phase 4.0.1; the delta->target math is shared by both paths
    (no second coordinate mapping).
    """

    def __init__(self, geometry: ScreenGeometry | None = None) -> None:
        if not is_macos():
            raise MacOSUnsupportedError("macOS cursor output is only available on macOS")
        self._Quartz = _quartz()
        self.geometry = geometry if geometry is not None else read_screen_geometry()
        self._closed = False
        self._src = None

    # -- CursorOutput ----------------------------------------------------

    def current_position_points(self) -> tuple[float, float]:
        # NOTE: CGEventGetLocation(None) returns (0,0); the API requires a
        # valid event.  CGEventCreate(None) yields the real current location.
        p = self._Quartz.CGEventGetLocation(self._Quartz.CGEventCreate(None))
        return (float(p.x), float(p.y))

    def move_by(self, dx_points: float, dy_points: float, *, dragged: bool = False) -> None:
        """Move the cursor by (dx, dy); post a dragged event if ``dragged``."""
        if self._closed:
            return
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        x, y = self.current_position_points()
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        if nx == x and ny == y:
            return  # already at the bound; no event
        point = self._Quartz.CGPointMake(nx, ny)
        if dragged:
            if self._src is None:
                self._src = self._Quartz.CGEventSourceCreate(
                    self._Quartz.kCGEventSourceStateHIDSystemState
                )
            event = self._Quartz.CGEventCreateMouseEvent(
                self._src, self._Quartz.kCGEventLeftMouseDragged, point,
                self._Quartz.kCGMouseButtonLeft,
            )
            if event is None:
                return
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        else:
            self._Quartz.CGWarpMouseCursorPosition(point)

    def warp_to(self, x_points: float, y_points: float) -> None:
        """Absolute warp, clamped to the desktop.  No button event is posted."""
        if self._closed:
            return
        if not (math.isfinite(x_points) and math.isfinite(y_points)):
            return
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y_points))
        self._Quartz.CGWarpMouseCursorPosition(self._Quartz.CGPointMake(nx, ny))

    def close(self) -> None:
        self._closed = True


class MacOSRightButtonOutput:
    """macOS RIGHT MOUSE BUTTON backend (T19), modelled on
    ``MacOSLeftButtonOutput`` but using ``kCGEventRightMouseDown`` /
    ``kCGEventRightMouseUp`` / ``kCGMouseButtonRight``.

    There is no right-drag path: a right click is a press and a release at
    one point, and this module posts no dragged event for the right button
    at all (a right-drag context menu is not a thing this project needs).
    ``click_state`` is accepted for
    interface parity with the left backend (so the caller can release both
    channels through one uniform ``up(click_state)`` call) but T19 never
    posts a right-click double: every down/up pair uses 1.
    """

    def __init__(self) -> None:
        if not is_macos():
            raise MacOSUnsupportedError("macOS button output is only available on macOS")
        self._Quartz = _quartz()
        self._src = self._Quartz.CGEventSourceCreate(
            self._Quartz.kCGEventSourceStateHIDSystemState
        )
        self._disabled = False

    @property
    def disabled(self) -> bool:
        return self._disabled

    def current_position_points(self) -> tuple[float, float]:
        p = self._Quartz.CGEventGetLocation(self._Quartz.CGEventCreate(None))
        return (float(p.x), float(p.y))

    def right_down(self, click_state: int = 1) -> None:
        if self._disabled:
            return
        x, y = self.current_position_points()
        point = self._Quartz.CGPointMake(x, y)
        event = self._Quartz.CGEventCreateMouseEvent(
            self._src, self._Quartz.kCGEventRightMouseDown, point,
            self._Quartz.kCGMouseButtonRight,
        )
        if event is None:
            self._disabled = True
            return
        self._Quartz.CGEventSetIntegerValueField(
            event, self._Quartz.kCGMouseEventClickState, int(click_state)
        )
        try:
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        except Exception:
            self._disabled = True
            raise

    def right_up(self, click_state: int = 1) -> None:
        # Also when switched off: a button that is down has to come up, and the caller
        # asks only for one whose DOWN went out.
        x, y = self.current_position_points()
        point = self._Quartz.CGPointMake(x, y)
        event = self._Quartz.CGEventCreateMouseEvent(
            self._src, self._Quartz.kCGEventRightMouseUp, point,
            self._Quartz.kCGMouseButtonRight,
        )
        if event is None:
            self._disabled = True
            raise RuntimeError("macOS made no event to release the button with")
        self._Quartz.CGEventSetIntegerValueField(
            event, self._Quartz.kCGMouseEventClickState, int(click_state)
        )
        try:
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        except Exception:
            self._disabled = True
            raise

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True


class MacOSScrollOutput:
    """macOS scroll wheel backend (T20).

    Posts a scroll event via ``CGEventCreateScrollWheelEvent`` with
    ``kCGScrollEventUnitLine`` -- line units, not pixels, matching how a
    real scroll wheel/two-finger trackpad gesture is reported. Follows the
    existing backend pattern exactly: lazy Quartz import, a ``disable()``
    latch, no retry after a failure.

    There is no "stuck scroll" the way a held button can get stuck open --
    a scroll event is fire-and-forget, nothing stays "down" -- but there is
    a runaway: a caller bug that failed to cap its delta could fling a
    document hundreds of lines in one event. The cap is enforced here too
    (defence in depth), not only in ``platform.scroll.ScrollController``.
    """

    def __init__(self, *, max_lines_per_frame: float) -> None:
        if not is_macos():
            raise MacOSUnsupportedError("macOS scroll output is only available on macOS")
        self._Quartz = _quartz()
        self._max_lines = max(0.0, float(max_lines_per_frame))
        self._disabled = False

    @property
    def disabled(self) -> bool:
        return self._disabled

    def scroll(self, lines_y: float, lines_x: float = 0.0) -> None:
        """Post one scroll wheel event. Line units, not pixels."""
        if self._disabled:
            return
        if not (math.isfinite(lines_y) and math.isfinite(lines_x)):
            return
        # Defence in depth: independently enforce the same cap the pure
        # controller already applies, so a future caller bug cannot fling
        # the page even if it forgets to clamp its own delta.
        lines_y = max(-self._max_lines, min(self._max_lines, lines_y))
        lines_x = max(-self._max_lines, min(self._max_lines, lines_x))
        if lines_y == 0.0 and lines_x == 0.0:
            return
        event = self._Quartz.CGEventCreateScrollWheelEvent(
            None,
            self._Quartz.kCGScrollEventUnitLine,
            2,  # wheelCount: vertical + horizontal
            round(lines_y),
            round(lines_x),
        )
        if event is None:
            self._disabled = True
            return
        try:
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        except Exception:
            self._disabled = True
            raise

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True


def create_output(geometry: ScreenGeometry | None = None) -> MacOSCursorOutput:
    """Construct the macOS backend.

    Movement via CGWarpMouseCursorPosition does not require Accessibility
    permission, so no TCC gate is applied here.  The permission status is
    still available via ``check_cursor_permission()`` for diagnostics.
    """
    if not is_macos():
        raise MacOSUnsupportedError("macOS cursor output is only available on macOS")
    return MacOSCursorOutput(geometry=geometry)


class MacOSLeftButtonOutput:
    """macOS LEFT MOUSE BUTTON backend (Phase 4.2) -- real button semantics.

    Exposes explicit ``left_down()`` and ``left_up()``, each posting a single
    ``CGEventCreateMouseEvent`` at the CURRENT cursor location (read at
    emission time).  The caller's ``ButtonController`` guarantees no duplicate
    DOWN/UP; this backend is a thin, button-only transport.

    Safety (stuck-button prevention is the caller's job in coordination with
    ``force_up``): ``left_up()`` is best-effort and idempotent from the OS
    perspective; the caller also drives a single emergency UP on any
    hand-loss / shutdown / mapping-error / disable path.

    clickState (Phase 4.2.3): ``left_down``/``left_up`` accept a
    ``click_state`` argument (default 1) that sets ``kCGMouseEventClickState``
    on the event (1 = single, 2 = double).  The caller's
    ``ClickSequenceTracker`` supplies 2 only for a gesture-qualified second
    pinch, so macOS natively promotes it to a double-click without any special
    gesture.
    """

    def __init__(self) -> None:
        if not is_macos():
            raise MacOSUnsupportedError("macOS button output is only available on macOS")
        self._Quartz = _quartz()
        self._src = self._Quartz.CGEventSourceCreate(
            self._Quartz.kCGEventSourceStateHIDSystemState
        )
        self._disabled = False

    @property
    def disabled(self) -> bool:
        return self._disabled

    def current_position_points(self) -> tuple[float, float]:
        p = self._Quartz.CGEventGetLocation(self._Quartz.CGEventCreate(None))
        return (float(p.x), float(p.y))

    def left_down(self, click_state: int = 1) -> None:
        if self._disabled:
            return
        x, y = self.current_position_points()
        point = self._Quartz.CGPointMake(x, y)
        event = self._Quartz.CGEventCreateMouseEvent(
            self._src, self._Quartz.kCGEventLeftMouseDown, point,
            self._Quartz.kCGMouseButtonLeft,
        )
        if event is None:
            self._disabled = True
            return
        self._Quartz.CGEventSetIntegerValueField(
            event, self._Quartz.kCGMouseEventClickState, int(click_state)
        )
        try:
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        except Exception:
            self._disabled = True
            raise

    def left_up(self, click_state: int = 1) -> None:
        # Also when switched off: a button that is down has to come up, and the caller
        # asks only for one whose DOWN went out.
        x, y = self.current_position_points()
        point = self._Quartz.CGPointMake(x, y)
        event = self._Quartz.CGEventCreateMouseEvent(
            self._src, self._Quartz.kCGEventLeftMouseUp, point,
            self._Quartz.kCGMouseButtonLeft,
        )
        if event is None:
            self._disabled = True
            raise RuntimeError("macOS made no event to release the button with")
        self._Quartz.CGEventSetIntegerValueField(
            event, self._Quartz.kCGMouseEventClickState, int(click_state)
        )
        try:
            self._Quartz.CGEventPost(self._Quartz.kCGHIDEventTap, event)
        except Exception:
            self._disabled = True
            raise

    def disable(self) -> None:
        self._disabled = True

    def close(self) -> None:
        self._disabled = True
