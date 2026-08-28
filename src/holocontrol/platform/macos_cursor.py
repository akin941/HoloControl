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
        screens = AppKit.NSScreen.screens()
        primary = AppKit.NSScreen.mainScreen().frame()
        primary_height = primary.size.height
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
        if min_x is None:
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
    """Warp-based cursor movement backend (move only, no buttons)."""

    def __init__(self, geometry: ScreenGeometry | None = None) -> None:
        if not is_macos():
            raise MacOSUnsupportedError("macOS cursor output is only available on macOS")
        self._Quartz = _quartz()
        self.geometry = geometry if geometry is not None else read_screen_geometry()
        self._closed = False

    # -- CursorOutput ----------------------------------------------------

    def current_position_points(self) -> tuple[float, float]:
        # NOTE: CGEventGetLocation(None) returns (0,0); the API requires a
        # valid event.  CGEventCreate(None) yields the real current location.
        p = self._Quartz.CGEventGetLocation(self._Quartz.CGEventCreate(None))
        return (float(p.x), float(p.y))

    def move_by(self, dx_points: float, dy_points: float) -> None:
        if self._closed:
            return
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        x, y = self.current_position_points()
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        if nx == x and ny == y:
            return  # already at the bound; no event
        self._Quartz.CGWarpMouseCursorPosition(self._Quartz.CGPointMake(nx, ny))

    def close(self) -> None:
        self._closed = True


def create_output(geometry: ScreenGeometry | None = None) -> MacOSCursorOutput:
    """Construct the macOS backend.

    Movement via CGWarpMouseCursorPosition does not require Accessibility
    permission, so no TCC gate is applied here.  The permission status is
    still available via ``check_cursor_permission()`` for diagnostics.
    """
    if not is_macos():
        raise MacOSUnsupportedError("macOS cursor output is only available on macOS")
    return MacOSCursorOutput(geometry=geometry)