"""Other programs' windows on macOS, through the Accessibility interface.

The only module that uses it. It asks which window is at a point, whether it can be
moved, and where and how large it is; and it sets those. **It reads no title, no
content and nothing else about the app.** It needs the Accessibility permission, as
clicking does. Imported only behind ``--real-windows``.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

from holocontrol import config
from holocontrol.platform.macos_cursor import MacOSUnsupportedError, is_macos
from holocontrol.platform.window_mover import Frame

_OK = 0


class WindowPermissionError(RuntimeError):
    """The Accessibility permission is missing."""


def _services() -> Any:
    if not is_macos():
        raise MacOSUnsupportedError("windows can only be moved on macOS")
    import ApplicationServices

    return ApplicationServices


def accessibility_granted() -> bool:
    """Whether this program may click and move windows. Only asks; no prompt."""
    return bool(_services().AXIsProcessTrusted())


def displays() -> list[Frame]:
    """Every display without its menu bar and Dock, y down from the top of the first."""
    import AppKit

    screens = list(AppKit.NSScreen.screens() or ())
    if not screens:
        return []
    top = float(screens[0].frame().size.height)
    out = []
    for screen in screens:
        f = screen.visibleFrame()
        w, h = float(f.size.width), float(f.size.height)
        out.append(Frame(float(f.origin.x), top - float(f.origin.y) - h, w, h))
    return out


def memory_pool() -> Any:
    """A context for each round on a thread that is not the main one."""
    import objc

    return objc.autorelease_pool()


class MacOSWindows:
    """A ``WindowBackend``."""

    def __init__(self, services: Any = None, areas: list[Frame] | None = None) -> None:
        self._ax = services if services is not None else _services()
        if not self._ax.AXIsProcessTrusted():
            raise WindowPermissionError(
                "moving windows needs the Accessibility permission for the terminal: "
                "System Settings > Privacy & Security > Accessibility"
            )
        self._system = self._ax.AXUIElementCreateSystemWide()
        self._areas = areas if services is None or areas is not None else []
        # An app that hangs must not hold us up for the usual six seconds.
        self._ax.AXUIElementSetMessagingTimeout(self._system, config.WINDOW_CALL_SECONDS)

    def find(self, x: float, y: float) -> tuple[Any, Frame] | None:
        error, element = self._ax.AXUIElementCopyElementAtPosition(self._system, x, y, None)
        if error != _OK or element is None:
            return None
        window = element if self._get(element, "AXRole") == "AXWindow" else self._get(element, "AXWindow")
        if window is None:
            return None
        error, owner = self._ax.AXUIElementGetPid(window, None)
        if error != _OK or owner == os.getpid():
            return None  # our own preview: AppKit wants those moved on the main thread
        self._ax.AXUIElementSetMessagingTimeout(window, config.WINDOW_CALL_SECONDS)
        if self._get(window, "AXFullScreen") or not self._can_set(window, "AXPosition"):
            return None
        place = self._pair(window, "AXPosition", self._ax.kAXValueTypeCGPoint, "x", "y")
        size = self._pair(window, "AXSize", self._ax.kAXValueTypeCGSize, "width", "height")
        if place is None or size is None or min(size) < 1.0:
            return None
        return window, Frame(*place, *size)

    def areas(self) -> list[Frame]:
        """On the main thread only: AppKit is asked for the displays."""
        return displays() if self._areas is None else self._areas

    def raise_window(self, window: Any) -> None:
        with contextlib.suppress(Exception):
            self._ax.AXUIElementPerformAction(window, "AXRaise")

    def move(self, window: Any, x: float, y: float) -> None:
        self._set(window, "AXPosition", self._ax.kAXValueTypeCGPoint, (x, y))

    def resize(self, window: Any, w: float, h: float) -> tuple[float, float]:
        if self._can_set(window, "AXSize"):
            self._set(window, "AXSize", self._ax.kAXValueTypeCGSize, (w, h))
        got = self._pair(window, "AXSize", self._ax.kAXValueTypeCGSize, "width", "height")
        return got if got is not None else (w, h)

    # -- the interface itself ----------------------------------------------

    def _get(self, element: Any, name: str) -> Any:
        error, value = self._ax.AXUIElementCopyAttributeValue(element, name, None)
        return value if error == _OK else None

    def _can_set(self, element: Any, name: str) -> bool:
        error, can = self._ax.AXUIElementIsAttributeSettable(element, name, None)
        return error == _OK and bool(can)

    def _pair(
        self, element: Any, name: str, kind: int, first: str, second: str
    ) -> tuple[float, float] | None:
        value = self._get(element, name)
        if value is None:
            return None
        ok, pair = self._ax.AXValueGetValue(value, kind, None)
        return (float(getattr(pair, first)), float(getattr(pair, second))) if ok else None

    def _set(self, element: Any, name: str, kind: int, pair: tuple[float, float]) -> None:
        value = self._ax.AXValueCreate(kind, pair)
        error = self._ax.AXUIElementSetAttributeValue(element, name, value)
        if error != _OK:
            raise RuntimeError(f"{name} refused (error {error})")
