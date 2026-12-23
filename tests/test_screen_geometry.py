"""``read_screen_geometry`` against a fake AppKit; no display or macOS needed.

Cocoa's global space has its origin at the bottom-left of the PRIMARY display
(``NSScreen.screens()[0]``).  ``NSScreen.mainScreen()`` is the display with the
keyboard focus, so the desktop bounds must not depend on it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from holocontrol.platform import macos_cursor
from holocontrol.platform.base import ScreenGeometry


def _screen(x: float, y: float, width: float, height: float) -> SimpleNamespace:
    frame = SimpleNamespace(
        origin=SimpleNamespace(x=x, y=y),
        size=SimpleNamespace(width=width, height=height),
    )
    return SimpleNamespace(frame=lambda: frame)


def _use_screens(monkeypatch, screens, focused) -> None:
    ns_screen = SimpleNamespace(screens=lambda: screens, mainScreen=lambda: focused)
    monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
    monkeypatch.setattr(
        macos_cursor, "_appkit", lambda: SimpleNamespace(NSScreen=ns_screen)
    )


@pytest.mark.parametrize("focused", [0, 1])
def test_bounds_do_not_depend_on_the_focused_display(monkeypatch, focused):
    # A 1512x982 primary and a taller 1920x1200 display to its right, bottom
    # edges aligned: the second one reaches 218 points above the primary's top.
    screens = [_screen(0.0, 0.0, 1512.0, 982.0), _screen(1512.0, 0.0, 1920.0, 1200.0)]
    _use_screens(monkeypatch, screens, screens[focused])

    assert macos_cursor.read_screen_geometry() == ScreenGeometry(
        origin_x=0.0, origin_y=-218.0, width=3432.0, height=1200.0
    )


def test_no_screens_falls_back_to_bounded_geometry(monkeypatch):
    _use_screens(monkeypatch, [], None)

    assert macos_cursor.read_screen_geometry() == ScreenGeometry(
        origin_x=0.0, origin_y=0.0, width=1000.0, height=1000.0
    )
