"""The limits of the real cursor, with a stand-in for AppKit."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from holocontrol.platform import macos_cursor
from holocontrol.platform.base import ScreenGeometry


def _screen(x, y, w, h):
    frame = SimpleNamespace(
        origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h)
    )
    return SimpleNamespace(frame=lambda: frame)


def _read(monkeypatch, screens, focus):
    kit = SimpleNamespace(NSScreen=SimpleNamespace(screens=lambda: screens, mainScreen=lambda: focus))
    monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
    monkeypatch.setattr(macos_cursor, "_appkit", lambda: kit)
    return macos_cursor.read_screen_geometry()


@pytest.mark.parametrize("focus", [0, 1])
def test_the_limits_do_not_depend_on_which_display_has_the_focus(monkeypatch, focus):
    # A laptop of 900 points and, to its right, a display of 1440 whose bottom is level.
    screens = [_screen(0, 0, 1440, 900), _screen(1440, 0, 2560, 1440)]
    assert _read(monkeypatch, screens, screens[focus]) == ScreenGeometry(0.0, -540.0, 4000.0, 1440.0)


def test_one_display_and_none(monkeypatch):
    only = _screen(0, 0, 1512, 982)
    assert _read(monkeypatch, [only], only) == ScreenGeometry(0.0, 0.0, 1512.0, 982.0)
    assert _read(monkeypatch, [], None).width == 1000.0  # the bounded fallback
