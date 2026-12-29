"""Tests for T21's macOS HUD -- the pure parts only, so this file passes on
a machine with no display (CI, this repo's own test runs) and never imports
AppKit at module level.
"""

from __future__ import annotations

import subprocess
import sys

import pytest


def test_hud_import_does_not_import_appkit_at_module_level():
    # In a program of its own: on a Mac AppKit cannot be loaded a second time.
    code = "import sys, holocontrol.platform.macos_hud; sys.exit('AppKit' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0


def test_hud_geometry_for_each_corner():
    from holocontrol.platform.macos_hud import hud_frame_for_corner

    w, h, margin = 220.0, 70.0, 16.0
    screen_w, screen_h = 1920.0, 1080.0

    x, y, fw, fh = hud_frame_for_corner("top-right", screen_w, screen_h, width=w, height=h, margin=margin)
    assert (fw, fh) == (w, h)
    assert x == screen_w - w - margin
    assert y == screen_h - h - margin

    x, y, _, _ = hud_frame_for_corner("top-left", screen_w, screen_h, width=w, height=h, margin=margin)
    assert x == margin
    assert y == screen_h - h - margin

    x, y, _, _ = hud_frame_for_corner("bottom-right", screen_w, screen_h, width=w, height=h, margin=margin)
    assert x == screen_w - w - margin
    assert y == margin

    x, y, _, _ = hud_frame_for_corner("bottom-left", screen_w, screen_h, width=w, height=h, margin=margin)
    assert x == margin
    assert y == margin

    with pytest.raises(ValueError):
        hud_frame_for_corner("center", screen_w, screen_h)


def test_hud_close_is_idempotent():
    from holocontrol.platform.macos_hud import MacOSHud

    hud = MacOSHud.__new__(MacOSHud)  # bypass __init__ (needs AppKit/a display)
    hud._closed = False
    calls = []

    class _FakePanel:
        def close(self):
            calls.append("closed")

    hud._panel = _FakePanel()
    hud.close()
    hud.close()  # must not raise, must not double-close
    assert calls == ["closed"]


def test_hud_never_enables_mouse_events():
    import re

    with open("src/holocontrol/platform/macos_hud.py") as f:
        src = f.read()
    calls = re.findall(r"setIgnoresMouseEvents_\((\w+)\)", src)
    assert calls == ["True"]
