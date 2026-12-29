"""With Apple's real frameworks, on a real Mac. Everywhere else these are skipped.

All other tests use stand-ins, so they cannot see a misspelled constant, a changed call or an
answer of another shape. **Nothing is sent**: the two calls that would move the mouse or press
a button are caught, and the events they were given are read instead. No other program's
window is touched.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS")


class _Caught:
    """Quartz, but what would reach the system is kept here."""

    def __init__(self):
        import Quartz

        self._real, self.events, self.warps = Quartz, [], []

    def __getattr__(self, name):
        return getattr(self._real, name)

    def CGEventPost(self, tap, event):
        self.events.append((tap, event))

    def CGWarpMouseCursorPosition(self, point):
        self.warps.append((point.x, point.y))


@pytest.fixture
def quartz(monkeypatch):
    from holocontrol.platform import macos_cursor

    caught = _Caught()
    monkeypatch.setattr(macos_cursor, "_quartz", lambda: caught)
    return caught


def test_the_screen_is_really_read():
    from holocontrol.platform.macos_cursor import read_screen_geometry
    from holocontrol.platform.macos_windows import displays

    screen = read_screen_geometry()
    assert (screen.width, screen.height) != (1000.0, 1000.0)  # what is told when it fails
    assert screen.width >= 640 and screen.height >= 480
    areas = displays()
    assert areas and all(a.w > 0 and a.h > 0 for a in areas)
    first = areas[0]
    assert screen.min_x <= first.x and first.x + first.w <= screen.max_x
    assert screen.min_y <= first.y and first.y + first.h <= screen.max_y


def test_the_cursor_goes_where_it_is_told(quartz):
    from holocontrol.platform.macos_cursor import create_output

    out = create_output()
    x, y = out.current_position_points()
    assert out.geometry.min_x <= x <= out.geometry.max_x
    step = 7.0 if x + 7.0 < out.geometry.max_x else -7.0
    out.move_by(step, 0.0)
    assert quartz.warps == [(pytest.approx(x + step), pytest.approx(y))] and quartz.events == []
    out.move_by(step, 0.0, dragged=True)
    ((tap, event),) = quartz.events
    at = quartz.CGEventGetLocation(event)
    assert tap == quartz.kCGHIDEventTap
    assert quartz.CGEventGetType(event) == quartz.kCGEventLeftMouseDragged
    assert (at.x, at.y) == (pytest.approx(x + step), pytest.approx(y))


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("clicks", [1, 2])
def test_a_button_goes_down_and_up_where_the_cursor_is(quartz, side, clicks):
    from holocontrol.platform import macos_cursor

    out = getattr(macos_cursor, f"MacOS{side}ButtonOutput")()
    here = out.current_position_points()
    getattr(out, f"{side.lower()}_down")(click_state=clicks)
    getattr(out, f"{side.lower()}_up")(click_state=clicks)
    assert not out.disabled
    kinds = [quartz.CGEventGetType(e) for _, e in quartz.events]
    assert kinds == [
        getattr(quartz, f"kCGEvent{side}MouseDown"), getattr(quartz, f"kCGEvent{side}MouseUp")
    ]
    for _, event in quartz.events:
        at = quartz.CGEventGetLocation(event)
        assert (at.x, at.y) == (pytest.approx(here[0], abs=1.0), pytest.approx(here[1], abs=1.0))
        assert quartz.CGEventGetIntegerValueField(event, quartz.kCGMouseEventClickState) == clicks


def test_the_wheel_turns_by_lines_and_no_further_than_allowed(quartz):
    from holocontrol.platform.macos_cursor import MacOSScrollOutput

    out = MacOSScrollOutput(max_lines_per_frame=3)
    out.scroll(2.0, -1.0)
    out.scroll(50.0)
    fields = quartz.kCGScrollWheelEventDeltaAxis1, quartz.kCGScrollWheelEventDeltaAxis2
    turned = [[quartz.CGEventGetIntegerValueField(e, f) for f in fields] for _, e in quartz.events]
    assert turned == [[2, -1], [3, 0]] and not out.disabled


def test_places_and_sizes_survive_the_accessibility_interface():
    """With the real values, but a window made up here."""
    import ApplicationServices

    from holocontrol.platform.macos_windows import MacOSWindows

    kept = {}

    def read(element, name, _):
        return (0, kept[name]) if name in kept else (-25205, None)

    def write(element, name, value):
        kept[name] = value
        return 0

    services = SimpleNamespace(
        AXIsProcessTrusted=lambda: True,
        AXUIElementCreateSystemWide=ApplicationServices.AXUIElementCreateSystemWide,
        AXUIElementSetMessagingTimeout=ApplicationServices.AXUIElementSetMessagingTimeout,
        AXUIElementCopyAttributeValue=read, AXUIElementSetAttributeValue=write,
        AXUIElementIsAttributeSettable=lambda element, name, _: (0, True),
        AXValueCreate=ApplicationServices.AXValueCreate,
        AXValueGetValue=ApplicationServices.AXValueGetValue,
        kAXValueTypeCGPoint=ApplicationServices.kAXValueTypeCGPoint,
        kAXValueTypeCGSize=ApplicationServices.kAXValueTypeCGSize,
    )
    windows = MacOSWindows(services, areas=[])
    windows.move("window", 12.0, -34.5)
    assert windows._pair("window", "AXPosition", services.kAXValueTypeCGPoint, "x", "y") == (12.0, -34.5)
    assert windows.resize("window", 640.0, 480.0) == (640.0, 480.0)


def test_looking_for_a_window_answers_in_the_shape_expected():
    """Only asks, and never for a title. Without the permission it says so."""
    from holocontrol.platform.macos_windows import (
        MacOSWindows,
        WindowPermissionError,
        accessibility_granted,
        memory_pool,
    )

    with memory_pool():
        if not accessibility_granted():
            with pytest.raises(WindowPermissionError):
                MacOSWindows()
            import ApplicationServices as Ax

            system = Ax.AXUIElementCreateSystemWide()
            answer = Ax.AXUIElementCopyElementAtPosition(system, 50.0, 50.0, None)
            assert len(answer) == 2 and isinstance(answer[0], int)
            return
        found = MacOSWindows().find(400.0, 400.0)
        assert found is None or (found[1].w > 0 and found[1].h > 0)


def test_the_status_panel_can_be_shown_and_never_takes_a_click():
    from holocontrol.platform.macos_hud import MacOSHud

    hud = MacOSHud(corner="top-left")
    try:
        assert hud._panel.isVisible() and hud._panel.ignoresMouseEvents()
        hud.update(state="PRESSED", hint="pinching", fps=30.0, control_hand="RIGHT", fire_note="FIRE WATCH: ON")
        assert hud._state_label.stringValue() == "PRESSED"
        assert "30 fps" in hud._hint_label.stringValue()
    finally:
        hud.close()
        hud.close()


def test_the_preview_window_opens_and_closes():
    from holocontrol.vision.debug_view import CvRenderer

    renderer = CvRenderer()
    renderer.show(np.zeros((200, 300, 3), dtype=np.uint8))
    assert renderer.poll_key() in (-1, 255)
    renderer.close()


def test_the_check_names_what_it_finds_on_this_mac():
    from holocontrol.app.check import check_mac, check_program

    names = {f.what: f for f in (*check_program(), *check_mac())}
    assert len(names) >= 4
    assert all(isinstance(f.detail, str) for f in names.values())


def test_how_long_letters_take_here():
    """A long note once took 2.4 s on a Mac and 0.1 s elsewhere."""
    import time

    from holocontrol.vision import letters

    letters.width("a", 14)
    for text in ("x" * 200_000, "ab " * 60_000):
        began = time.perf_counter()
        letters.wrapped(text, 14, 200)
        assert time.perf_counter() - began < 0.5
