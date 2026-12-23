"""Real windows: placing them, their thread, and the macOS calls (against a fake)."""

from __future__ import annotations

import ast
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from holocontrol import config
from holocontrol.app.cli import main
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.gestures.two_hands import DOWN, IDLE, LEFT, MOVE, RIGHT, STRETCH, UP, GripFrame
from holocontrol.platform.base import ScreenGeometry
from holocontrol.platform.macos_windows import MacOSWindows, WindowPermissionError
from holocontrol.platform.window_mover import Frame, WindowMover, placed

SCREEN = ScreenGeometry(origin_x=-500.0, origin_y=0.0, width=2000.0, height=900.0)


class FakeWindows:
    def __init__(self, frame=Frame(100.0, 100.0, 400.0, 300.0)):
        self.frame, self.calls, self.least = frame, [], (0.0, 0.0)

    def find(self, x, y):
        self.calls.append(("find", x, y))
        f = self.frame
        return ("w", f) if f.x <= x <= f.x + f.w and f.y <= y <= f.y + f.h else None

    def areas(self):
        return [Frame(0.0, 25.0, 1500.0, 800.0), Frame(-500.0, 0.0, 500.0, 900.0)]

    def raise_window(self, window):
        self.calls.append(("raise",))

    def move(self, window, x, y):
        self.calls.append(("move", x, y))
        self.frame = Frame(x, y, self.frame.w, self.frame.h)

    def resize(self, window, w, h):
        w, h = max(w, self.least[0]), max(h, self.least[1])
        self.calls.append(("resize", w, h))
        self.frame = Frame(self.frame.x, self.frame.y, w, h)
        return w, h


def _mover(windows, **options):
    return WindowMover(windows, SCREEN, 1000.0, on_thread=False, **options)


# -- placing -------------------------------------------------------------------


def test_a_window_is_taken_raised_carried_and_left():
    windows = FakeWindows()
    mover = _mover(windows)
    mover.update(GripFrame(MOVE, 1), (150.0, 120.0))
    assert windows.calls == [("find", 150.0, 120.0), ("raise",)]
    mover.update(GripFrame(MOVE, 1, dx=0.05, dy=0.02), (200.0, 140.0))
    mover.update(GripFrame(MOVE, 1, dx=0.05), (250.0, 140.0))
    # It goes where the cursor goes, not where the hand would push it.
    assert (windows.frame.x, windows.frame.y) == pytest.approx((200.0, 120.0))
    mover.update(GripFrame(IDLE, 1), (250.0, 140.0))
    calls = len(windows.calls)
    mover.update(GripFrame(IDLE, 1), (300.0, 140.0))
    assert len(windows.calls) == calls and mover.moved == 1


def test_stretching_keeps_its_middle_and_its_shape():
    windows = FakeWindows()
    mover = _mover(windows)
    mover.update(GripFrame(STRETCH, 1), (150.0, 120.0))
    for _ in range(5):
        mover.update(GripFrame(STRETCH, 1, scale=1.05), (150.0, 120.0))
    f = windows.frame
    assert f.w == pytest.approx(400.0 * 1.05**5) and f.w / f.h == pytest.approx(4.0 / 3.0)
    assert (f.x + f.w / 2.0, f.y + f.h / 2.0) == pytest.approx((300.0, 250.0))


def test_an_app_with_its_own_smallest_size_still_keeps_the_middle():
    windows = FakeWindows()
    windows.least = (380.0, 290.0)
    mover = _mover(windows)
    mover.update(GripFrame(STRETCH, 1), (150.0, 120.0))
    for _ in range(10):
        mover.update(GripFrame(STRETCH, 1, scale=0.9), (150.0, 120.0))
    f = windows.frame
    assert (f.w, f.h) == (380.0, 290.0)
    assert (f.x + f.w / 2.0, f.y + f.h / 2.0) == pytest.approx((300.0, 250.0))


def test_where_there_is_no_window_it_says_so_and_does_nothing():
    windows = FakeWindows()
    mover = _mover(windows)
    for _ in range(5):
        mover.update(GripFrame(MOVE, 1, dx=0.1), (900.0, 800.0))
    assert windows.calls == [("find", 900.0, 800.0)] and "no window" in mover.note
    mover.update(GripFrame(IDLE, 1), (900.0, 800.0))
    assert mover.note == ""


def test_it_always_stays_within_reach():
    pick = np.random.default_rng(0)
    for _ in range(500):
        start = Frame(*pick.uniform(-400, 800, 2), *pick.uniform(60, 3000, 2))
        start = Frame(start.x, abs(start.y), start.w, start.h)
        f = placed(start, *pick.uniform(-5000, 5000, 2), pick.uniform(0.01, 50.0), SCREEN)
        seen = min(f.x + f.w, SCREEN.max_x) - max(f.x, SCREEN.min_x)
        assert seen >= min(config.WINDOW_KEEP_POINTS, f.w) - 1e-6
        assert SCREEN.min_y <= f.y <= SCREEN.max_y - config.WINDOW_KEEP_POINTS
        assert f.w > 0.0 and f.w <= max(start.w, SCREEN.width) + 1e-6


def test_one_partly_outside_stays_there_when_it_is_taken():
    windows = FakeWindows(Frame(SCREEN.min_x - 380.0, 300.0, 400.0, 300.0))
    mover = _mover(windows)
    mover.update(GripFrame(MOVE, 1), (SCREEN.min_x + 5.0, 310.0))
    mover.update(GripFrame(MOVE, 1), (SCREEN.min_x + 5.0, 310.0))
    assert not any(c[0] == "move" for c in windows.calls)


def test_pulling_beyond_the_limit_is_not_saved_up():
    windows = FakeWindows()
    mover = _mover(windows)
    mover.update(GripFrame(STRETCH, 1), (150.0, 120.0))
    for _ in range(60):
        mover.update(GripFrame(STRETCH, 1, scale=1.1), (150.0, 120.0))
    largest = windows.frame.w
    mover.update(GripFrame(STRETCH, 1, scale=0.9), (150.0, 120.0))
    assert windows.frame.w == pytest.approx(largest * 0.9)


def test_a_frame_without_a_cursor_does_not_send_it_back():
    windows = FakeWindows()
    mover = _mover(windows)
    mover.update(GripFrame(MOVE, 1), (150.0, 120.0))
    mover.update(GripFrame(MOVE, 1), (450.0, 120.0))
    mover.update(GripFrame(MOVE, 1), None)
    mover.update(GripFrame(MOVE, 1), (460.0, 120.0))
    assert windows.frame.x == pytest.approx(410.0)
    mover.let_go()
    mover.update(GripFrame(MOVE, 1), (600.0, 120.0))  # the same grip does not come back
    assert windows.frame.x == pytest.approx(410.0)


# -- the thread --------------------------------------------------------------------


class SlowWindows(FakeWindows):
    def __init__(self):
        super().__init__()
        self.go = threading.Event()

    def move(self, window, x, y):
        self.go.wait(5.0)
        super().move(window, x, y)


def _until(check):
    for _ in range(400):
        if check():
            return
        time.sleep(0.005)
    raise AssertionError("did not happen")


def test_an_app_that_hangs_does_not_hold_up_the_hands():
    windows = SlowWindows()
    mover = WindowMover(windows, SCREEN, 1000.0)
    mover.update(GripFrame(MOVE, 1), (150.0, 120.0))
    _until(lambda: ("raise",) in windows.calls)
    began = time.perf_counter()
    for i in range(100):
        mover.update(GripFrame(MOVE, 1), (151.0 + i, 120.0))
    assert time.perf_counter() - began < 0.1
    windows.go.set()
    _until(lambda: windows.frame.x == pytest.approx(200.0))
    # Not one call for every frame: only the newest place counts.
    assert sum(c[0] == "move" for c in windows.calls) <= 3
    mover.close()
    mover.update(GripFrame(MOVE, 2), (210.0, 120.0))
    assert not mover._thread.is_alive()


@pytest.mark.parametrize("slow", ["find", "resize"])
def test_after_letting_go_nothing_more_is_done(slow):
    windows, go = FakeWindows(), threading.Event()
    real = getattr(windows, slow)

    def waits(*args):
        result = real(*args)
        go.wait(5.0)
        return result

    setattr(windows, slow, waits)
    mover = WindowMover(windows, SCREEN, 1000.0)
    mover.update(GripFrame(STRETCH, 1), (150.0, 120.0))
    if slow == "resize":
        _until(lambda: ("raise",) in windows.calls)
        mover.update(GripFrame(STRETCH, 1, dx=0.1, scale=1.1), (150.0, 120.0))
    _until(lambda: any(c[0] == slow for c in windows.calls))
    mover.update(GripFrame(IDLE, 1), (150.0, 120.0))
    go.set()
    mover.close()
    done = [c[0] for c in windows.calls]
    assert done[-1] == slow


def test_an_app_that_fails_is_let_go_and_the_next_one_works():
    windows = FakeWindows()
    mover = _mover(windows)
    mover.update(GripFrame(MOVE, 1), (150.0, 120.0))
    windows.move = lambda *a: (_ for _ in ()).throw(RuntimeError("gone"))
    mover.update(GripFrame(MOVE, 1), (250.0, 120.0))
    assert "does not answer" in mover.note
    del windows.move
    mover.update(GripFrame(MOVE, 1), (300.0, 120.0))
    assert windows.frame.x == 100.0  # not until it is taken again
    mover.update(GripFrame(IDLE, 1), (150.0, 120.0))
    mover.update(GripFrame(MOVE, 2), (150.0, 120.0))
    mover.update(GripFrame(MOVE, 2), (250.0, 120.0))
    assert windows.frame.x == pytest.approx(200.0)


# -- throwing ----------------------------------------------------------------------------


def _throw(mover, where, number, at=(150.0, 120.0)):
    mover.update(GripFrame(MOVE, number), at)
    mover.update(GripFrame(IDLE, number, thrown=where), at)
    mover.update(GripFrame(IDLE, number), at)


def test_thrown_windows_fill_half_or_all_of_their_display_and_come_back():
    windows = FakeWindows()
    mover, before = _mover(windows), windows.frame
    _throw(mover, LEFT, 1)
    assert windows.frame == Frame(0.0, 25.0, 750.0, 800.0)
    _throw(mover, RIGHT, 2)
    assert windows.frame == Frame(750.0, 25.0, 750.0, 800.0)
    _throw(mover, UP, 3, (800.0, 100.0))
    assert windows.frame == Frame(0.0, 25.0, 1500.0, 800.0)
    _throw(mover, DOWN, 4)
    assert windows.frame == before
    calls = len(windows.calls)
    _throw(mover, DOWN, 5)  # nothing to go back to
    assert windows.frame == before and {c[0] for c in windows.calls[calls:]} == {"find", "raise"}


def test_it_stays_on_the_display_it_is_on():
    windows = FakeWindows(Frame(-450.0, 50.0, 300.0, 200.0))
    _throw(_mover(windows), RIGHT, 1, (-400.0, 60.0))
    assert windows.frame == Frame(-250.0, 0.0, 250.0, 900.0)


def test_one_that_cannot_become_so_narrow_still_ends_at_the_edge():
    windows = FakeWindows()
    windows.least = (900.0, 0.0)
    _throw(_mover(windows), RIGHT, 1)
    assert (windows.frame.x, windows.frame.w) == (600.0, 900.0)


def test_after_stretching_it_has_a_new_size_to_come_back_to():
    windows = FakeWindows()
    mover = _mover(windows)
    _throw(mover, LEFT, 1)
    mover.update(GripFrame(STRETCH, 2), (150.0, 120.0))
    mover.update(GripFrame(STRETCH, 2, scale=0.5), (150.0, 120.0))
    mover.update(GripFrame(IDLE, 2), (150.0, 120.0))
    small = windows.frame
    _throw(mover, DOWN, 3, (300.0, 400.0))
    assert windows.frame == small


def test_a_throw_is_carried_out_although_the_hand_is_gone_but_not_after_switching_off():
    for off in (False, True):
        windows, go = FakeWindows(), threading.Event()
        real = windows.find
        windows.find = lambda *a, real=real, go=go: (real(*a), go.wait(5.0))[0]
        mover = WindowMover(windows, SCREEN, 1000.0)
        _throw(mover, LEFT, 1)
        if off:
            mover.update(GripFrame(allowed=False), None)
        go.set()
        if not off:
            _until(lambda windows=windows: windows.frame.w == 750.0)
            _until(lambda mover=mover: mover._wish is None)
        mover.close()
        assert ("raise",) not in windows.calls if off else windows.frame.x == 0.0


def test_with_a_slow_app_it_flies_from_where_it_was_let_go():
    """Carried to the other display before the app has moved it there even once."""
    for where, there in ((LEFT, Frame(-500.0, 0.0, 250.0, 900.0)), (DOWN, Frame(-400.0, 100.0, 400.0, 300.0))):
        windows, go = FakeWindows(), threading.Event()
        real = windows.find
        windows.find = lambda *a, real=real, go=go: (real(*a), go.wait(5.0))[0]
        mover = WindowMover(windows, SCREEN, 1000.0)
        mover.update(GripFrame(MOVE, 1), (150.0, 120.0))
        mover.update(GripFrame(MOVE, 1), (-350.0, 120.0))
        mover.update(GripFrame(IDLE, 1, thrown=where), (-350.0, 120.0))
        go.set()
        _until(lambda windows=windows, there=there: windows.frame == there)
        mover.close()


def test_back_to_a_display_that_is_gone_ends_within_reach():
    windows = FakeWindows(Frame(-450.0, 50.0, 300.0, 200.0))
    mover = _mover(windows)
    _throw(mover, UP, 1, (-400.0, 60.0))
    windows.areas = lambda: [Frame(0.0, 25.0, 1500.0, 800.0)]
    _throw(mover, DOWN, 2, (-400.0, 60.0))
    assert (windows.frame.w, windows.frame.h) == (300.0, 200.0)
    assert windows.frame.x + windows.frame.w >= config.WINDOW_KEEP_POINTS


@pytest.mark.parametrize("areas", [lambda: [], lambda: 1 / 0])
def test_without_a_display_to_throw_to_it_stays_where_it_was_let_go(areas):
    windows = FakeWindows()
    windows.areas = areas
    _throw(_mover(windows), LEFT, 1)
    assert windows.frame == Frame(100.0, 100.0, 400.0, 300.0)


def test_resized_by_somebody_else_it_goes_back_to_that_size():
    windows = FakeWindows()
    mover = _mover(windows)
    _throw(mover, LEFT, 1)
    windows.frame = Frame(120.0, 110.0, 500.0, 350.0)
    _throw(mover, RIGHT, 2)
    _throw(mover, DOWN, 3, (800.0, 100.0))
    assert windows.frame == Frame(120.0, 110.0, 500.0, 350.0)


def test_a_throw_that_failed_says_so_until_the_next_grip():
    windows = FakeWindows()
    real = windows.resize
    windows.resize = lambda *a: 1 / 0
    mover = WindowMover(windows, SCREEN, 1000.0)
    _throw(mover, LEFT, 1)
    _until(lambda: mover._wish is None)
    time.sleep(0.05)
    assert "does not answer" in mover.note
    windows.resize = real
    mover.update(GripFrame(MOVE, 2), (150.0, 120.0))
    _until(lambda: mover.moved == 2 and mover.note == "")
    mover.close()


def test_the_next_window_can_be_taken_while_one_still_flies():
    windows, go = FakeWindows(), threading.Event()
    real = windows.resize
    windows.resize = lambda *a: (go.wait(5.0), real(*a))[1]
    mover = WindowMover(windows, SCREEN, 1000.0)
    _throw(mover, LEFT, 1)
    _until(lambda: ("raise",) in windows.calls)
    mover.update(GripFrame(MOVE, 2), (200.0, 120.0))
    go.set()
    _until(lambda: mover.moved == 2)
    mover.update(GripFrame(IDLE, 2), (200.0, 120.0))
    mover.close()


# -- the macOS calls ---------------------------------------------------------------------


class FakeServices:
    """Answers as pyobjc's own tests say the interface does: (error, value)."""

    kAXValueTypeCGPoint, kAXValueTypeCGSize = 1, 2

    def __init__(self, *, trusted=True, role="AXButton", settable=("AXPosition", "AXSize"), full=False):
        self.trusted, self.settable, self.asked, self.done = trusted, settable, set(), []
        self.window = {
            "AXRole": "AXWindow", "AXPosition": ("v", 1, (10.0, 20.0)), "AXSize": ("v", 2, (300.0, 200.0)),
            "AXFullScreen": full,
        }
        self.element = {"AXRole": role, "AXWindow": "window"} if role != "AXWindow" else None
        self.refuse, self.owner = 0, -1

    def AXIsProcessTrusted(self):
        return self.trusted

    def AXUIElementCreateSystemWide(self):
        return "system"

    def AXUIElementSetMessagingTimeout(self, element, seconds):
        self.done.append(("timeout", element, seconds))
        return 0

    def AXUIElementGetPid(self, element, _):
        return 0, self.owner

    def AXUIElementCopyElementAtPosition(self, system, x, y, _):
        assert system == "system"
        return (0, "window" if self.element is None else "element") if x >= 0 else (-25200, None)

    def AXUIElementCopyAttributeValue(self, element, name, _):
        self.asked.add(name)
        known = self.window if element == "window" else self.element
        return (0, known[name]) if name in known else (-25205, None)

    def AXUIElementIsAttributeSettable(self, element, name, _):
        return 0, name in self.settable

    def AXValueGetValue(self, value, kind, _):
        assert value[1] == kind
        a, b = value[2]
        return True, SimpleNamespace(x=a, y=b) if kind == 1 else SimpleNamespace(width=a, height=b)

    def AXValueCreate(self, kind, pair):
        return ("v", kind, tuple(pair))

    def AXUIElementSetAttributeValue(self, element, name, value):
        if self.refuse:
            return self.refuse
        self.window[name] = value
        return 0

    def AXUIElementPerformAction(self, element, name):
        self.done.append((name, element))
        return 0


@pytest.mark.parametrize("role", ["AXButton", "AXWindow"])
def test_finding_moving_and_resizing_a_window(role):
    services = FakeServices(role=role)
    windows = MacOSWindows(services)
    window, frame = windows.find(50.0, 60.0)
    assert (window, frame) == ("window", Frame(10.0, 20.0, 300.0, 200.0))
    windows.raise_window(window)
    windows.move(window, 77.0, 88.0)
    assert windows.resize(window, 500.0, 400.0) == (500.0, 400.0)
    assert services.window["AXPosition"][2] == (77.0, 88.0)
    assert ("AXRaise", "window") in services.done
    assert ("timeout", "window", config.WINDOW_CALL_SECONDS) in services.done


def test_where_the_displays_are(monkeypatch):
    def screen(x, y, w, h, full):
        def rect(x, y, w, h):
            return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))
        return SimpleNamespace(visibleFrame=lambda: rect(x, y, w, h), frame=lambda: rect(0, 0, w, full))

    # y goes up from the bottom of the first display: a Dock of 60 and a menu bar of 25.
    screens = [screen(0, 60, 1440, 815, 900), screen(1440, 200, 1000, 700, 700)]
    kit = SimpleNamespace(NSScreen=SimpleNamespace(screens=lambda: screens))
    monkeypatch.setitem(sys.modules, "AppKit", kit)
    monkeypatch.setattr("holocontrol.platform.macos_windows._services", FakeServices)
    assert MacOSWindows().areas() == [Frame(0.0, 25.0, 1440.0, 815.0), Frame(1440.0, 0.0, 1000.0, 700.0)]


def test_it_reads_nothing_but_place_and_size():
    services = FakeServices()
    windows = MacOSWindows(services)
    windows.resize(windows.find(5.0, 5.0)[0], 10.0, 10.0)
    assert services.asked <= {"AXRole", "AXWindow", "AXFullScreen", "AXPosition", "AXSize"}


@pytest.mark.parametrize("about", [{"full": True}, {"settable": ("AXSize",)}])
def test_what_cannot_be_moved_is_not_taken(about):
    assert MacOSWindows(FakeServices(**about)).find(5.0, 5.0) is None
    assert MacOSWindows(FakeServices()).find(-5.0, 5.0) is None


def test_our_own_windows_are_left_alone():
    services = FakeServices()
    services.owner = os.getpid()
    assert MacOSWindows(services).find(5.0, 5.0) is None


def test_a_window_of_fixed_size_can_still_be_moved():
    windows = MacOSWindows(FakeServices(settable=("AXPosition",)))
    window, _ = windows.find(5.0, 5.0)
    assert windows.resize(window, 900.0, 900.0) == (300.0, 200.0)


def test_a_refusal_is_an_error_and_a_missing_permission_is_explained():
    services = FakeServices()
    windows = MacOSWindows(services)
    services.refuse = -25204
    with pytest.raises(RuntimeError, match="refused"):
        windows.move("window", 1.0, 1.0)
    with pytest.raises(WindowPermissionError, match="Accessibility"):
        MacOSWindows(FakeServices(trusted=False))


# -- permission and boundaries --------------------------------------------------------------


def test_it_is_off_and_needs_confirmation(capsys):
    capabilities = CapabilitySet()
    assert not capabilities.is_enabled(Capability.WINDOW_CONTROL)
    assert capabilities.request({Capability.WINDOW_CONTROL: True}).rejected
    assert main(["--two-hands", "--capabilities"]) == 0
    assert any(line.split()[:2] == ["window_control", "on"] for line in capsys.readouterr().out.splitlines())
    for flags in (["--real-windows"], ["--real-windows", "--two-hands"]):
        with pytest.raises(SystemExit) as stopped:
            main(flags)
        assert stopped.value.code == 2


def test_only_one_module_uses_the_interface():
    for file in Path("src/holocontrol").rglob("*.py"):
        text = file.read_text()
        names = {
            a.name for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Import) for a in node.names
        }
        if names & {"ApplicationServices", "HIServices"} or "AXUIElement" in text:
            assert file.name == "macos_windows.py"
