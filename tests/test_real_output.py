"""Direct unit tests for holocontrol.app.outputs.RealOutput.

RealOutput.apply() is the safety-critical application layer: it is where a
SessionFrame's decisions actually reach a backend (real or fake). It had no
direct test file before this one; coverage came only indirectly through the
live loop and replay.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import pytest

from holocontrol.app.outputs import DryRunButtonOutput, DryRunCursorOutput, RealOutput
from holocontrol.capabilities import Capability
from holocontrol.logging_setup import RingBufferHandler
from holocontrol.platform.base import ScreenGeometry
from holocontrol.platform.button import DragGate

_GEOMETRY = ScreenGeometry(origin_x=0.0, origin_y=0.0, width=1000.0, height=800.0)


class _OrderTrackingCursor(DryRunCursorOutput):
    def __init__(self, geometry, log: list[str]) -> None:
        super().__init__(geometry)
        self._log = log

    def warp_to(self, x_points: float, y_points: float) -> None:
        self._log.append("warp")
        super().warp_to(x_points, y_points)

    def move_by(self, dx_points: float, dy_points: float, *, dragged: bool = False) -> None:
        self._log.append("move")
        super().move_by(dx_points, dy_points, dragged=dragged)


class _OrderTrackingButton(DryRunButtonOutput):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def left_down(self, click_state: int = 1) -> None:
        self._log.append("down")
        super().left_down(click_state)

    def left_up(self, click_state: int = 1) -> None:
        self._log.append("up")
        super().left_up(click_state)


class _RaisingButton(DryRunButtonOutput):
    def left_up(self, click_state: int = 1) -> None:
        raise RuntimeError("backend gone")


@dataclass
class _CursorSnapshotStub:
    movement_state: str = "MOVING"


@dataclass
class _FrameStub:
    """Duck-typed stand-in for SessionFrame: only the fields apply() reads."""

    seq: int = 0
    cursor: _CursorSnapshotStub = field(default_factory=_CursorSnapshotStub)
    button_state: str = "UP"
    button_event: str = "NONE"
    click_state: int = 1
    emergency: str = ""
    snapped: bool = False
    snap_to: tuple[float, float] | None = None
    right_button_state: str = "UP"
    right_button_event: str = "NONE"
    scroll_lines_y: float = 0.0
    scroll_lines_x: float = 0.0


def _build(*, with_drag_gate: bool = True) -> tuple[RealOutput, list[str]]:
    log: list[str] = []
    cursor = _OrderTrackingCursor(_GEOMETRY, log)
    button = _OrderTrackingButton(log)
    real = RealOutput(enabled=True, dry_run=True, button_enabled=True)
    real.install(
        real_cursor=cursor,
        real_button=button,
        drag_gate=DragGate(8.0) if with_drag_gate else None,
    )
    return real, log


def test_apply_order_snaps_before_pressing():
    real, log = _build()
    frame = _FrameStub(
        cursor=_CursorSnapshotStub(movement_state="STATIC"),
        button_event="LEFT_DOWN",
        click_state=2,
        snapped=True,
        snap_to=(10.0, 20.0),
    )
    real.apply(frame, real_frame=None)
    assert log == ["warp", "down"]


def test_apply_releases_exactly_once_on_emergency():
    real, log = _build()
    real.press(1)
    frame = _FrameStub(emergency="hand lost", click_state=1)
    for _ in range(3):
        real.apply(frame, real_frame=None)
    real.force_release(1)
    real.close()
    assert log.count("up") == 1


def test_a_button_that_is_not_down_is_never_released():
    """An UP nobody owes would end what the owner is dragging with the trackpad."""
    real, log = _build()
    real.apply(_FrameStub(emergency="camera silent"), real_frame=None)
    real.on_capability_revoked(Capability.MOUSE_BUTTONS)
    real.force_release(1)
    real.close()
    assert "up" not in log


def test_movement_is_suppressed_when_cursor_move_is_revoked():
    from holocontrol.capabilities import Capability, CapabilitySet

    real, log = _build()
    caps = CapabilitySet(cursor_move=True)
    real.set_capabilities(caps)
    caps.request({Capability.CURSOR_MOVE: False})
    real_frame = type(
        "F", (), {"emit": True, "delta_points": (50.0, 50.0)}
    )()
    real.apply(_FrameStub(cursor=_CursorSnapshotStub(movement_state="MOVING")), real_frame=real_frame)
    assert "move" not in log


def test_movement_is_applied_when_emitting():
    real, log = _build()
    real_frame = type(
        "F", (), {"emit": True, "delta_points": (50.0, 50.0)}
    )()
    frame = _FrameStub(cursor=_CursorSnapshotStub(movement_state="MOVING"))
    real.apply(frame, real_frame=real_frame)
    assert "move" in log


def test_apply_accepts_a_real_session_frame():
    """apply() must read only fields SessionFrame really has: stubs alone
    let a removed field (the old gate's output_allowed) go unnoticed."""
    from holocontrol.app.session import Session
    from holocontrol.synthetic import FingerStates, make_hand

    real, _log = _build()
    session = Session(button_enabled=True)
    open_hand = make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)
    real_frame = type("F", (), {"emit": True, "delta_points": (5.0, 0.0)})()
    for i in range(5):
        frame = session.step([open_hand], i / 30.0, 1 / 30.0, i, cursor_position=(500.0, 500.0))
        real.apply(frame, real_frame=real_frame)


def test_drag_gate_withholds_small_movement_while_button_is_down():
    real, log = _build()
    real_frame = type("F", (), {"emit": True, "delta_points": (1.0, 0.0)})()
    frame = _FrameStub(button_state="DOWN", cursor=_CursorSnapshotStub(movement_state="MOVING"))
    real.apply(frame, real_frame=real_frame)
    # 1.0 point is below the 8.0-point slop: the gate must withhold it.
    assert "move" not in log
    assert real.drag_suppressed == 1


def test_close_releases_a_held_button_even_if_the_backend_raises():
    log: list[str] = []
    cursor = _OrderTrackingCursor(_GEOMETRY, log)
    button = _RaisingButton()
    real = RealOutput(enabled=True, dry_run=True, button_enabled=True)
    real.install(real_cursor=cursor, real_button=button, drag_gate=None)
    real.close()  # must not raise
    assert button.disabled is True


def test_emergency_release_logs_a_safety_warning():
    buf = RingBufferHandler()
    import logging as _logging

    logger = _logging.getLogger("test.real_output.safety")
    logger.setLevel(_logging.DEBUG)
    logger.propagate = False
    logger.handlers = [buf]

    # RealOutput.apply() calls the module-level log_event(), which resolves
    # its own logger from the source name; patch that resolution by routing
    # holocontrol.safety through our buffer instead.
    safety_logger = _logging.getLogger("holocontrol.safety")
    safety_logger.propagate = False
    safety_logger.handlers = [buf]
    safety_logger.setLevel(_logging.DEBUG)

    real, _log = _build()
    frame = _FrameStub(emergency="ownership switch", click_state=1, seq=42)
    real.apply(frame, real_frame=None)

    records = buf.records_since(0)
    warnings = [r for r in records if r["level"] == "WARNING"]
    assert len(warnings) == 1
    assert "ownership switch" in warnings[0]["msg"]
    assert warnings[0]["fields"]["seq"] == 42


# ------------------------------------------------------------------ #
# T26: capability set integration
# ------------------------------------------------------------------ #

def test_move_refuses_when_cursor_move_capability_is_off():
    from holocontrol.capabilities import CapabilitySet

    real, log = _build()
    real.set_capabilities(CapabilitySet())  # cursor_move off by default
    real_frame = type("F", (), {"emit": True, "delta_points": (50.0, 50.0)})()
    frame = _FrameStub(cursor=_CursorSnapshotStub(movement_state="MOVING"))
    real.apply(frame, real_frame=real_frame)
    assert "move" not in log


def test_press_and_release_refuse_when_mouse_buttons_capability_is_off():
    from holocontrol.capabilities import CapabilitySet

    real, log = _build()
    real.set_capabilities(CapabilitySet())  # mouse_buttons off by default
    down = _FrameStub(button_event="LEFT_DOWN", click_state=1)
    real.apply(down, real_frame=None)
    assert "down" not in log


def test_on_capability_revoked_force_releases_the_button():
    real, log = _build()
    real.press(1)
    real.on_capability_revoked(Capability.MOUSE_BUTTONS)
    assert "up" in log


def test_on_capability_revoked_ignores_other_capabilities():
    real, log = _build()
    real.on_capability_revoked(Capability.CURSOR_MOVE)
    assert log == []


def test_an_emergency_release_leaves_the_button_usable():
    """Regression: every emergency (hand lost, disarm, capability revoked)
    used to disable the real button backend for the rest of the session, so
    the next click after re-activation was silently dropped."""
    real, log = _build()
    real.press(1)
    log.clear()
    real.apply(_FrameStub(emergency="hand lost"), real_frame=None)
    assert log.count("up") == 1
    assert real._real_button.disabled is False
    real.apply(_FrameStub(button_event="LEFT_DOWN"), real_frame=None)
    assert log.count("down") == 1


def test_a_failing_backend_is_still_disabled_by_an_emergency_release():
    button = _RaisingButton()
    real = RealOutput(enabled=True, dry_run=True, button_enabled=True)
    real.install(real_cursor=_OrderTrackingCursor(_GEOMETRY, []), real_button=button, drag_gate=None)
    real._down.add("left")
    real.apply(_FrameStub(emergency="hand lost"), real_frame=None)
    assert button.disabled is True


def test_revoking_and_restoring_mouse_buttons_restores_clicks():
    from holocontrol.capabilities import Capability, CapabilitySet

    real, log = _build()
    caps = CapabilitySet(mouse_buttons=True)
    real.set_capabilities(caps)
    caps.request({Capability.MOUSE_BUTTONS: False}, confirmed=True)
    real.on_capability_revoked(Capability.MOUSE_BUTTONS)
    # The fake logs before its disabled check, so assert the backend state
    # itself: a disabled backend would silently drop this press for real.
    assert real._real_button.disabled is False
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    real.apply(_FrameStub(button_event="LEFT_DOWN"), real_frame=None)
    assert log.count("down") == 1


def _quartz(fails):
    """``fails``: which calls go wrong, and how: ``None`` for no event, else an error."""
    posted = []

    def make(source, kind, point, button):
        return None if fails.get(kind, 0) is None else kind

    def post(tap, event):
        posted.append(event)
        if fails.get(event):
            raise fails[event]

    names = {n: n for n in (
        "kCGEventLeftMouseDown", "kCGEventLeftMouseUp", "kCGEventRightMouseDown", "kCGEventRightMouseUp",
        "kCGMouseButtonLeft", "kCGMouseButtonRight", "kCGMouseEventClickState", "kCGHIDEventTap",
        "kCGEventSourceStateHIDSystemState",
    )}
    point = type("P", (), {"x": 1.0, "y": 1.0})()
    return type("Q", (), {
        **names, "CGEventSourceCreate": staticmethod(lambda s: s), "CGEventCreate": staticmethod(lambda s: s),
        "CGEventGetLocation": staticmethod(lambda e: point), "CGPointMake": staticmethod(lambda x, y: (x, y)),
        "CGEventCreateMouseEvent": staticmethod(make), "CGEventSetIntegerValueField": staticmethod(lambda *a: None),
        "CGEventPost": staticmethod(post),
    }), posted


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_button_comes_up_although_its_backend_failed(monkeypatch, side):
    from holocontrol.platform import macos_cursor

    down, up = f"kCGEvent{side}MouseDown", f"kCGEvent{side}MouseUp"
    for fails, wanted in (
        ({down: RuntimeError("after it went out")}, [down, up]),  # and yet it comes up
        ({down: None}, []),  # nothing went out, so nothing is released
        ({}, [down, up]),
    ):
        quartz, posted = _quartz(fails)
        monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
        monkeypatch.setattr(macos_cursor, "_quartz", lambda q=quartz: q)
        real = RealOutput(enabled=True, dry_run=False, button_enabled=True)
        backend = getattr(macos_cursor, f"MacOS{side}ButtonOutput")()
        real.install(
            real_cursor=None, real_button=backend if side == "Left" else DryRunButtonOutput(),
            real_right_button=backend if side == "Right" else None, drag_gate=None,
        )
        with contextlib.suppress(RuntimeError):
            real.press(1) if side == "Left" else real.press_right()
        real.force_release_all()
        real.close()
        assert posted == wanted, fails


def test_an_up_that_could_not_be_made_is_tried_again_at_the_end(monkeypatch):
    from holocontrol.platform import macos_cursor

    fails = {"kCGEventLeftMouseUp": None}
    quartz, posted = _quartz(fails)
    monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
    monkeypatch.setattr(macos_cursor, "_quartz", lambda: quartz)
    real = RealOutput(enabled=True, dry_run=False, button_enabled=True)
    real.install(real_cursor=None, real_button=macos_cursor.MacOSLeftButtonOutput(), drag_gate=None)
    real.press(1)
    with pytest.raises(RuntimeError):
        real.release(1)
    del fails["kCGEventLeftMouseUp"]
    real.close()
    assert posted == ["kCGEventLeftMouseDown", "kCGEventLeftMouseUp"]


def test_switched_off_and_on_between_two_frames_there_is_one_up():
    real, log = _build()
    real.press(1)
    real.on_capability_revoked(Capability.MOUSE_BUTTONS)
    real.apply(_FrameStub(button_event="LEFT_UP"), real_frame=None)
    assert log.count("up") == 1


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_release_that_failed_is_not_forgotten_at_the_next_pinch(monkeypatch, side):
    from holocontrol.platform import macos_cursor

    down, up = f"kCGEvent{side}MouseDown", f"kCGEvent{side}MouseUp"
    fails = {up: None}
    quartz, posted = _quartz(fails)
    monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
    monkeypatch.setattr(macos_cursor, "_quartz", lambda: quartz)
    backend = getattr(macos_cursor, f"MacOS{side}ButtonOutput")()
    real = RealOutput(enabled=True, dry_run=False, button_enabled=True)
    real.install(
        real_cursor=None, real_button=backend if side == "Left" else DryRunButtonOutput(),
        real_right_button=backend if side == "Right" else None, drag_gate=None,
    )
    press = (lambda: real.press(1)) if side == "Left" else real.press_right
    release = (lambda: real.release(1)) if side == "Left" else real.release_right
    press()
    real.apply(_FrameStub(emergency="hand lost"), real_frame=None)  # macOS fails just now
    fails.clear()
    press()
    release()
    real.close()
    assert posted == [down, up]
