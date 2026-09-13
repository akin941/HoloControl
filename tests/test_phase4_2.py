"""Phase 4.2 — Real macOS LEFT MOUSE BUTTON (native click/hold/drag).

Tests exercise the pure ButtonController state machine and the macOS backend
surface.  NO OS click/move is ever called: a fake backend records events.  The
real macOS cursor is never moved and never clicked during the test suite.
"""

import math

import pytest

from holocontrol.gestures.types import Action
from holocontrol.platform import (
    ButtonController,
    ButtonDebugLatch,
    ButtonEvent,
    ButtonState,
)


class FakeButton:
    """In-memory button backend: records down/up, never touches the OS."""

    def __init__(self, pos=(500.0, 400.0)):
        self.pos = pos
        self.events: list[str] = []
        self.disabled = False

    def current_position_points(self):
        return self.pos

    def left_down(self):
        self.events.append("LEFT_DOWN")

    def left_up(self):
        self.events.append("LEFT_UP")

    def disable(self):
        self.disabled = True


def _mk():
    return ButtonController()


# ------------------------------------------------------------------ #
# BUTTON STATE
# ------------------------------------------------------------------ #

def test_start_emits_one_down():
    c = _mk()
    d = c.on_action(Action.PINCH_START, 0.0)
    assert d.event is ButtonEvent.LEFT_DOWN
    assert d.state is ButtonState.DOWN


def test_hold_no_repeated_down():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    for _ in range(10):
        d = c.on_action(Action.PINCH_HOLD, 1.0)
        assert d.event is ButtonEvent.NONE
        assert d.state is ButtonState.DOWN


def test_release_emits_one_up():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    d = c.on_action(Action.PINCH_RELEASE, 1.0)
    assert d.event is ButtonEvent.LEFT_UP
    assert d.state is ButtonState.UP


def test_repeated_release_no_duplicate_up():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    assert c.on_action(Action.PINCH_RELEASE, 1.0).event is ButtonEvent.LEFT_UP
    assert c.on_action(Action.PINCH_RELEASE, 2.0).event is ButtonEvent.NONE
    assert c.on_action(Action.PINCH_RELEASE, 3.0).event is ButtonEvent.NONE


def test_repeated_start_while_down_no_duplicate_down():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    d = c.on_action(Action.PINCH_START, 1.0)  # still down
    assert d.event is ButtonEvent.NONE
    assert d.state is ButtonState.DOWN


def test_transient_fist_during_hold_keeps_button_down():
    # The button controller keys only on the Action stream.  A transient FIST
    # pose during PINCH_HOLD still carries PINCH_HOLD, so the button stays down
    # (Phase 3.2 ACTIVE_PINCH > FIST_CLUTCH arbitration is untouched).
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    # FIST pose frame, but action is still PINCH_HOLD -> no button change.
    d = c.on_action(Action.PINCH_HOLD, 1.0)
    assert d.state is ButtonState.DOWN
    assert d.event is ButtonEvent.NONE


def test_outlier_movement_frame_does_not_release_button():
    # A rejected cursor frame is invisible to the button controller (it only
    # sees Action), so a drag is not dropped by a single outlier frame.
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0, (500.0, 400.0))
    # Even with no position advance (button_pos unchanged), HOLD keeps down.
    d = c.on_action(Action.PINCH_HOLD, 1.0, (500.0, 400.0))
    assert d.state is ButtonState.DOWN


# ------------------------------------------------------------------ #
# CLICK (DOWN then UP)
# ------------------------------------------------------------------ #

def test_short_pinch_is_down_up():
    c = _mk()
    assert c.on_action(Action.PINCH_START, 0.0).event is ButtonEvent.LEFT_DOWN
    assert c.on_action(Action.PINCH_RELEASE, 0.15).event is ButtonEvent.LEFT_UP


def test_no_artificial_release_delay():
    # DOWN is emitted on START immediately (PINCH_START is already confirmed).
    c = _mk()
    assert c.on_action(Action.PINCH_START, 0.0).event is ButtonEvent.LEFT_DOWN


def test_point8s_stationary_pinch_stays_down_until_release():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    d = c.on_action(Action.PINCH_HOLD, 0.8)
    assert d.state is ButtonState.DOWN
    assert c.on_action(Action.PINCH_RELEASE, 0.9).event is ButtonEvent.LEFT_UP


def test_3s_valid_hold_stays_down():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    d = c.on_action(Action.PINCH_HOLD, 3.0)
    assert d.state is ButtonState.DOWN  # long valid hold remains down
    assert c.on_action(Action.PINCH_RELEASE, 3.1).event is ButtonEvent.LEFT_UP


# ------------------------------------------------------------------ #
# DRAG
# ------------------------------------------------------------------ #

def test_start_movement_hold_remains_down():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0, (500.0, 400.0))
    # movement while down: button stays down (drag)
    d = c.on_action(Action.PINCH_HOLD, 0.5, (600.0, 400.0))
    assert d.state is ButtonState.DOWN
    assert d.event is ButtonEvent.NONE


def test_release_after_movement_emits_up():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0, (500.0, 400.0))
    c.on_action(Action.PINCH_HOLD, 0.5, (600.0, 400.0))
    d = c.on_action(Action.PINCH_RELEASE, 1.0)
    assert d.event is ButtonEvent.LEFT_UP


def test_movement_does_not_cancel_button():
    # >15pt (100pt) movement while down must NOT release (drag).
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0, (500.0, 400.0))
    d = c.on_action(Action.PINCH_HOLD, 0.5, (600.0, 500.0))
    assert d.state is ButtonState.DOWN
    assert d.drag_dist_points == pytest.approx(math.hypot(100, 100))


# ------------------------------------------------------------------ #
# DOUBLE CLICK
# ------------------------------------------------------------------ #

def test_two_fast_pinches_produce_down_up_down_up():
    c = _mk()
    seq = []
    seq.append(c.on_action(Action.PINCH_START, 0.0).event)
    seq.append(c.on_action(Action.PINCH_RELEASE, 0.1).event)
    seq.append(c.on_action(Action.PINCH_START, 0.2).event)
    seq.append(c.on_action(Action.PINCH_RELEASE, 0.3).event)
    assert seq == [ButtonEvent.LEFT_DOWN, ButtonEvent.LEFT_UP,
                   ButtonEvent.LEFT_DOWN, ButtonEvent.LEFT_UP]


def test_no_cooldown_blocks_second_cycle():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    c.on_action(Action.PINCH_RELEASE, 0.05)
    # immediately a second pinch -> another down (no cooldown gating).
    d = c.on_action(Action.PINCH_START, 0.06)
    assert d.event is ButtonEvent.LEFT_DOWN


# ------------------------------------------------------------------ #
# FORCE UP (emergency release) / safety
# ------------------------------------------------------------------ #

def test_force_up_returns_to_up():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    assert c.is_down
    c.force_up()
    assert not c.is_down
    assert c.state is ButtonState.UP


def test_disable_returns_none():
    c = _mk()
    c.on_action(Action.PINCH_START, 0.0)
    c.disable()
    d = c.on_action(Action.PINCH_HOLD, 1.0)
    assert d.event is ButtonEvent.NONE
    assert d.state is ButtonState.DISABLED


# ------------------------------------------------------------------ #
# DEBUG LATCH
# ------------------------------------------------------------------ #

def test_button_latch_holds_last_event():
    latch = ButtonDebugLatch()
    latch.record("LEFT_DOWN", 0.0, 0.0, 10.0)
    assert latch.view(10.5) is not None
    assert latch.view(10.5).event == "LEFT_DOWN"
    assert latch.view(12.0) is None  # >1.5s


def test_button_latch_counts_down_up_emergency():
    latch = ButtonDebugLatch()
    latch.record("LEFT_DOWN", 0.0, 0.0, 0.0)
    latch.record("LEFT_UP", 100.0, 0.0, 1.0)
    latch.record("LEFT_DOWN", 0.0, 0.0, 2.0)
    latch.record("EMERGENCY_UP", 50.0, 10.0, 3.0)
    assert latch.down_count == 2
    assert latch.up_count == 1
    assert latch.emergency_count == 1


# ------------------------------------------------------------------ #
# macOS backend surface (no real events)
# ------------------------------------------------------------------ #

def test_macos_button_backend_has_down_up():
    from holocontrol.platform.macos_cursor import MacOSLeftButtonOutput
    assert hasattr(MacOSLeftButtonOutput, "left_down")
    assert hasattr(MacOSLeftButtonOutput, "left_up")
    for forbidden in ("right_click", "scroll", "mouse_down", "key_press", "left_click"):
        assert not hasattr(MacOSLeftButtonOutput, forbidden)


def test_macos_backend_source_has_no_scroll_or_keyboard():
    """T19 added the right mouse button (down/up only, no drag); scroll and
    keyboard events remain out of scope until their own roadmap step."""
    import holocontrol.platform.macos_cursor as mc
    with open(mc.__file__) as f:
        src = f.read()
    assert "kCGEventScrollWheel" not in src
    assert "KeyboardEvent" not in src
