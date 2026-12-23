"""Direct unit tests for holocontrol.app.session.Session.

Session.step is the single place button, click and emergency decisions are
made (T16).  These tests drive it directly with synthetic hands, rather than
only exercising it indirectly through the live loop or replay, so a
regression here is caught at its source.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.vision.landmarks import Point3D
from tests.hand_factory import FingerStates, make_hand


def _far_hand():
    return make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)


def _closed_hand():
    return make_hand(
        FingerStates(True, False, False, False), thumb_gap=0.04, thumb_anchor="index"
    )


def _run_pinch(session: Session, *, far=6, closed=12, open_=8, t0=0.0, dt=1.0 / 30.0,
               position=(500.0, 500.0)):
    """Drive one full pinch (far -> closed -> open) through the session."""
    frames = []
    t = t0
    for hands in (
        [_far_hand()] * far,
        [_closed_hand()] * closed,
        [_far_hand()] * open_,
    ):
        for hand in hands:
            frame = session.step([hand], t, dt, len(frames), cursor_position=position)
            frames.append(frame)
            t += dt
    return frames


def test_step_returns_a_frame_for_an_empty_hand_list():
    session = Session(button_enabled=True)
    frame = session.step([], 0.0, 1.0 / 30.0, 0)
    assert frame.cursor.active is False
    assert frame.button_event == "NONE"


def test_step_emits_pinch_start_then_left_down_then_left_up():
    session = Session(button_enabled=True)
    frames = _run_pinch(session)
    events = [f.button_event for f in frames]
    assert "LEFT_DOWN" in events
    assert events.index("LEFT_DOWN") < events.index("LEFT_UP")


def test_step_sets_snap_to_on_a_promoted_double_click():
    session = Session(button_enabled=True)
    frames1 = _run_pinch(session, t0=0.0, position=(500.0, 500.0))
    last_t = frames1[-1].t
    frames2 = _run_pinch(session, t0=last_t + 0.05, position=(505.0, 502.0))
    downs = [f for f in frames2 if f.button_event == "LEFT_DOWN"]
    assert downs, "expected a second LEFT_DOWN"
    second_down = downs[0]
    assert second_down.click_state == 2
    assert second_down.snap_to == (500.0, 500.0)


def test_step_without_button_enabled_never_produces_button_events():
    session = Session(button_enabled=False)
    frames = _run_pinch(session)
    assert all(f.button_event == "NONE" for f in frames)
    assert session.button is None
    assert session.clicks is None


def test_step_reports_emergency_on_hand_loss_while_button_is_down():
    session = Session(button_enabled=True)
    t = 0.0
    dt = 1.0 / 30.0
    down_seen = False
    for hand in [_far_hand()] * 6 + [_closed_hand()] * 12:
        frame = session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        if frame.button_event == "LEFT_DOWN":
            down_seen = True
        t += dt
    assert down_seen
    assert session.button.is_down

    # Hand vanishes mid-pinch. The first frames are bridged (a brief
    # MediaPipe dropout must not end a drag); once the grace period is over
    # the hand counts as lost and the button is force-released.
    bridge_frames = int(config.HAND_DROPOUT_GRACE_SECONDS / dt + 1e-9)
    for _ in range(bridge_frames):
        frame = session.step([], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
        assert frame.emergency == ""
        assert frame.dropout_bridged == ("RIGHT",)
        assert session.button.is_down
    frame = session.step([], t, dt, 0, cursor_position=(500.0, 500.0))
    assert frame.emergency == "hand lost"
    assert session.button.is_down is False


def test_step_reports_emergency_when_output_is_disabled():
    session = Session(button_enabled=True)
    t = 0.0
    dt = 1.0 / 30.0
    for hand in [_far_hand()] * 6 + [_closed_hand()] * 12:
        session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
    assert session.button.is_down

    frame = session.step(
        [_closed_hand()], t, dt, 0, cursor_position=(500.0, 500.0), output_disabled=True
    )
    assert frame.emergency == "real driver disabled"
    assert session.button.is_down is False


def test_emergency_does_not_trigger_a_second_time_for_the_same_episode():
    """force_up() clears is_down, so a persistently inactive snapshot must
    not keep emitting a fresh emergency every frame."""
    session = Session(button_enabled=True)
    t = 0.0
    dt = 1.0 / 30.0
    for hand in [_far_hand()] * 6 + [_closed_hand()] * 12:
        session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt

    frames = []
    for _ in range(12):
        frames.append(session.step([], t, dt, 0, cursor_position=(500.0, 500.0)))
        t += dt

    emergencies = [f.emergency for f in frames if f.emergency]
    assert emergencies == ["hand lost"]


def test_session_touches_no_os_module():
    import holocontrol.app.session as session_module

    src = Path(session_module.__file__).read_text()
    for forbidden in ("Quartz", "cv2", "mediapipe"):
        assert forbidden not in src, f"session.py must not reference {forbidden}"


def test_session_reads_no_wall_clock():
    """Session must never import the time module: every timestamp it uses
    (``t``, ``dt``) is a parameter supplied by the caller."""
    import holocontrol.app.session as session_module

    src = Path(session_module.__file__).read_text()
    assert "import time" not in src


def test_last_display_hands_reflects_the_mirror_setting():
    session = Session(mirror=True)
    hand = _far_hand()
    session.step([hand], 0.0, 1.0 / 30.0, 0)
    assert session.last_display_hands[0].points != hand.points

    session2 = Session(mirror=False)
    session2.step([hand], 0.0, 1.0 / 30.0, 0)
    assert session2.last_display_hands[0].points == hand.points


# ------------------------------------------------------------------ #
# Interaction model: no activation state (docs/analysis/INTERACTION_MODEL.md)
# ------------------------------------------------------------------ #

def test_a_visible_hand_is_tracking_with_no_activation_step():
    session = Session(button_enabled=True)
    assert not hasattr(session, "gate")
    f1 = session.step([_far_hand()], 0.0, 1.0 / 30.0, 0)
    f2 = session.step([_far_hand()], 1.0 / 30.0, 1.0 / 30.0, 1)
    assert f2.cursor.active is True
    assert f2.interaction == "TRACKING"
    assert not hasattr(f1, "control_state") and not hasattr(f1, "output_allowed")


def test_no_hand_reports_no_hand():
    session = Session(button_enabled=True)
    frame = session.step([], 0.0, 1.0 / 30.0, 0)
    assert frame.interaction == "NO_HAND"


def test_a_fist_while_the_button_is_down_releases_it():
    session = Session(button_enabled=True)
    t = 0.0
    dt = 1.0 / 30.0

    def far_hand():
        return make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)

    def closed_hand():
        return make_hand(
            FingerStates(True, False, False, False), thumb_gap=0.04, thumb_anchor="index"
        )

    for hand in [far_hand()] * 6 + [closed_hand()] * 12:
        session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
    assert session.button.is_down

    fist_hand = make_hand(FingerStates(False, False, False, False))
    for _ in range(10):
        session.step([fist_hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
    assert session.button.is_down is False


# ------------------------------------------------------------------ #
# Regression: LEFT_UP must carry the SAME clickState as its paired
# LEFT_DOWN, not the per-call default.
# ------------------------------------------------------------------ #

def test_left_up_click_state_matches_the_paired_left_down():
    """A prior bug reset click_state to 1 (the per-call local default) on
    every LEFT_UP, so a promoted double-click posted LEFT_DOWN(2) then
    LEFT_UP(1) -- a mismatched pair a real OS may not honor as a double
    click, and one that silently defeated the 'no triple-click' rule."""
    session = Session(button_enabled=True)
    frames1 = _run_pinch(session, t0=0.0, position=(500.0, 500.0))
    last_t = frames1[-1].t
    frames2 = _run_pinch(session, t0=last_t + 0.05, position=(500.0, 500.0))

    down = next(f for f in frames2 if f.button_event == "LEFT_DOWN")
    up = next(f for f in frames2 if f.button_event == "LEFT_UP")
    assert down.click_state == 2
    assert up.click_state == 2


def test_completed_double_click_does_not_seed_a_third_promotion():
    session = Session(button_enabled=True)
    t = 0.0
    for _ in range(3):
        frames = _run_pinch(session, t0=t, position=(500.0, 500.0))
        t = frames[-1].t + 0.05
    downs = []
    t2 = 0.0
    session2 = Session(button_enabled=True)
    for _ in range(3):
        frames = _run_pinch(session2, t0=t2, position=(500.0, 500.0))
        downs.append(next(f for f in frames if f.button_event == "LEFT_DOWN"))
        t2 = frames[-1].t + 0.05
    assert [d.click_state for d in downs] == [1, 2, 1]


# ------------------------------------------------------------------ #
# T26: capability set integration
# ------------------------------------------------------------------ #

def test_hand_tracking_off_skips_the_pipeline_entirely():
    from holocontrol.capabilities import CapabilitySet

    caps = CapabilitySet(hand_tracking=False)
    session = Session(capabilities=caps)
    frame = session.step([_far_hand()], 0.0, 1.0 / 30.0, 0)
    assert frame.cursor.active is False
    assert frame.interaction == "TRACKING_OFF"
    assert frame.readings == {}


def test_disabling_hand_tracking_mid_session_releases_a_held_button():
    from holocontrol.capabilities import Capability, CapabilitySet

    caps = CapabilitySet(cursor_move=True)
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    session = Session(button_enabled=True, capabilities=caps)
    t = 0.0
    dt = 1.0 / 30.0
    for hand in [_far_hand()] * 6 + [_closed_hand()] * 12:
        session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
    assert session.button.is_down

    caps.request({Capability.HAND_TRACKING: False})
    frame = session.step([_closed_hand()], t, dt, 0, cursor_position=(500.0, 500.0))
    assert frame.emergency == "hand_tracking disabled"
    assert session.button.is_down is False


def test_mouse_buttons_off_suppresses_clicks_but_not_the_cursor():
    from holocontrol.capabilities import CapabilitySet

    caps = CapabilitySet()  # mouse_buttons off by default
    session = Session(button_enabled=True, capabilities=caps)
    frames = _run_pinch(session, position=(500.0, 500.0))
    assert all(f.button_event == "NONE" for f in frames)
    # The virtual cursor pipeline still ran (pose classification etc).
    assert any(f.cursor.active for f in frames)


def test_mouse_buttons_disabled_mid_pinch_releases_the_button():
    from holocontrol.capabilities import Capability, CapabilitySet

    caps = CapabilitySet()
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    session = Session(button_enabled=True, capabilities=caps)
    t = 0.0
    dt = 1.0 / 30.0
    for hand in [_far_hand()] * 6 + [_closed_hand()] * 12:
        session.step([hand], t, dt, 0, cursor_position=(500.0, 500.0))
        t += dt
    assert session.button.is_down

    caps.request({Capability.MOUSE_BUTTONS: False})
    frame = session.step([_closed_hand()], t, dt, 0, cursor_position=(500.0, 500.0))
    assert frame.emergency == "mouse_buttons disabled"
    assert session.button.is_down is False


# -- a button never outlives its pinch (found by review, 2026-12-23) ------------


def _at(hand, x, name):
    points = tuple(Point3D(p.x + x, p.y, p.z) for p in hand.points)
    return dataclasses.replace(hand, points=points, handedness=name)


@pytest.mark.parametrize("two_hands", [False, True])
@pytest.mark.parametrize("apart", [0.04, 0.05, 0.06, 0.07])
def test_the_button_is_released_when_another_hand_takes_the_place(two_hands, apart):
    """The dragging hand vanishes beside an open one: for the cursor it is the same hand
    under a new name, for the pinch it is not, and nothing used to release the button."""
    session, t, frames = Session(button_enabled=True, two_hands=two_hands), 0.0, []

    def run(n, *hands):
        nonlocal t
        for _ in range(n):
            t += 1.0 / 30.0
            frames.append(session.step(list(hands), t, 1.0 / 30.0, 0, cursor_position=(500.0, 500.0)))

    run(8, _far_hand())
    run(14, _closed_hand())
    assert session.button.is_down
    run(4, _closed_hand(), _at(_far_hand(), apart, "LEFT"))
    run(20, _at(_far_hand(), apart, "LEFT"))
    assert not session.button.is_down
    assert frames[-1].button_state == "UP"


# -- the camera stops delivering ---------------------------------------------------


def _held(**options):
    session, t = Session(button_enabled=True, **options), 0.0
    for hand, n in ((_far_hand(), 8), (_closed_hand(), 14)):
        for _ in range(n):
            t += 1.0 / 30.0
            session.step([hand], t, 1.0 / 30.0, 0, cursor_position=(500.0, 500.0))
    assert session.button.is_down
    return session, t


def test_the_button_is_released_while_no_picture_comes():
    session, t = _held()
    assert session.camera_silent() and not session.button.is_down
    assert not session.camera_silent()  # once
    t += 2.0
    frame = session.step([_closed_hand()], t, 0.25, 0, cursor_position=(500.0, 500.0))
    # The fingers are still closed, but that is no new press.
    assert frame.emergency == "camera silent" and frame.button_event == "NONE"
    for _ in range(10):
        t += 1.0 / 30.0
        frame = session.step([_closed_hand()], t, 1.0 / 30.0, 0, cursor_position=(500.0, 500.0))
        assert frame.button_state == "UP" and not frame.emergency


def test_a_replay_which_knows_only_the_frames_decides_alike():
    told, only_frames = _held(), _held()
    told[0].camera_silent()
    for hands in ([_closed_hand()], [_far_hand()], [_closed_hand()]):
        frames = []
        for session, t in (told, only_frames):
            out = []
            for i in range(12):
                out.append(session.step(hands, t + 1.0 + i / 30.0, 1 / 30, 0, cursor_position=(5.0, 5.0)))
            frames.append(out)
        assert frames[0] == frames[1]
        told, only_frames = ((s, t + 12 / 30.0) for s, t in (told, only_frames))


@pytest.mark.parametrize("gap", [0.1, 0.2, 0.29])
def test_a_slow_camera_does_not_end_a_drag(gap):
    session, t = _held()
    for _ in range(6):
        t += gap
        frame = session.step([_closed_hand()], t, min(gap, 0.25), 0, cursor_position=(500.0, 500.0))
        assert frame.button_state == "DOWN"


def test_switched_off_during_the_silence_nothing_is_left_to_report():
    from holocontrol.capabilities import Capability, CapabilitySet

    switches = CapabilitySet()
    session, t = _held()
    session.camera_silent()
    session._capabilities = switches
    switches.request({Capability.HAND_TRACKING: False})
    session.step([], t + 1.0, 0.03, 0)
    switches.request({Capability.HAND_TRACKING: True})
    assert session.step([_far_hand()], t + 60.0, 0.03, 0).emergency == ""


def test_a_button_let_go_between_two_frames_is_told_and_no_drag_goes_on():
    session, t = _held()
    assert session.let_go_of_buttons("mouse_buttons disabled")
    frame = session.step([_closed_hand()], t + 0.03, 0.03, 0, cursor_position=(500.0, 500.0))
    assert frame.emergency == "mouse_buttons disabled" and frame.button_state == "UP"


def test_the_overlay_says_that_the_hand_has_to_open_first():
    from holocontrol.app.headless import format_interaction_diag
    from holocontrol.app.metrics import SessionMetrics

    session, t = _held()
    frame = session.step([_closed_hand()], t + 2.0, 0.03, 0)
    assert frame.must_open and "OPEN YOUR HAND" in format_interaction_diag(frame, SessionMetrics())[0]
    for i in range(12):
        frame = session.step([_far_hand()], t + 2.1 + i / 30.0, 0.03, 0)
    assert not frame.must_open and "OPEN" not in format_interaction_diag(frame, SessionMetrics())[0]
