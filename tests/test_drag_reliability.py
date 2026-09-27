"""Regression tests for pinch-drag reliability (docs/analysis/DRAG_RELIABILITY.md).

User report: in virtual mode, a pinch-and-drag sometimes stops being
recognised mid-drag, so the drag drops. Five independent causes were found;
each has a test here that fails on the pre-fix code:

1. Tilting a hand that is still pinching pushes the 2D contact ratio over
   the calibrated EXIT (the palm-length denominator foreshortens).
2. In RELEASING, only a fresh ENTER-level contact cancelled the release, so
   readings in the ENTER..EXIT band counted toward releasing.
3. A one-to-few-frame MediaPipe dropout reset the pinch; with the fingers
   still touching it could not re-arm until they opened.
4. A LEFT/RIGHT label flip on the same hand reset the pinch the same way.
5. A second hand entering the view could take control mid-pinch, which
   force-releases the button.

The profile used throughout is the user's own calibrated one
(pinch_profile_mp01021.json): ENTER 0.1857 / EXIT 0.2006.
"""

from __future__ import annotations

from itertools import pairwise

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker, _PinchStateMachine
from holocontrol.gestures.types import Action, CalibrationProfile, Pose
from holocontrol.synthetic import make_hand_3d
from holocontrol.vision.landmarks import Hand

USER_PROFILE = CalibrationProfile(contact_enter_2d=0.1857, contact_exit_2d=0.2006, local_gap_enter=1.0)
DT = 1.0 / 30.0


def _hold_pinch(tracker: HandGestureTracker, *, handedness: str = "RIGHT") -> None:
    for _ in range(8):
        tracker.update(make_hand_3d("open_pinch", handedness=handedness))
    for _ in range(8):
        reading = tracker.update(make_hand_3d("pinch", handedness=handedness))
    assert reading.action is Action.PINCH_HOLD


# --------------------------------------------------------------------- #
# 1. Tilt
# --------------------------------------------------------------------- #


def test_tilt_really_does_push_a_touching_pinch_over_the_calibrated_exit():
    """Guards the premise: without it the tilt tests below prove nothing."""
    tracker = HandGestureTracker(profile=USER_PROFILE)
    reading = tracker.update(make_hand_3d("pinch", pitch=50))
    assert reading.pinch_contact_2d > USER_PROFILE.contact_exit_2d
    assert reading.pinch_contact_3d is not None and reading.pinch_contact_3d < 0.2


def test_a_touching_pinch_stays_held_while_the_hand_tilts():
    tracker = HandGestureTracker(profile=USER_PROFILE)
    _hold_pinch(tracker)
    rescued = False
    for pitch in [p * 3 for p in range(23)] + [65] * 10:  # tilt to 66 degrees and stay
        reading = tracker.update(make_hand_3d("pinch", pitch=pitch))
        assert reading.action is Action.PINCH_HOLD, f"dropped at pitch {pitch}"
        rescued = rescued or reading.pinch_hold_rescued_3d
    assert rescued, "at 65 degrees the 2D ratio alone would have released"


def test_tilting_back_and_forth_both_ways_keeps_the_hold():
    tracker = HandGestureTracker(profile=USER_PROFILE)
    _hold_pinch(tracker)
    for pitch in (-50, 50, -40, 60, 0, 55, -55):
        for _ in range(4):
            assert tracker.update(make_hand_3d("pinch", pitch=pitch)).action is Action.PINCH_HOLD


def test_opening_a_tilted_pinch_still_releases_promptly():
    tracker = HandGestureTracker(profile=USER_PROFILE)
    _hold_pinch(tracker)
    actions = [tracker.update(make_hand_3d("open_pinch", pitch=40)).action for _ in range(10)]
    assert Action.PINCH_RELEASE in actions
    budget = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES + config.PINCH_ACTION_CONFIRM_FRAMES
    assert actions.index(Action.PINCH_RELEASE) < budget
    assert tracker.update(make_hand_3d("open_pinch", pitch=40)).pinch_end_reason == "opened"


def test_closing_into_a_fist_ends_the_drag_even_though_2d_still_reads_touching():
    tracker = HandGestureTracker(profile=USER_PROFILE)
    _hold_pinch(tracker)
    fist = make_hand_3d("fist")
    # The premise that makes this a real risk: the fist's 2D ratio is below
    # the hold threshold, so the 2D test alone would keep the "drag" alive,
    # and the 3D tip distance alone would too.
    first = tracker.update(fist)
    assert first.pinch_contact_2d < USER_PROFILE.contact_enter_2d * config.PINCH_HOLD_EXIT_MIN_RATIO
    assert first.pinch_contact_3d is not None and first.pinch_contact_3d < config.PINCH_HOLD_EXIT_3D
    actions = [tracker.update(fist).action for _ in range(20)]
    assert Action.PINCH_RELEASE in actions
    assert tracker.update(fist).pinch_end_reason == "fist"


def test_a_fist_is_never_rescued_by_3d():
    sm = _PinchStateMachine(profile=USER_PROFILE)
    held, rescued, fist_release = sm._still_held(0.9, 0.2, 0.45, Pose.POINT)
    assert (held, rescued) == (False, False)  # reach too low for the rescue
    held, rescued, fist_release = sm._still_held(0.1, 0.2, 0.45, Pose.FIST)
    assert (held, fist_release) == (False, True)


def test_3d_rescue_never_arms_a_new_pinch():
    """A tilted 'open' hand whose 3D reading happened to look close must not
    click: the 3D path only applies to an already-held pinch."""
    sm = _PinchStateMachine(profile=USER_PROFILE)
    actions = [
        sm.update(contact_2d=0.6, support_3d=0.0, pose=Pose.POINT, local_gap=2.0,
                  contact_3d=0.1, reach_3d=0.9)
        for _ in range(20)
    ]
    assert Action.PINCH_START not in actions


# --------------------------------------------------------------------- #
# 2. RELEASING hysteresis
# --------------------------------------------------------------------- #


def _sm_in_hold() -> _PinchStateMachine:
    sm = _PinchStateMachine(profile=USER_PROFILE)
    for c in [0.6] * 3 + [0.1] * 8:
        sm.update(contact_2d=c, support_3d=0.0, pose=Pose.POINT, local_gap=0.3)
    assert sm.state == sm.HOLD
    return sm


def test_a_reading_in_the_hysteresis_band_cancels_a_pending_release():
    sm = _sm_in_hold()
    for _ in range(config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
        sm.update(contact_2d=0.30, support_3d=0.0, pose=Pose.POINT, local_gap=0.3)
    assert sm.state == sm.RELEASING
    # 0.20 is above ENTER (0.1857) -- the old rule counted it toward release.
    actions = [
        sm.update(contact_2d=0.20, support_3d=0.0, pose=Pose.POINT, local_gap=0.3)
        for _ in range(10)
    ]
    assert Action.PINCH_RELEASE not in actions
    assert sm.state == sm.HOLD


def test_hold_release_threshold_is_floored_above_a_narrow_calibrated_band():
    sm = _sm_in_hold()
    # 0.22 is above the calibrated EXIT (0.2006) but under the 1.25x floor.
    for _ in range(10):
        assert sm.update(contact_2d=0.22, support_3d=0.0, pose=Pose.POINT, local_gap=0.3) is Action.PINCH_HOLD


def test_default_profile_release_threshold_is_unchanged():
    """The floor must not move the default (uncalibrated) EXIT."""
    sm = _PinchStateMachine()
    assert sm._hold_exit_threshold() == CalibrationProfile().contact_exit_2d


# --------------------------------------------------------------------- #
# 3. Tracking dropouts
# --------------------------------------------------------------------- #


def _session_with_button_down(**kwargs) -> tuple[Session, float]:
    session = Session(profile=USER_PROFILE, button_enabled=True, **kwargs)
    t = 0.0
    events = []
    for hand in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        events.append(session.step([hand], t, DT, cursor_position=(500.0, 500.0)).button_event)
        t += DT
    assert "LEFT_DOWN" in events and session.button is not None and session.button.is_down
    return session, t


def test_a_brief_dropout_does_not_end_the_drag():
    session, t = _session_with_button_down()
    frames = []
    sequence = [[]] * 3 + [[make_hand_3d("pinch", offset=(0.02, 0.0))]] * 5
    for hands in sequence:
        frames.append(session.step(hands, t, DT, cursor_position=(520.0, 500.0)))
        t += DT
    assert all(f.emergency == "" for f in frames)
    assert all(f.button_event == "NONE" for f in frames)
    assert [f.dropout_bridged for f in frames[:3]] == [("RIGHT",)] * 3
    assert session.button.is_down
    # Opening afterwards still produces exactly one LEFT_UP.
    ups = []
    for _ in range(10):
        ups.append(session.step([make_hand_3d("open_pinch")], t, DT, cursor_position=(520.0, 500.0)).button_event)
        t += DT
    assert ups.count("LEFT_UP") == 1


def _drag_positions(session: Session, t: float, xs: list[float | None]) -> list:
    """Step a pinched hand through x offsets (None = hand missing)."""
    frames = []
    for x in xs:
        hands = [] if x is None else [make_hand_3d("pinch", offset=(x, 0.0))]
        frames.append(session.step(hands, t, DT, cursor_position=(500.0, 500.0)))
        t += DT
    return frames


def test_the_cursor_holds_exactly_still_while_a_dropout_is_bridged():
    """Measured on the cursor POSITION: during a moving drag the smoothing
    filter would otherwise keep easing the cursor (and, with the button down,
    keep dragging) with no hand in view."""
    session, t = _session_with_button_down()
    moving = [-0.006 * i for i in range(1, 16)]
    frames = _drag_positions(session, t, moving + [None] * 4)
    bridged = frames[len(moving):]
    assert all(f.dropout_bridged == ("RIGHT",) for f in bridged)
    positions = {(round(f.cursor.position.x, 9), round(f.cursor.position.y, 9)) for f in bridged}
    last_real = frames[len(moving) - 1].cursor.position
    assert positions == {(round(last_real.x, 9), round(last_real.y, 9))}
    assert all(f.cursor.movement_state == "DROPOUT_HOLD" for f in bridged)


def test_the_returning_hand_causes_no_jump():
    session, t = _session_with_button_down()
    moving = [-0.006 * i for i in range(1, 16)]
    # The hand kept moving during the 4-frame gap, then reappears 0.03 away.
    back = [-0.006 * i for i in range(20, 30)]
    frames = _drag_positions(session, t, moving + [None] * 4 + back)
    xs = [f.cursor.position.x for f in frames]
    normal_steps = [abs(b - a) for a, b in pairwise(xs[5:len(moving)])]
    return_step = abs(xs[len(moving) + 4] - xs[len(moving) + 3])
    assert return_step <= max(normal_steps) + 1e-9, "the gap's movement was applied as one jump"


def test_a_non_advancing_clock_never_extends_a_bridge():
    """dt=0 / a frozen clock must end the bridge, never keep it alive."""
    session, t = _session_with_button_down()
    emergencies = []
    for _ in range(5):
        frame = session.step([], t, 0.0)  # clock does not advance
        emergencies.append(frame.emergency)
    assert emergencies[0] == "hand lost"
    assert not session.button.is_down


def test_label_flip_distance_agrees_with_the_cursor_continuity_rule():
    """A relabel farther than the cursor's continuity distance is an
    ownership switch there (button force-released); the gesture engine must
    not carry the pinch across it either, or the two layers disagree."""
    assert config.GESTURE_LABEL_FLIP_MAX_DIST == config.CURSOR_HAND_CONTINUITY_DIST
    engine = GestureEngine(profile=USER_PROFILE)
    for hand in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        engine.update([hand])
    gap = config.CURSOR_HAND_CONTINUITY_DIST * 1.25
    readings = engine.update([make_hand_3d("pinch", handedness="LEFT", offset=(gap, 0.0))])
    assert readings["LEFT"].action is Action.NONE
    assert engine.label_flips == 0


def test_turning_tracking_off_forgets_gesture_state():
    from holocontrol.capabilities import Capability, CapabilitySet

    caps = CapabilitySet(hand_tracking=True)
    session = Session(profile=USER_PROFILE, capabilities=caps)
    t = 0.0
    for hand in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        session.step([hand], t, DT)
        t += DT
    caps.request({Capability.HAND_TRACKING: False}, confirmed=True)
    session.step([make_hand_3d("pinch")], t, DT)
    t += DT
    caps.request({Capability.HAND_TRACKING: True}, confirmed=True)
    reading = session.step([make_hand_3d("pinch", handedness="LEFT")], t, DT).readings["LEFT"]
    assert reading.action is Action.NONE  # no inherited HOLD
    assert session.engine.label_flips == 0


def test_a_dropout_longer_than_the_grace_period_releases_the_button():
    session, t = _session_with_button_down()
    emergency_frame = None
    for i in range(20):
        frame = session.step([], t, DT)
        t += DT
        if frame.emergency:
            emergency_frame = i
            assert frame.emergency == "hand lost"
            break
    assert emergency_frame is not None
    # Bounded: never later than the grace period plus the frame that expires it.
    assert emergency_frame * DT <= config.HAND_DROPOUT_GRACE_SECONDS + DT + 1e-9
    assert not session.button.is_down


def test_no_bridge_when_nothing_is_held():
    session = Session(profile=USER_PROFILE, button_enabled=True)
    t = 0.0
    for _ in range(8):
        session.step([make_hand_3d("open_pinch")], t, DT)
        t += DT
    frame = session.step([], t, DT)
    assert frame.dropout_bridged == ()
    assert frame.cursor.active is False


# --------------------------------------------------------------------- #
# 4. Label flips
# --------------------------------------------------------------------- #


def test_a_label_flip_keeps_the_pinch_in_the_gesture_engine():
    engine = GestureEngine(profile=USER_PROFILE)
    for hand in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        readings = engine.update([hand])
    assert readings["RIGHT"].action is Action.PINCH_HOLD
    readings = engine.update([make_hand_3d("pinch", handedness="LEFT")])
    assert readings["LEFT"].action is Action.PINCH_HOLD
    assert engine.label_flips == 1


def test_a_label_flip_mid_drag_does_not_release_the_button():
    session, t = _session_with_button_down()
    frames = []
    for label in ["LEFT"] * 3 + ["RIGHT"] * 3:
        frames.append(session.step([make_hand_3d("pinch", handedness=label)], t, DT))
        t += DT
    assert all(f.emergency == "" for f in frames)
    assert session.button.is_down


def test_a_distant_new_hand_is_not_treated_as_a_label_flip():
    engine = GestureEngine(profile=USER_PROFILE)
    for hand in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        engine.update([hand])
    readings = engine.update([make_hand_3d("pinch", handedness="LEFT", offset=(-0.35, 0.0))])
    assert readings["LEFT"].action is Action.NONE  # fresh tracker, UNARMED
    assert engine.label_flips == 0


# --------------------------------------------------------------------- #
# 5. Control-hand switch
# --------------------------------------------------------------------- #


def test_a_second_hand_entering_does_not_take_control_mid_pinch():
    session = Session(profile=USER_PROFILE, button_enabled=True)
    t = 0.0
    # The control hand is the non-preferred label, so the preferred one
    # appearing would normally take over after a few confirm frames.
    for hand in [make_hand_3d("open_pinch", handedness="LEFT")] * 8 + [
        make_hand_3d("pinch", handedness="LEFT")
    ] * 8:
        session.step([hand], t, DT, cursor_position=(500.0, 500.0))
        t += DT
    assert session.button.is_down
    frames = []
    for _ in range(config.CURSOR_HAND_SWITCH_CONFIRM_FRAMES * 3):
        hands = [
            make_hand_3d("pinch", handedness="LEFT"),
            make_hand_3d("open_pinch", handedness="RIGHT", offset=(-0.35, 0.0)),
        ]
        frames.append(session.step(hands, t, DT, cursor_position=(500.0, 500.0)))
        t += DT
    assert all(f.emergency == "" for f in frames)
    assert session.button.is_down


# --------------------------------------------------------------------- #
# FIST during a drag (docs/analysis/INTERACTION_MODEL.md)
# --------------------------------------------------------------------- #


def test_a_fist_reading_during_a_genuine_pinch_never_ends_the_drag(monkeypatch):
    """Curled middle/ring/pinky during a pinch can read as FIST; while the 3D
    reach proves the index is out and pinching, the drag must survive -- for
    as long as it lasts (there is no fist hold that means anything else)."""
    session, t = _session_with_button_down()
    monkeypatch.setattr(HandGestureTracker, "_classify_pose_from_smoothed", lambda self, f: Pose.FIST)
    frames = []
    for _ in range(int(3.0 / DT)):
        frames.append(session.step([make_hand_3d("pinch")], t, DT, cursor_position=(500.0, 500.0)))
        t += DT
    assert all(f.button_event == "NONE" and f.emergency == "" for f in frames)
    assert session.button.is_down


def test_a_real_fist_during_a_drag_releases_the_button_then_clutches():
    session, t = _session_with_button_down()
    frames = []
    for _ in range(12):
        frames.append(session.step([make_hand_3d("fist")], t, DT, cursor_position=(500.0, 500.0)))
        t += DT
    ups = [i for i, f in enumerate(frames) if f.button_event == "LEFT_UP"]
    assert len(ups) == 1, [f.button_event for f in frames]
    assert not session.button.is_down
    # The clutch only takes the cursor once the button is up.
    clutched = [i for i, f in enumerate(frames) if f.interaction == "CLUTCH"]
    assert clutched and clutched[0] >= ups[0]
    assert all(f.emergency == "" for f in frames)


def test_without_world_landmarks_behaviour_falls_back_to_2d():
    """No world landmarks -> no rescue, no fist rule: the plain 2D decision."""
    hand = make_hand_3d("pinch", pitch=65)
    flat = Hand(hand.points, hand.handedness, hand.score, None)
    tracker = HandGestureTracker(profile=USER_PROFILE)
    for h in [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8:
        tracker.update(Hand(h.points, h.handedness, h.score, None))
    actions = [tracker.update(flat).action for _ in range(10)]
    assert Action.PINCH_RELEASE in actions
    assert tracker.update(flat).pinch_contact_3d is None


# --------------------------------------------------------------------- #
# Observability: metrics and overlay text
# --------------------------------------------------------------------- #


def test_metrics_count_pinch_ends_by_reason_in_virtual_mode():
    from holocontrol.app.metrics import SessionMetrics

    session = Session(profile=USER_PROFILE)  # no button: virtual mode
    metrics = SessionMetrics()
    t = 0.0
    sequence = (
        [make_hand_3d("open_pinch")] * 8 + [make_hand_3d("pinch")] * 8 + [make_hand_3d("open_pinch")] * 8
        + [make_hand_3d("pinch")] * 8 + [None] * 10  # second pinch: hand leaves for good
    )
    for hand in sequence:
        metrics.observe(session.step([] if hand is None else [hand], t, DT))
        t += DT
    assert metrics.pinches == 2
    assert metrics.pinch_ends == {"opened": 1, "interrupted": 1}
    assert metrics.dropout_bridges == 1
    lines = "\n".join(metrics.summary_lines())
    assert "pinches             2" in lines
    assert "ended: interrupted" in lines


def test_overlay_diag_names_the_bridge_and_the_last_end():
    from holocontrol.app.headless import format_pinch_diag
    from holocontrol.app.metrics import SessionMetrics

    session, t = _session_with_button_down()
    metrics = SessionMetrics()
    frame = session.step([], t, DT)
    metrics.observe(frame)
    diag = format_pinch_diag(frame, metrics)
    assert "BRIDGING RIGHT" in diag[0]
    assert diag[1].startswith("PINCH END")
    assert "bridges 1" in diag[2]
