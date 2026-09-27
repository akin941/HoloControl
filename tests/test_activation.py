"""Session-level activation safety (docs/analysis/ACTIVATION.md).

DISARMED --open palm dwell--> ARMED --fresh index pinch--> ACTIVE, with the
confirming pinch consumed (never a click), FIST and sustained hand loss
disarming, and every existing button-release guarantee intact. These drive
the real Session (gesture engine, cursor, button, click tracker, gate) with
synthetic hands and explicit timestamps, and assert on button events -- the
thing that would reach the OS.
"""

from __future__ import annotations

import random

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.control_gate import ControlGate
from holocontrol.synthetic import FingerStates, make_hand
from holocontrol.vision.landmarks import Hand, Point3D

POS = (500.0, 500.0)


def open_hand(handedness: str = "RIGHT") -> Hand:
    return make_hand(FingerStates(True, True, True, True), thumb_gap=0.7, handedness=handedness)


def pinch_hand(dx: float = 0.0, handedness: str = "RIGHT") -> Hand:
    hand = make_hand(FingerStates(True, False, False, False), thumb_gap=0.04,
                     thumb_anchor="index", handedness=handedness)
    if dx:
        hand = Hand(tuple(Point3D(p.x + dx, p.y, p.z) for p in hand.points), hand.handedness,
                    hand.score, hand.world_landmarks)
    return hand


def fist_hand() -> Hand:
    return make_hand(FingerStates(False, False, False, False))


def shifted(hand: Hand, dx: float) -> Hand:
    return Hand(tuple(Point3D(p.x + dx, p.y, p.z) for p in hand.points), hand.handedness,
                hand.score, hand.world_landmarks)


class Driver:
    """Steps a gated, button-enabled Session on an explicit clock."""

    def __init__(self, *, dt: float = 1.0 / 30.0, gate: ControlGate | None = None, jitter: float = 0.0,
                 seed: int = 0) -> None:
        self.session = Session(button_enabled=True, gate=gate or ControlGate())
        self.t = 0.0
        self.dt = dt
        self.jitter = jitter
        self.rng = random.Random(seed)
        self.frames: list = []

    def hold(self, hands, seconds: float) -> list:
        out = []
        end = self.t + seconds
        while self.t < end - 1e-9:
            step = self.dt * (1 + self.rng.uniform(-self.jitter, self.jitter)) if self.jitter else self.dt
            frame = self.session.step(list(hands), self.t, step, len(self.frames), cursor_position=POS)
            self.frames.append(frame)
            out.append(frame)
            self.t += step
        return out

    def arm(self) -> list:
        """Hold an open palm until ARMED (pose recognition takes a few frames,
        so at low frame rates this is a little longer than the dwell)."""
        frames = []
        for _ in range(400):
            frames += self.hold([open_hand()], self.dt)
            if frames[-1].control_state == "ARMED":
                return frames
        raise AssertionError("never armed")

    def activate(self) -> list:
        self.arm()
        frames = self.hold([pinch_hand()], 0.5)
        assert frames[-1].control_state == "ACTIVE"
        return frames

    def release(self) -> list:
        return self.hold([open_hand()], 0.5)


def events(frames) -> list[str]:
    return [f.button_event for f in frames if f.button_event != "NONE"]


# --------------------------------------------------------------------- #
# Activation
# --------------------------------------------------------------------- #


def test_open_palm_alone_never_activates():
    d = Driver()
    frames = d.hold([open_hand()], 20.0)
    assert not any(f.output_allowed for f in frames)
    assert "ARMED" in {f.control_state for f in frames}
    assert events(frames) == []


def test_open_palm_dwell_enters_armed_with_progress():
    d = Driver()
    frames = d.hold([open_hand()], config.CONTROL_ENGAGE_HOLD_SECONDS + 0.2)
    arming = [f for f in frames if f.control_state == "ARMING"]
    assert arming and arming[-1].gate_progress > 0.9
    assert frames[-1].control_state == "ARMED"
    assert frames[-1].confirm_remaining > 0.0


def test_a_pinch_made_before_arming_cannot_confirm():
    d = Driver()
    early = d.hold([open_hand()], 0.3) + d.hold([pinch_hand()], 0.6)  # a pinch while DISARMED
    assert all(f.control_state in ("DISARMED", "ARMING") for f in early)
    d.hold([pinch_hand()], 1.0)  # still held...
    frames = d.hold([open_hand()], config.CONTROL_ENGAGE_HOLD_SECONDS + 0.2)  # ...released, then dwell
    assert frames[-1].control_state == "ARMED"
    assert not any(f.output_allowed for f in d.frames)


def test_a_fresh_pinch_after_arming_activates():
    d = Driver()
    d.arm()
    frames = d.hold([pinch_hand()], 0.5)
    activations = [f for f in frames if f.gate_activated]
    assert len(activations) == 1
    assert activations[0].control_state == "ACTIVE"
    assert activations[0].consumed_pinches == ("index",)


def test_armed_times_out_back_to_disarmed():
    d = Driver()
    d.arm()
    frames = d.hold([open_hand()], config.CONTROL_ARM_CONFIRM_SECONDS + 0.2)
    reasons = [f.disarm_reason for f in frames if f.disarm_reason]
    assert reasons == ["confirm_timeout"]
    # ...and the open palm is still held, so it simply re-arms: never ACTIVE.
    assert not any(f.output_allowed for f in d.frames)


# --------------------------------------------------------------------- #
# The confirming pinch is consumed
# --------------------------------------------------------------------- #


def test_the_confirmation_pinch_produces_zero_click_events():
    d = Driver()
    d.arm()
    frames = d.hold([pinch_hand()], 1.0) + d.release()
    assert events(frames) == []
    assert d.session.button.is_down is False


def test_holding_and_moving_the_confirmation_pinch_produces_no_click_or_drag():
    d = Driver()
    d.arm()
    frames = []
    for i in range(40):
        frames += d.hold([pinch_hand(dx=0.004 * i)], 1.0 / 30.0)
    assert events(frames) == []
    assert all(f.drag_distance_points == 0.0 for f in frames)
    assert d.session.button.is_down is False


def test_release_then_a_fresh_pinch_is_a_normal_click():
    d = Driver()
    d.activate()
    d.release()
    frames = d.hold([pinch_hand()], 0.5) + d.release()
    assert events(frames) == ["LEFT_DOWN", "LEFT_UP"]


def test_the_first_click_needs_a_full_release_of_the_confirmation_pinch():
    """A wobble of the confirmation pinch (RELEASING and back to HOLD) is
    still the same pinch: it must not become a click."""
    d = Driver()
    d.arm()
    frames = d.hold([pinch_hand()], 0.4)
    wobble = make_hand(FingerStates(True, False, False, False), thumb_gap=0.6, thumb_anchor="index")
    frames += d.hold([wobble], 2.0 / 30.0)
    assert d.session.engine._trackers["RIGHT"]._pinch_sm.state == "RELEASING"
    frames += d.hold([pinch_hand()], 0.4)
    assert d.session.engine._trackers["RIGHT"]._pinch_sm.state == "HOLD"
    assert events(frames) == []


# --------------------------------------------------------------------- #
# Disarming
# --------------------------------------------------------------------- #


def test_fist_disarms_active_after_the_configured_hold_without_stillness():
    d = Driver()
    d.activate()
    d.release()
    frames = []
    for i in range(int((config.CONTROL_DISENGAGE_HOLD_SECONDS + 0.5) * 30)):
        frames += d.hold([shifted(fist_hand(), 0.01 * (i % 5))], 1.0 / 30.0)  # moving fist
    disarm = next(i for i, f in enumerate(frames) if f.disarm_reason)
    assert frames[disarm].disarm_reason == "fist"
    # Pose confirmation (a few frames) + the hold, and never more.
    assert disarm * (1.0 / 30.0) <= config.CONTROL_DISENGAGE_HOLD_SECONDS + 0.3


def test_fist_while_dragging_releases_the_button():
    d = Driver()
    d.activate()
    d.release()
    d.hold([pinch_hand()], 0.3)
    assert d.session.button.is_down
    frames = d.hold([fist_hand()], config.CONTROL_DISENGAGE_HOLD_SECONDS + 0.5)
    up = next(i for i, f in enumerate(frames) if f.button_event == "LEFT_UP" or f.emergency)
    assert up * (1.0 / 30.0) <= 0.4, "a fist must end a drag well before the disarm hold"
    assert d.session.button.is_down is False
    assert frames[-1].control_state == "DISARMED"


def test_a_short_dropout_does_not_disarm_or_drop_the_drag():
    d = Driver()
    d.activate()
    d.release()
    d.hold([pinch_hand()], 0.3)
    frames = d.hold([], 0.1) + d.hold([pinch_hand()], 0.3)
    assert all(f.control_state == "ACTIVE" for f in frames)
    assert all(not f.emergency for f in frames)
    assert d.session.button.is_down


def test_sustained_hand_loss_disarms():
    d = Driver()
    d.activate()
    d.release()
    frames = d.hold([], config.CONTROL_ACTIVE_HAND_LOSS_SECONDS + 0.3)
    reasons = [f.disarm_reason for f in frames if f.disarm_reason]
    assert reasons == ["hand_lost"]
    assert frames[-1].control_state == "DISARMED"
    timer = [f.hand_lost_for for f in frames if f.control_state == "ACTIVE"]
    assert timer == sorted(timer) and timer[-1] > config.CONTROL_ACTIVE_HAND_LOSS_SECONDS - 0.1


def test_sustained_hand_loss_with_the_button_down_guarantees_up():
    d = Driver()
    d.activate()
    d.release()
    d.hold([pinch_hand()], 0.3)
    assert d.session.button.is_down
    frames = d.hold([], config.CONTROL_ACTIVE_HAND_LOSS_SECONDS + 0.5)
    released = next(i for i, f in enumerate(frames) if f.emergency)
    assert released * (1.0 / 30.0) <= config.HAND_DROPOUT_GRACE_SECONDS + 1.0 / 30.0 + 1e-9
    assert d.session.button.is_down is False
    assert frames[-1].control_state == "DISARMED"
    assert "LEFT_DOWN" not in events(frames)


def test_disarming_by_the_gate_while_the_button_is_down_releases_it():
    """Belt and braces: whatever disarms, a held button is released on that
    frame (here: a keyboard toggle mid-drag)."""
    d = Driver()
    d.activate()
    d.release()
    d.hold([pinch_hand()], 0.3)
    assert d.session.button.is_down
    d.session.gate.toggle()
    frame = d.hold([pinch_hand()], 1.0 / 30.0)[0]
    assert d.session.button.is_down is False
    assert frame.emergency.startswith("disarmed")


def test_a_second_hand_cannot_take_ownership_during_an_active_drag():
    d = Driver()
    d.hold([open_hand("LEFT")], config.CONTROL_ENGAGE_HOLD_SECONDS + 0.2)
    d.hold([pinch_hand(handedness="LEFT")], 0.5)
    d.hold([open_hand("LEFT")], 0.5)
    d.hold([pinch_hand(handedness="LEFT")], 0.3)
    assert d.session.button.is_down and d.frames[-1].control_state == "ACTIVE"
    intruder = shifted(open_hand("RIGHT"), -0.35)
    frames = d.hold([pinch_hand(handedness="LEFT"), intruder], 1.0)
    assert all(not f.emergency for f in frames)
    assert all(f.control_state == "ACTIVE" for f in frames)
    assert d.session.button.is_down


# --------------------------------------------------------------------- #
# Time, not frames
# --------------------------------------------------------------------- #


def _flow_timings(dt: float, jitter: float = 0.0) -> tuple[float, float, list[str]]:
    """(dwell, confirmation window, click events of a post-activation pinch),
    all measured on the gate's own clock: the dwell from the first ARMING
    frame, so the pose classifier's frame-counted recognition latency (which
    is not part of the gate) is excluded."""
    d = Driver(dt=dt, jitter=jitter, seed=4)
    frames = d.arm()
    arming_start = next(f.t for f in frames if f.control_state == "ARMING")
    dwell = frames[-1].t - arming_start
    d.hold([pinch_hand()], 0.6)
    d.hold([open_hand()], 0.6)
    after = d.hold([pinch_hand()], 0.6) + d.hold([open_hand()], 0.6)
    d2 = Driver(dt=dt, jitter=jitter, seed=5)
    armed_frames = d2.arm()
    armed_at = armed_frames[-1].t
    timeout = d2.hold([open_hand()], config.CONTROL_ARM_CONFIRM_SECONDS + 1.0)
    timed_out_at = next(f.t for f in timeout if f.disarm_reason == "confirm_timeout")
    return dwell, timed_out_at - armed_at, events(after)


def test_low_and_variable_frame_rates_keep_the_same_timings():
    for dt, jitter in ((1.0 / 30.0, 0.0), (1.0 / 10.0, 0.0), (1.0 / 15.0, 0.6), (1.0 / 60.0, 0.3)):
        dwell, window, clicks = _flow_timings(dt, jitter)
        frame = dt * (1 + jitter)
        assert abs(dwell - config.CONTROL_ENGAGE_HOLD_SECONDS) <= frame + 1e-9, (dt, dwell)
        assert abs(window - config.CONTROL_ARM_CONFIRM_SECONDS) <= frame + 1e-9, (dt, window)
        assert clicks == ["LEFT_DOWN", "LEFT_UP"], (dt, clicks)


# --------------------------------------------------------------------- #
# Observability
# --------------------------------------------------------------------- #


def test_session_summary_and_overlay_report_the_gate():
    from holocontrol.app.headless import format_gate_diag
    from holocontrol.app.metrics import SessionMetrics

    d = Driver()
    metrics = SessionMetrics()
    d.arm()
    d.hold([open_hand()], config.CONTROL_ARM_CONFIRM_SECONDS + 0.2)  # confirmation times out
    d.arm()  # ...so arm again, then confirm
    d.hold([pinch_hand()], 0.4)
    d.release()
    d.hold([], config.CONTROL_ACTIVE_HAND_LOSS_SECONDS + 0.2)
    for f in d.frames:
        metrics.observe(f)
    assert metrics.arms == 2
    assert metrics.activations == 1
    assert metrics.consumed_confirmations == 1
    assert metrics.disarms == {"confirm_timeout": 1, "hand_lost": 1}
    assert metrics.last_disarm_reason == "hand_lost"
    text = "\n".join(metrics.summary_lines())
    assert "activated           1" in text and "disarmed: hand_lost" in text
    armed_frame = next(f for f in d.frames if f.control_state == "ARMED")
    assert format_gate_diag(armed_frame, metrics)[0].startswith("GATE        ARMED confirm")


def test_virtual_mode_summary_has_no_gate_section():
    from holocontrol.app.metrics import SessionMetrics

    session = Session()  # no gate: virtual mode
    metrics = SessionMetrics()
    for i in range(10):
        metrics.observe(session.step([open_hand()], i / 30, 1 / 30))
    assert "activated" not in "\n".join(metrics.summary_lines())


def test_replay_rebuilds_the_gate_so_a_confirmation_is_not_replayed_as_a_click():
    from holocontrol.pose_eval import hand_record
    from holocontrol.replay import replay

    dt = 1.0 / 30.0
    timeline = (
        [open_hand()] * 55 + [pinch_hand()] * 12 + [open_hand()] * 15
        + [pinch_hand()] * 8 + [open_hand()] * 15
    )
    frames = [
        {"seq": i, "t": i * dt, "dt": dt, "hands": [hand_record(h)]} for i, h in enumerate(timeline)
    ]
    _gated, gated_metrics = replay({"mirror": False, "gate": {"enabled": True}}, frames)
    _ungated, ungated_metrics = replay({"mirror": False}, frames)
    assert gated_metrics.activations == 1
    assert gated_metrics.clicks == 1  # the confirmation pinch was consumed
    assert ungated_metrics.clicks == 2


def test_a_keyboard_activation_mid_closing_pinch_does_not_click():
    """Input-safety review: SPACE pressed while a pinch is CLOSING (contact
    seen, not yet confirmed) must not let that pinch's later PINCH_START
    become a click."""
    d = Driver()
    d.hold([open_hand()], 0.3)
    sm = d.session.engine._trackers["RIGHT"]._pinch_sm
    for _ in range(10):  # step until the detector has seen contact but not confirmed it
        d.hold([pinch_hand()], 1.0 / 30.0)
        if sm.state == "CLOSING":
            break
    assert sm.state == "CLOSING"
    d.session.gate.toggle()
    frames = d.hold([pinch_hand()], 0.5) + d.release()
    assert frames[0].gate_activated and frames[0].consumed_pinches == ("index",)
    assert events(frames) == []
    frames = d.hold([pinch_hand()], 0.4) + d.release()
    assert events(frames) == ["LEFT_DOWN", "LEFT_UP"]


def test_a_right_click_or_scroll_pinch_held_at_activation_is_consumed_too():
    from holocontrol.gestures.types import CalibrationProfile

    profile = CalibrationProfile(middle_contact_enter_2d=0.35, middle_contact_exit_2d=0.5,
                                 middle_local_gap_enter=0.8)
    session = Session(profile=profile, button_enabled=True, right_button_enabled=True,
                      gate=ControlGate())
    far = make_hand(FingerStates(), thumb_gap=0.60, thumb_anchor="middle")
    middle = make_hand(FingerStates(), thumb_gap=0.05, thumb_anchor="middle")
    t, dt, frames = 0.0, 1.0 / 30.0, []
    for hands in [[far]] * 10 + [[middle]] * 12:
        frames.append(session.step(hands, t, dt, cursor_position=POS))
        t += dt
    assert session.engine._trackers["RIGHT"]._middle_pinch_sm.state in ("PINCHED", "HOLD")
    session.gate.toggle()
    for hands in [[middle]] * 15 + [[far]] * 15:
        frames.append(session.step(hands, t, dt, cursor_position=POS))
        t += dt
    activation = next(f for f in frames if f.gate_activated)
    assert "middle" in activation.consumed_pinches
    assert all(f.right_button_event == "NONE" for f in frames)


def test_a_different_hand_taking_over_an_active_session_disarms():
    """When the control hand leaves while another hand is visible, the
    ownership rules hand the cursor to that hand; it must activate for itself."""
    d = Driver()
    d.hold([open_hand("LEFT")], config.CONTROL_ENGAGE_HOLD_SECONDS + 0.2)
    d.hold([pinch_hand(handedness="LEFT")], 0.4)
    d.hold([open_hand("LEFT")], 0.3)
    assert d.frames[-1].control_state == "ACTIVE"
    other = shifted(open_hand("RIGHT"), -0.35)
    frames = d.hold([open_hand("LEFT"), other], 0.2) + d.hold([other], 1.0)
    assert [f.disarm_reason for f in frames if f.disarm_reason] == ["hand_changed"]
    assert frames[-1].control_state != "ACTIVE"


def test_a_keyboard_disarm_mid_drag_releases_and_names_the_reason():
    d = Driver()
    d.activate()
    d.release()
    d.hold([pinch_hand()], 0.3)
    d.session.gate.toggle()
    frame = d.hold([pinch_hand()], 1.0 / 30.0)[0]
    assert frame.disarm_reason == "toggle"
    assert frame.emergency == "disarmed (toggle)"
    assert d.session.button.is_down is False


def test_replay_applies_recorded_keyboard_toggles():
    from holocontrol.pose_eval import hand_record
    from holocontrol.replay import replay

    dt = 1.0 / 30.0
    timeline = [open_hand()] * 5 + [pinch_hand()] * 8 + [open_hand()] * 12
    frames = []
    for i, h in enumerate(timeline):
        record = {"seq": i, "t": i * dt, "dt": dt, "hands": [hand_record(h)]}
        if i == 3:  # SPACE pressed between frames 2 and 3
            record["gate"] = {"toggled_before": True}
        frames.append(record)
    _res, with_toggle = replay({"mirror": False, "gate": {"enabled": True}}, frames)
    for f in frames:
        f.pop("gate", None)
    _res, without = replay({"mirror": False, "gate": {"enabled": True}}, frames)
    assert with_toggle.clicks == 1
    assert without.clicks == 0
