"""Session-level safety of the gate-free interaction model
(docs/analysis/INTERACTION_MODEL.md).

With the activation gate gone, a visible hand controls the pointer at once.
What still has to hold, and is pinned here: no stuck button on any hand loss,
the 150 ms dropout bridge, no cursor jump when a hand comes back, no second
hand stealing a drag, and the same behaviour at any frame rate.
"""

from __future__ import annotations

import pytest

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.synthetic import make_hand_3d
from holocontrol.vision.landmarks import Hand, Point3D

PROFILE = CalibrationProfile(
    contact_enter_2d=0.2974, contact_exit_2d=0.3699, local_gap_enter=1.0,
    min_pose_score=0.771, pose_min_margin=0.15,
)
POS = (500.0, 500.0)


def hand(shape: str, dx: float = 0.0, label: str = "RIGHT") -> Hand:
    return make_hand_3d(shape, offset=(dx, 0.0), handedness=label)


class Drive:
    def __init__(self, fps: float = 30.0) -> None:
        self.session = Session(profile=PROFILE, button_enabled=True, mirror=False)
        self.dt = 1.0 / fps
        self.t = 0.0
        self.frames: list = []

    def step(self, hands: list[Hand]):
        self.t += self.dt
        f = self.session.step(hands, self.t, self.dt, len(self.frames), cursor_position=POS)
        self.frames.append(f)
        return f

    def run(self, hands: list[Hand], n: int) -> list:
        return [self.step(hands) for _ in range(n)]

    def seconds(self, s: float) -> int:
        return max(1, round(s / self.dt))


def pressed(d: Drive) -> None:
    d.run([hand("open_pinch")], d.seconds(0.3))
    d.run([hand("pinch")], d.seconds(0.2))
    assert d.session.button.is_down


def test_a_pinch_clicks_with_no_activation_step_first():
    d = Drive()
    d.run([hand("open_pinch")], 4)  # just long enough to see the fingers apart
    d.run([hand("pinch")], 2)
    d.run([hand("open_pinch")], 3)
    assert [f.button_event for f in d.frames if f.button_event != "NONE"] == ["LEFT_DOWN", "LEFT_UP"]


def test_an_open_palm_dwell_means_nothing_special():
    """Holding an open hand still (the old arming gesture) changes nothing:
    the next pinch is an ordinary click, not a consumed confirmation."""
    d = Drive()
    d.run([hand("open_pinch")], d.seconds(3.0))
    d.run([hand("pinch")], 3)
    d.run([hand("open_pinch")], 4)
    assert [f.button_event for f in d.frames if f.button_event != "NONE"] == ["LEFT_DOWN", "LEFT_UP"]
    assert all(f.interaction in ("TRACKING", "PRESSED") for f in d.frames[5:])


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_a_brief_dropout_keeps_the_drag(fps):
    d = Drive(fps)
    pressed(d)
    gap = int(config.HAND_DROPOUT_GRACE_SECONDS * fps) - 1  # strictly within the grace
    frames = d.run([], gap) + d.run([hand("pinch", 0.01)], 4)
    assert all(f.emergency == "" and f.button_event == "NONE" for f in frames)
    assert d.session.button.is_down


@pytest.mark.parametrize("fps", [15.0, 30.0, 60.0])
def test_sustained_hand_loss_releases_the_button_after_the_grace(fps):
    d = Drive(fps)
    pressed(d)
    lost_at = d.t
    frames = d.run([], d.seconds(1.0))
    released = [f for f in frames if f.emergency]
    assert len(released) == 1 and released[0].emergency == "hand lost"
    # Released on the first frame past the grace, measured on the clock.
    assert released[0].t - lost_at <= config.HAND_DROPOUT_GRACE_SECONDS + 1.0 / fps + 1e-9
    assert not d.session.button.is_down
    assert all(f.button_state == "UP" for f in frames[frames.index(released[0]):])


def test_a_hand_coming_back_elsewhere_does_not_jump_the_cursor():
    d = Drive()
    for i in range(20):
        d.step([hand("open_pinch", dx=0.004 * i)])
    before = d.frames[-1].cursor.position
    d.run([], d.seconds(2.0))  # long loss: the old gate would have disarmed here
    back = d.step([hand("open_pinch", dx=-0.25)])  # returns far away
    assert back.cursor.position == before
    assert (back.cursor.cursor_dx, back.cursor.cursor_dy) == (0.0, 0.0)
    # ...and then tracks relative to where it came back, from where it stopped.
    for i in range(1, 15):
        d.step([hand("open_pinch", dx=-0.25 + 0.004 * i)])
    assert d.frames[-1].cursor.position.x > before.x
    assert d.frames[-1].interaction == "TRACKING"


def test_a_second_hand_cannot_steal_a_drag_from_the_preferred_hand():
    d = Drive()
    pressed(d)
    frames = []
    for _ in range(config.CURSOR_HAND_SWITCH_CONFIRM_FRAMES * 3):
        frames.append(d.step([hand("pinch"), hand("open_pinch", dx=-0.35, label="LEFT")]))
    assert all(f.emergency == "" and f.button_event == "NONE" for f in frames)
    assert all(f.cursor.control_hand == "RIGHT" for f in frames)
    assert d.session.button.is_down


def test_a_fist_during_a_drag_releases_before_the_clutch_takes_over():
    d = Drive()
    pressed(d)
    frames = d.run([hand("fist")], 12)
    up = next(i for i, f in enumerate(frames) if f.button_event == "LEFT_UP")
    clutch = next(i for i, f in enumerate(frames) if f.interaction == "CLUTCH")
    assert clutch >= up
    assert all(f.button_state == "UP" for f in frames[up:])
    assert not d.session.button.is_down


def test_interaction_state_is_derived_every_frame():
    d = Drive()
    assert d.step([]).interaction == "NO_HAND"
    d.run([hand("open_pinch")], 5)
    assert d.frames[-1].interaction == "TRACKING"
    d.run([hand("pinch")], 3)
    assert d.frames[-1].interaction == "PRESSED"
    d.run([hand("open_pinch")], 3)
    d.run([hand("fist")], 8)
    assert d.frames[-1].interaction == "CLUTCH"
    assert d.step([]).interaction == "NO_HAND"


def _shift(h: Hand, dx: float) -> Hand:
    return Hand(tuple(Point3D(p.x + dx, p.y, p.z) for p in h.points), h.handedness, h.score,
                h.world_landmarks)


# --------------------------------------------------------------------- #
# An emergency frame can never also press (safety review, 2026-09-27)
# --------------------------------------------------------------------- #


class _LoggingButton:
    def __init__(self) -> None:
        self.log: list[str] = []
        self.disabled = False

    def left_down(self, click_state: int = 1) -> None:
        self.log.append("DOWN")

    def left_up(self, click_state: int = 1) -> None:
        self.log.append("UP")

    def disable(self) -> None:
        self.disabled = True

    def close(self) -> None:
        pass


def _output_with_log():
    from holocontrol.app.outputs import RealOutput

    button = _LoggingButton()
    real = RealOutput(enabled=True, dry_run=True, button_enabled=True)
    real.install(real_cursor=None, real_button=button, drag_gate=None)
    return real, button


def _os_button_down(log: list[str]) -> bool:
    return bool(log) and log[-1] == "DOWN"


@pytest.mark.parametrize("leave_at", range(0, 8))
def test_an_ownership_switch_on_the_frame_a_pinch_starts_never_leaves_the_os_button_down(leave_at):
    """The RIGHT (preferred) hand is in control, open; the LEFT hand pinches;
    the RIGHT hand leaves on some frame. If that frame is also the LEFT
    pinch's START, the frame used to carry an emergency release AND a
    LEFT_DOWN: RealOutput posted UP then DOWN, leaving the OS button held
    while Session believed it was up. The gate used to hide this by
    disarming on the ownership switch."""
    session = Session(profile=PROFILE, button_enabled=True)
    real, button = _output_with_log()
    t, dt = 0.0, 1.0 / 30.0
    for _ in range(20):
        t += dt
        hands = [hand("open_pinch", 0.1, "RIGHT"), hand("open_pinch", -0.2, "LEFT")]
        real.apply(session.step(hands, t, dt, 0, cursor_position=POS), None)
    for i in range(20):
        t += dt
        hands = [hand("pinch", -0.2, "LEFT")]
        if i < leave_at:
            hands.append(hand("open_pinch", 0.1, "RIGHT"))
        frame = session.step(hands, t, dt, 0, cursor_position=POS)
        assert not (frame.emergency and frame.button_event == "LEFT_DOWN")
        real.apply(frame, None)
        assert _os_button_down(button.log) == session.button.is_down, (i, button.log)


def test_a_disabled_driver_never_turns_a_pinch_into_a_press():
    """Fail closed: with the real driver disabled every frame is an emergency
    frame; a pinch must post nothing, not UP-then-DOWN."""
    session = Session(profile=PROFILE, button_enabled=True)
    real, button = _output_with_log()
    t, dt = 0.0, 1.0 / 30.0
    for shape in ["open_pinch"] * 6 + ["pinch"] * 6 + ["open_pinch"] * 6:
        t += dt
        frame = session.step([hand(shape)], t, dt, 0, cursor_position=POS, output_disabled=True)
        real.apply(frame, None)
        assert frame.button_event == "NONE"
    assert "DOWN" not in button.log
    assert not session.button.is_down


def test_the_drag_status_does_not_pass_to_a_hand_taking_over():
    """A genuine ownership switch releases the button; the hand taking over
    starts its own click-vs-drag bookkeeping instead of inheriting a drag."""
    session = Session(profile=PROFILE, button_enabled=True)
    t, dt = 0.0, 1.0 / 30.0
    both = lambda a, b: [hand(a, -0.2, "LEFT"), hand(b, 0.15, "RIGHT")]  # noqa: E731
    # RIGHT (preferred) in control and dragging-by-time; LEFT pinching too.
    for a, b in [("open_pinch", "open_pinch")] * 8 + [("pinch", "pinch")] * 30:
        t += dt
        f = session.step(both(a, b), t, dt, 0, cursor_position=POS)
    assert f.cursor.control_hand == "RIGHT" and f.index_dragging
    frames = []
    for _ in range(10):  # RIGHT gone: bridged for 0.15 s, then LEFT takes over
        t += dt
        frames.append(session.step([hand("pinch", -0.2, "LEFT")], t, dt, 0, cursor_position=POS))
    switch = next(i for i, f in enumerate(frames) if f.emergency)
    assert frames[switch].emergency == "ownership switch"
    assert not session.button.is_down
    # LEFT's pinch is its own, not the inherited drag: click-grade until it
    # has itself been held for PINCH_INDEX_CLICK_MAX_HOLD_SECONDS.
    assert not any(f.index_dragging for f in frames[switch:switch + 5])
