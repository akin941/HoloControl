"""A pinch is the mouse button (docs/analysis/INTERACTION_MODEL.md).

pinch DOWN -> mouseDown, pinch RELEASE -> mouseUp, so a click, a drag and a
double-click are nothing but the OS's own reading of those two edges. The
owner's first report was that two quick physical pinches never became two
click cycles, so Finder could not open a folder. Replaying the owner's real
landmarks through the old detector showed why: it needed 3 + 3 contact frames
before mouseDown and 2 + 3 open frames before mouseUp, so any pinch shorter
than 200 ms (at 30 fps) produced no click at all and a short opening merged
two pinches into one.

These drive the real Session with kinematic 3D hands and explicit clocks, and
assert on button events -- what would reach macOS -- and, last, on what the
Quartz backend actually posts.
"""

from __future__ import annotations

import random
import types

import pytest

from holocontrol import config
from holocontrol.app.metrics import SessionMetrics
from holocontrol.app.session import Session
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.synthetic import make_hand_3d
from holocontrol.vision.landmarks import Hand, Point3D

# The owner's calibrated profile (pinch_profile_v3.json).
PROFILE = CalibrationProfile(
    contact_enter_2d=0.2974, contact_exit_2d=0.3699, local_gap_enter=1.0,
    min_pose_score=0.771, pose_min_margin=0.15,
)
POS = (500.0, 500.0)
OPEN = make_hand_3d("open_pinch")
PINCH = make_hand_3d("pinch")


def shifted(hand: Hand, dx: float) -> Hand:
    return Hand(tuple(Point3D(p.x + dx, p.y, p.z) for p in hand.points), hand.handedness,
                hand.score, hand.world_landmarks)


class Clock:
    """Steps a button-enabled Session on an explicit, optionally jittered clock."""

    def __init__(self, fps: float = 30.0, jitter: float = 0.0, seed: int = 0) -> None:
        self.session = Session(profile=PROFILE, button_enabled=True)
        self.metrics = SessionMetrics()
        self.dt = 1.0 / fps
        self.jitter = jitter
        self.rng = random.Random(seed)
        self.t = 0.0
        self.frames: list = []

    def step(self, hand: Hand | None):
        dt = self.dt * (1.0 + self.rng.uniform(-self.jitter, self.jitter))
        self.t += dt
        frame = self.session.step([hand] if hand is not None else [], self.t, dt,
                                  len(self.frames), cursor_position=POS)
        self.metrics.observe(frame)
        self.frames.append(frame)
        return frame

    def run(self, hand: Hand | None, n: int) -> list:
        return [self.step(hand) for _ in range(n)]

    def events(self) -> list[tuple[str, int]]:
        return [(f.button_event, f.click_state) for f in self.frames if f.button_event != "NONE"]


def settle(clock: Clock) -> None:
    clock.run(OPEN, 10)


# --------------------------------------------------------------------- #
# One pinch = one DOWN, one UP, promptly
# --------------------------------------------------------------------- #


def test_a_pinch_is_one_down_on_its_second_contact_frame():
    c = Clock()
    settle(c)
    frames = c.run(PINCH, 6)
    downs = [i for i, f in enumerate(frames) if f.button_event == "LEFT_DOWN"]
    assert downs == [1]  # was frame 5 (3 + 3 contact frames)


def test_a_release_is_one_up_on_its_second_open_frame():
    c = Clock()
    settle(c)
    c.run(PINCH, 4)
    frames = c.run(OPEN, 8)
    ups = [i for i, f in enumerate(frames) if f.button_event == "LEFT_UP"]
    assert ups == [1]  # was frame 4 (2 + 3 open frames)
    assert c.events() == [("LEFT_DOWN", 1), ("LEFT_UP", 1)]


def test_a_single_contact_frame_never_clicks():
    c = Clock()
    settle(c)
    for _ in range(5):
        c.run(PINCH, 1)
        c.run(OPEN, 3)
    assert c.events() == []


def test_a_stray_contact_frame_cannot_be_completed_by_a_later_one():
    """From the owner's real session: a hand opening out of a fist read one
    contact frame, the ratio then hovered between ENTER and EXIT, and 230 ms
    later one more contact frame completed a "pinch". Onset needs two
    CONSECUTIVE contact frames."""
    c = Clock()
    settle(c)
    hover = make_hand_3d("open_pinch")
    # Thumb tip moved 35% of the way to the index tip: contact_2d 0.334, in
    # the band between ENTER (0.2974) and EXIT (0.3699) -- not a contact
    # frame, but not open either, so a non-strict CLOSING would linger.
    tip = hover.points[4]
    idx = hover.points[8]
    pts = list(hover.points)
    pts[4] = Point3D(tip.x + (idx.x - tip.x) * 0.35, tip.y + (idx.y - tip.y) * 0.35, tip.z)
    hover = Hand(tuple(pts), hover.handedness, hover.score, hover.world_landmarks)
    c.run(PINCH, 1)
    c.run(hover, 6)
    c.run(PINCH, 1)
    c.run(hover, 6)
    assert c.events() == []


def test_a_fist_frame_during_closing_cancels_the_pinch():
    c = Clock()
    settle(c)
    c.run(PINCH, 1)
    c.run(make_hand_3d("fist"), 1)
    c.run(PINCH, 1)
    c.run(OPEN, 4)
    assert c.events() == []


# --------------------------------------------------------------------- #
# Two fast pinches = DOWN UP DOWN UP, the second promoted to clickState 2
# --------------------------------------------------------------------- #

DOUBLE = [("LEFT_DOWN", 1), ("LEFT_UP", 1), ("LEFT_DOWN", 2), ("LEFT_UP", 2)]


def double_pinch(c: Clock, contact_frames: int, gap_frames: int) -> None:
    settle(c)
    c.run(PINCH, contact_frames)
    c.run(OPEN, gap_frames)
    c.run(PINCH, contact_frames)
    c.run(OPEN, 10)


@pytest.mark.parametrize("contact_ms,gap_ms", [(67, 67), (67, 100), (100, 67), (133, 133), (200, 200)])
def test_fast_double_pinch_at_30_fps_is_two_click_cycles(contact_ms, gap_ms):
    c = Clock(fps=30.0)
    double_pinch(c, round(contact_ms / 1000 * 30), round(gap_ms / 1000 * 30))
    assert c.events() == DOUBLE


def test_the_second_pinch_is_not_swallowed_by_the_first_release():
    """Two open frames between the pinches: the old release needed five, so
    the re-closing fingers cancelled it and two pinches became one long press."""
    c = Clock()
    double_pinch(c, 3, 2)
    assert [e for e, _ in c.events()] == ["LEFT_DOWN", "LEFT_UP", "LEFT_DOWN", "LEFT_UP"]


@pytest.mark.parametrize("fps,contact_ms,gap_ms", [(15.0, 133, 133), (60.0, 100, 100), (30.0, 100, 100)])
def test_frame_rate_does_not_change_the_event_sequence(fps, contact_ms, gap_ms):
    c = Clock(fps=fps)
    double_pinch(c, round(contact_ms / 1000 * fps), round(gap_ms / 1000 * fps))
    assert c.events() == DOUBLE


@pytest.mark.parametrize("seed", range(5))
def test_jittered_frame_times_do_not_change_the_event_sequence(seed):
    c = Clock(fps=30.0, jitter=0.5, seed=seed)
    double_pinch(c, 3, 3)
    assert c.events() == DOUBLE


def test_double_click_timing_is_measured():
    c = Clock()
    double_pinch(c, 3, 3)
    m = c.metrics
    assert m.press_confirm_ms == pytest.approx([1000 / 30] * 2, abs=1.0)
    assert m.release_confirm_ms == pytest.approx([1000 / 30] * 2, abs=1.0)
    # UP on the 2nd of 3 open frames, DOWN on the 2nd of the next contact
    # frames: 3 frame intervals from UP to the next DOWN.
    assert m.pinch_cycle_ms == pytest.approx([3 * 1000 / 30], abs=1.0)
    assert m.double_clicks == 1


# --------------------------------------------------------------------- #
# Drag keeps its drag-grade release
# --------------------------------------------------------------------- #


def start_drag(c: Clock) -> None:
    settle(c)
    c.run(PINCH, 6)  # past the 150 ms pinch lock
    for i in range(1, 13):
        c.step(shifted(PINCH, 0.004 * i))
    assert c.frames[-1].index_dragging, c.frames[-1].pinch_travel_points
    assert c.session.button.is_down


def test_pinch_and_move_is_a_drag():
    c = Clock()
    start_drag(c)
    c.run(shifted(OPEN, 0.048), 8)
    assert [e for e, _ in c.events()] == ["LEFT_DOWN", "LEFT_UP"]
    assert c.metrics.drags == 0  # POS is fixed here, so no real-point travel


def test_a_two_frame_glitch_mid_drag_does_not_drop_it():
    c = Clock()
    start_drag(c)
    c.run(shifted(OPEN, 0.048), 2)
    c.run(shifted(PINCH, 0.048), 4)
    assert c.session.button.is_down
    assert [e for e, _ in c.events()] == ["LEFT_DOWN"]


def test_a_label_flip_mid_drag_keeps_the_drag_grade_release():
    """MediaPipe relabels the same hand LEFT for a moment; the gesture engine
    carries the held pinch over, and the drag status must come with it --
    otherwise the release falls back to the fast click count exactly while
    tracking is at its noisiest."""
    c = Clock()
    start_drag(c)

    def as_left(h: Hand) -> Hand:
        return Hand(h.points, "LEFT", h.score, h.world_landmarks)

    c.run(as_left(shifted(PINCH, 0.048)), 3)
    assert c.frames[-1].index_dragging
    c.run(as_left(shifted(OPEN, 0.048)), 2)
    c.run(as_left(shifted(PINCH, 0.048)), 4)
    assert c.session.button.is_down
    assert [e for e, _ in c.events()] == ["LEFT_DOWN"]


def test_a_drag_releases_after_the_unchanged_drag_confirmation():
    c = Clock()
    start_drag(c)
    frames = c.run(shifted(OPEN, 0.048), 8)
    ups = [i for i, f in enumerate(frames) if f.button_event == "LEFT_UP"]
    drag_frames = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES + config.PINCH_ACTION_CONFIRM_FRAMES
    assert ups == [drag_frames - 1]


def test_a_short_still_press_releases_fast():
    c = Clock()
    settle(c)
    c.run(PINCH, 8)  # 267 ms: the longest contact the cadence grid measured
    assert not c.frames[-1].index_dragging
    frames = c.run(OPEN, 4)
    assert [i for i, f in enumerate(frames) if f.button_event == "LEFT_UP"] == [1]


def test_a_long_still_press_keeps_the_drag_grade_release():
    """Press-and-hold without moving (and the first moments of a slow drag,
    while the pinch lock still freezes the cursor) is protected like a drag
    once it outlasts a click (config.PINCH_INDEX_CLICK_MAX_HOLD_SECONDS)."""
    c = Clock()
    settle(c)
    c.run(PINCH, 30)  # 1 s, still
    assert c.frames[-1].index_dragging
    c.run(OPEN, 2)
    c.run(PINCH, 4)
    assert c.session.button.is_down
    frames = c.run(OPEN, 8)
    drag_frames = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES + config.PINCH_ACTION_CONFIRM_FRAMES
    assert [i for i, f in enumerate(frames) if f.button_event == "LEFT_UP"] == [drag_frames - 1]


def test_a_fist_during_a_drag_releases_before_the_clutch_engages():
    c = Clock()
    start_drag(c)
    frames = c.run(shifted(make_hand_3d("fist"), 0.048), 15)
    up = next(i for i, f in enumerate(frames) if f.button_event == "LEFT_UP")
    clutch = next(i for i, f in enumerate(frames) if f.interaction == "CLUTCH")
    assert clutch >= up
    # The cursor layer itself must not have clutched while the button was
    # still down (RELEASING counts as pinching until the mouseUp).
    assert all(
        f.cursor.clutch_state != "ACTIVE" for f in frames if f.button_state == "DOWN"
    ), [(f.button_state, f.cursor.clutch_state) for f in frames]


def test_an_index_that_yielded_to_a_closer_middle_contact_starts_afresh():
    """Thumb on the middle tip, index tip also passing its contact test: the
    index waits. If the middle reading falters for one frame the index must
    not START on that frame -- it needs two fresh consecutive frames."""
    from holocontrol.gestures.state_machine import _PinchStateMachine
    from holocontrol.gestures.types import Pose

    sm = _PinchStateMachine(PROFILE, arm_frames=1, confirm_frames=1, strict_onset=True)
    sm.update(0.6, 0.0, Pose.UNKNOWN, 2.0)  # far -> FAR_ARMED
    sm.update(0.6, 0.0, Pose.UNKNOWN, 2.0)
    assert sm.update(0.1, 0.0, Pose.UNKNOWN, 0.5) is not None  # CLOSING
    assert sm.state == "CLOSING"
    sm.update(0.1, 0.0, Pose.UNKNOWN, 0.5, yield_start=True)
    assert sm.state == "FAR_ARMED"
    from holocontrol.gestures.types import Action

    assert sm.update(0.1, 0.0, Pose.UNKNOWN, 0.5) is Action.NONE  # re-arms only
    assert sm.update(0.1, 0.0, Pose.UNKNOWN, 0.5) is Action.PINCH_START


# --------------------------------------------------------------------- #
# What macOS receives
# --------------------------------------------------------------------- #


def _fake_quartz(posted: list):
    q = types.SimpleNamespace()
    q.kCGEventSourceStateHIDSystemState = 1
    q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp = "DOWN", "UP"
    q.kCGMouseButtonLeft = 0
    q.kCGMouseEventClickState = "clickState"
    q.kCGHIDEventTap = "hid"
    q.CGEventSourceCreate = lambda state: "src"
    q.CGEventCreate = lambda _none: "now"
    q.CGEventGetLocation = lambda _e: types.SimpleNamespace(x=10.0, y=20.0)
    q.CGPointMake = lambda x, y: (x, y)
    q.CGEventCreateMouseEvent = lambda src, kind, point, button: {"kind": kind}
    q.CGEventSetIntegerValueField = lambda event, field, value: event.__setitem__(field, value)
    q.CGEventPost = lambda tap, event: posted.append((event["kind"], event.get("clickState")))
    return q


def test_macos_receives_two_click_cycles_with_click_state_2_on_the_second(monkeypatch):
    """The metadata macOS needs for a real double-click: synthetic events
    carry whatever kCGMouseEventClickState they are given, so the second
    DOWN and its UP must both say 2 (verified here against the backend code
    path; that Finder honours it is the real-camera check)."""
    from holocontrol.app.outputs import RealOutput
    from holocontrol.platform import macos_cursor

    posted: list = []
    monkeypatch.setattr(macos_cursor, "is_macos", lambda: True)
    monkeypatch.setattr(macos_cursor, "_quartz", lambda: _fake_quartz(posted))
    real = RealOutput(enabled=True, dry_run=False, button_enabled=True)
    real.install(real_cursor=None, real_button=macos_cursor.MacOSLeftButtonOutput(), drag_gate=None)

    c = Clock()
    double_pinch(c, 3, 3)
    for frame in c.frames:
        real.apply(frame, real_frame=None)
    assert posted == [("DOWN", 1), ("UP", 1), ("DOWN", 2), ("UP", 2)]


# --------------------------------------------------------------------- #
# Press lock (config.CURSOR_PRESS_LOCK_SLOP; off by default)
# --------------------------------------------------------------------- #


def test_press_lock_is_off_by_default():
    assert config.CURSOR_PRESS_LOCK_SLOP == 0.0


def test_press_lock_keeps_a_jittery_press_still(monkeypatch):
    monkeypatch.setattr(config, "CURSOR_PRESS_LOCK_SLOP", 0.3)
    c = Clock()
    settle(c)
    c.run(PINCH, 6)
    start = c.frames[-1].cursor.position
    for i in range(30):  # +/- 0.004 image widths: well under 0.3 hand scales
        c.step(shifted(PINCH, 0.004 if i % 2 else -0.004))
    assert all(f.cursor.position == start for f in c.frames[-30:])
    assert not c.frames[-1].index_dragging or c.frames[-1].pinch_travel_points == 0.0


def test_press_lock_lifts_on_a_deliberate_move_without_a_jump(monkeypatch):
    monkeypatch.setattr(config, "CURSOR_PRESS_LOCK_SLOP", 0.3)
    c = Clock()
    settle(c)
    c.run(PINCH, 6)
    start = c.frames[-1].cursor.position
    for i in range(1, 40):
        c.step(shifted(PINCH, 0.004 * i))
    moved = [f for f in c.frames[-39:] if f.cursor.position != start]
    assert moved, "a deliberate move must eventually drag"
    first = moved[0].cursor.position
    # No jump: the first moving frame is a small step, not the locked distance.
    assert abs(first.x - start.x) * config.CURSOR_REAL_POINTS_PER_UNIT < 15.0


def test_press_lock_does_not_restart_on_a_noisy_release_frame(monkeypatch):
    """Once a drag has unlocked, a frame that flickers into RELEASING and
    back to HOLD must not start a fresh lock mid-drag."""
    monkeypatch.setattr(config, "CURSOR_PRESS_LOCK_SLOP", 0.3)
    c = Clock()
    settle(c)
    c.run(PINCH, 6)
    for i in range(1, 40):
        c.step(shifted(PINCH, 0.004 * i))
    c.step(shifted(OPEN, 0.16))  # one noisy open frame: RELEASING
    for i in range(1, 6):
        c.step(shifted(PINCH, 0.16 + 0.004 * i))
    tail = c.frames[-4:]
    assert all(f.cursor.movement_state == "MOVING" for f in tail[1:]), [
        f.cursor.movement_state for f in tail
    ]
