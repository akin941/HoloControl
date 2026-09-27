"""FIST is only a clutch (docs/analysis/INTERACTION_MODEL.md).

A visible non-fist hand moves the cursor. A fist freezes it -- whether held
for 0.2 s or for 10 s it means nothing else -- while the hand moves freely;
opening it takes the current hand position as the new anchor, so the first
open frame produces no delta and the cursor continues from where it stopped.
The physical-mouse equivalent: lift the mouse, put it down elsewhere, go on.

The clutch must stop the cursor as soon as the hand is seen closed, even
while the hand is moving, without making fist-like poses clutch any more
easily than before. Hands are kinematic (synthetic.make_posed_hand), driven
through the real Session on explicit clocks.
"""

from __future__ import annotations

import importlib
import inspect
import random

import pytest

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.synthetic import FLEX_CURLED, FLEX_STRAIGHT, make_posed_hand
from holocontrol.vision.landmarks import Hand, Point3D

FINGERS = ("index", "middle", "ring", "pinky")


def posed(closed: float, x: float = 0.0) -> Hand:
    """A hand from open (0.0) to a tight fist (1.0), shifted by x."""
    flex = {
        name: tuple(a + (b - a) * closed for a, b in zip(FLEX_STRAIGHT, FLEX_CURLED, strict=True))
        for name in FINGERS
    }
    hand = make_posed_hand(flex)
    return Hand(tuple(Point3D(p.x + x, p.y, p.z) for p in hand.points), hand.handedness,
                hand.score, hand.world_landmarks)


class Drive:
    def __init__(self, fps: float = 30.0) -> None:
        # Unmirrored, so the cursor moves the same way as the hand in x.
        self.session = Session(button_enabled=True, mirror=False)
        self.dt = 1.0 / fps
        self.t = 0.0
        self.frames: list = []

    def step(self, hand: Hand | None):
        self.t += self.dt
        f = self.session.step([hand] if hand is not None else [], self.t, self.dt,
                              len(self.frames), cursor_position=(500.0, 500.0))
        self.frames.append(f)
        return f


def pos(frame) -> tuple[float, float]:
    p = frame.cursor.position
    return (p.x, p.y)


def moving(d: Drive, closed: float, x0: float, speed: float, n: int) -> float:
    """n frames of a hand at `closed`, moving `speed` image widths / s."""
    x = x0
    for _ in range(n):
        x += speed * d.dt
        d.step(posed(closed, x))
    return x


# --------------------------------------------------------------------- #
# Moving and freezing
# --------------------------------------------------------------------- #


def test_a_visible_open_hand_moves_the_cursor():
    d = Drive()
    moving(d, 0.0, 0.0, 0.3, 30)
    assert d.frames[-1].interaction == "TRACKING"
    assert pos(d.frames[-1])[0] > pos(d.frames[5])[0]


def test_a_fist_freezes_the_cursor():
    d = Drive()
    x = moving(d, 0.0, 0.0, 0.3, 20)
    x = moving(d, 1.0, x, 0.3, 20)
    assert d.frames[-1].interaction == "CLUTCH"
    assert d.frames[-1].cursor.frozen


@pytest.mark.parametrize("fps", [30.0, 15.0, 60.0])
def test_closing_a_fist_mid_motion_stops_the_cursor_one_frame_after_it_closes(fps):
    """The owner closes the fist while the hand is still moving. The old
    clutch waited for the smoothed pose (3 frames behind) and 4 more frames:
    the cursor kept moving for 6 frames after the hand was closed."""
    d = Drive(fps)
    x = moving(d, 0.0, 0.0, 0.3, int(fps))
    x = moving(d, 0.3, x, 0.3, 1)  # one frame mid-closure, as in the real episodes
    moving(d, 1.0, x, 0.3, int(fps))
    # "Seen closed": the first frame the unsmoothed classifier reads FIST.
    first_closed = next(
        i for i, f in enumerate(d.frames) if f.readings["RIGHT"].pose_instant.value == "FIST"
    )
    clutched = next(i for i, f in enumerate(d.frames) if f.interaction == "CLUTCH")
    assert clutched - first_closed == config.CURSOR_FIST_FAST_CONFIRM_FRAMES - 1
    # Travel after the hand closed: at most the one confirming frame's worth.
    travel = abs(pos(d.frames[clutched])[0] - pos(d.frames[first_closed - 1])[0])
    per_frame = abs(pos(d.frames[first_closed - 1])[0] - pos(d.frames[first_closed - 2])[0])
    assert travel <= 2.5 * per_frame


def test_movement_during_a_held_fist_produces_zero_cursor_delta():
    d = Drive()
    x = moving(d, 0.0, 0.0, 0.3, 20)
    x = moving(d, 1.0, x, 0.3, 5)
    frozen_at = pos(d.frames[-1])
    moving(d, 1.0, x, 0.8, 30)  # sweep the fist 0.8 frame widths
    for f in d.frames[-30:]:
        assert f.interaction == "CLUTCH"
        assert (f.cursor.cursor_dx, f.cursor.cursor_dy) == (0.0, 0.0)
        assert pos(f) == frozen_at


def test_a_fist_held_for_ten_seconds_is_still_only_a_clutch():
    d = Drive()
    x = moving(d, 0.0, 0.0, 0.3, 20)
    x = moving(d, 1.0, x, 0.0, 300)
    held = d.frames[-295:]
    assert all(f.interaction == "CLUTCH" for f in held)
    assert all(f.button_event == "NONE" and f.emergency == "" for f in held)
    # Opening resumes tracking at once -- nothing to re-activate.
    moving(d, 0.0, x, 0.3, 10)
    assert d.frames[-1].interaction == "TRACKING"


def test_there_is_no_activation_state_left_to_disarm():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("holocontrol.control_gate")
    params = inspect.signature(Session).parameters
    assert "gate" not in params and "gate_enabled" not in params
    assert not any(name.startswith("CONTROL_") for name in dir(config))


# --------------------------------------------------------------------- #
# Opening: fresh anchor, no jump, motion continues
# --------------------------------------------------------------------- #


def test_opening_the_fist_takes_a_fresh_anchor_and_never_jumps():
    d = Drive()
    x = moving(d, 0.0, 0.0, 0.3, 20)
    x = moving(d, 1.0, x, 0.0, 5)
    frozen_at = pos(d.frames[-1])
    x = moving(d, 1.0, x, -0.9, 15)  # carry the fist far back
    moving(d, 0.0, x, 0.0, 6)  # open, still
    released = next(i for i, f in enumerate(d.frames) if i > 40 and f.interaction == "TRACKING")
    first = d.frames[released]
    assert first.cursor.movement_state == "REBASELINE"
    assert (first.cursor.cursor_dx, first.cursor.cursor_dy) == (0.0, 0.0)
    for f in d.frames[released:]:
        assert pos(f) == pytest.approx(frozen_at, abs=1e-9)


def test_movement_after_the_fist_continues_from_where_the_cursor_stopped():
    d = Drive()
    x = moving(d, 0.0, 0.0, 0.3, 20)
    x = moving(d, 1.0, x, -0.6, 20)
    frozen_at = pos(d.frames[-1])
    x = moving(d, 0.0, x, 0.0, 4)
    moving(d, 0.0, x, 0.3, 20)
    end = pos(d.frames[-1])
    assert end[0] > frozen_at[0]  # same direction as the hand, from the frozen point


# --------------------------------------------------------------------- #
# The fast path does not make fist-like poses clutch more easily
# --------------------------------------------------------------------- #


def _noisy_frames(flex, sigma: float, seed: int = 3):
    from tests import test_pose_classifier_robustness as robust

    rng = random.Random(seed)
    for pitch, yaw, roll in robust.ORIENTATIONS:
        clean = robust.make_posed_hand(flex, pitch=pitch, yaw=yaw, roll=roll)
        noise = robust._CorrelatedNoise(sigma, 0.7, rng)
        yield [noise.apply(clean) for _ in range(60)]


@pytest.mark.parametrize("sigma", [0.003, 0.004])
def test_the_fast_path_never_fires_on_a_bent_pointing_index(sigma):
    """An index bent 50 degrees over three folded fingers flickers between
    POINT and FIST; the smoothed pose alone already clutched on it now and
    then, and must not do so more often. Its average curl never drops below
    the fist line, so the closing-fist signal can never be true for it."""
    from tests import test_pose_classifier_robustness as robust

    for frames in _noisy_frames(robust.BENT_POINT, sigma):
        d = Drive()
        for hand in frames:
            f = d.step(hand)
            reading = f.readings.get("RIGHT")
            assert reading is None or not reading.fist_closing


@pytest.mark.parametrize("pose_name", ["POINT", "TWO", "OPEN", "RELAXED_OPEN"])
def test_other_non_fist_poses_never_clutch(pose_name):
    from tests import test_pose_classifier_robustness as robust

    for frames in _noisy_frames(getattr(robust, pose_name), 0.004):
        d = Drive()
        for hand in frames:
            d.step(hand)
        assert all(f.interaction != "CLUTCH" for f in d.frames)


def test_a_fist_that_appears_already_closed_takes_the_slow_path():
    """No closing was seen, so nothing justifies the fast path: the smoothed
    pose must confirm it (CURSOR_FIST_CLUTCH_CONFIRM_FRAMES)."""
    d = Drive()
    for _ in range(20):
        f = d.step(posed(1.0))
        assert not f.readings["RIGHT"].fist_closing
    assert d.frames[-1].interaction == "CLUTCH"


def test_the_clutch_waits_for_the_mouse_up_while_a_pinch_is_releasing():
    """A drag's release takes a few RELEASING frames with the button still
    down. A closing fist in those frames must not clutch yet: the cursor
    layer counts RELEASING as pinching, so the clutch comes after the UP."""
    from holocontrol.cursor.controller import CursorController
    from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose

    ctrl = CursorController()
    hand = posed(0.0)

    def reading(pinch_state: str, action: Action, closing: bool) -> dict:
        return {"RIGHT": GestureReading(
            gesture=Gesture.NONE, raw_gesture=Gesture.NONE, pose=Pose.UNKNOWN,
            action=action, pinch_state=pinch_state,
            pose_instant=Pose.FIST if closing else Pose.UNKNOWN, fist_now=closing,
            fist_closing=closing,
        )}

    for _ in range(5):
        ctrl.update([hand], reading("HOLD", Action.PINCH_HOLD, False), 1 / 30)
    for _ in range(4):
        snap = ctrl.update([hand], reading("RELEASING", Action.NONE, True), 1 / 30)
        assert snap.clutch_state != "ACTIVE"
    ctrl.update([hand], reading("FAR_ARMED", Action.PINCH_RELEASE, True), 1 / 30)
    snap = ctrl.update([hand], reading("FAR_ARMED", Action.NONE, True), 1 / 30)
    assert snap.clutch_state == "ACTIVE"
