"""A thumb-tip-on-index-tip pinch is never a fist (config.PINCH_TIP_MIN_REACH_3D).

In the owner's first real-mouse session (docs/analysis/REAL_SESSION_2026_10.md)
pinches made with the other fingers curled read as FIST: held pinches were
cut short, became clutches, and new pinches could not arm. The override says
a frame with calibrated tip contact and the index reaching out is a pinch.
It must not, in exchange, stop a real fist from ending a drag or let a fist
click.
"""

from __future__ import annotations

import pytest

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.gestures.state_machine import HandGestureTracker
from holocontrol.gestures.types import CalibrationProfile, Pose
from holocontrol.synthetic import make_hand_3d

PROFILE = CalibrationProfile(
    contact_enter_2d=0.2974, contact_exit_2d=0.3699, local_gap_enter=1.0,
    min_pose_score=0.771, pose_min_margin=0.15,
)
DT = 1.0 / 30.0
POS = (500.0, 500.0)


@pytest.fixture
def curled_fingers_read_as_fist(monkeypatch):
    """The classifier reads FIST (smoothed and unsmoothed), as it did for the
    owner's curled-finger pinch; the landmarks are a real tip-to-tip pinch."""
    monkeypatch.setattr(HandGestureTracker, "_classify_pose_from_smoothed", lambda self, f: Pose.FIST)
    monkeypatch.setattr(HandGestureTracker, "_classify_pose_instant", lambda self, s: Pose.FIST)


def run(session: Session, shape: str, n: int, t: float, **kw) -> tuple[list, float]:
    frames = []
    for _ in range(n):
        t += DT
        frames.append(session.step([make_hand_3d(shape, **kw)], t, DT, 0, cursor_position=POS))
    return frames, t


def test_the_pinch_geometry_is_a_tip_pinch_and_the_fist_is_not():
    pinch, fist = make_hand_3d("pinch"), make_hand_3d("fist")
    tracker = HandGestureTracker(PROFILE)
    for _ in range(5):
        r_pinch = tracker.update(pinch)
    assert r_pinch.tip_pinch and r_pinch.index_reach_3d > config.PINCH_TIP_MIN_REACH_3D
    tracker = HandGestureTracker(PROFILE)
    for _ in range(5):
        r_fist = tracker.update(fist)
    assert not r_fist.tip_pinch and r_fist.fist_now


def test_a_curled_finger_pinch_still_clicks(curled_fingers_read_as_fist):
    session = Session(profile=PROFILE, button_enabled=True)
    _, t = run(session, "open_pinch", 8, 0.0)
    frames, t = run(session, "pinch", 4, t)
    assert "LEFT_DOWN" in [f.button_event for f in frames]
    assert all(not f.fist_now for f in frames)


def test_a_held_curled_finger_pinch_is_neither_released_nor_clutched(curled_fingers_read_as_fist):
    session = Session(profile=PROFILE, button_enabled=True)
    _, t = run(session, "open_pinch", 8, 0.0)
    frames, t = run(session, "pinch", 90, t)  # 3 s held, read as FIST throughout
    events = [f.button_event for f in frames]
    assert events.count("LEFT_DOWN") == 1
    assert "LEFT_UP" not in events
    # (The patched classifier also reads the open hand before it as FIST, so
    # only the frames from the mouseDown on are about the held pinch.)
    held = frames[events.index("LEFT_DOWN"):]
    assert all(f.interaction == "PRESSED" for f in held)
    assert all(f.cursor.clutch_state != "ACTIVE" for f in held)
    assert session.button.is_down


def test_a_fist_below_the_reach_line_still_cannot_arm_a_pinch():
    """The synthetic fist passes the 2D contact test (thumb over the index)
    but its reach (0.457) is under the line, so FIST still blocks arming."""
    session = Session(profile=PROFILE, button_enabled=True)
    _, t = run(session, "open_pinch", 8, 0.0)
    frames, t = run(session, "fist", 30, t)
    assert all(f.button_event == "NONE" for f in frames)
    assert frames[-1].interaction == "CLUTCH"


@pytest.mark.parametrize("pitch", [-40, -20, 0, 20, 40, 60])
@pytest.mark.parametrize("yaw", [-40, -20, 0, 20, 40])
def test_a_fist_during_a_drag_always_ends_it(pitch, yaw):
    """The owner's requirement, from 30 viewing angles: a fist during a drag
    produces exactly one mouseUp, and no fist frame counts as a tip pinch."""
    session = Session(profile=PROFILE, button_enabled=True)
    _, t = run(session, "open_pinch", 8, 0.0, pitch=pitch, yaw=yaw)
    _, t = run(session, "pinch", 12, t, pitch=pitch, yaw=yaw)
    assert session.button.is_down
    frames, t = run(session, "fist", 15, t, pitch=pitch, yaw=yaw)
    assert [f.button_event for f in frames].count("LEFT_UP") == 1
    assert not session.button.is_down
    assert not any(
        f.readings["RIGHT"].tip_pinch for f in frames if f.readings["RIGHT"].fist_now
    )
