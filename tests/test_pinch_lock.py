"""Phase 4.2 / T08 — Pinch-onset cursor stabilization."""



from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from holocontrol.vision.landmarks import Hand, Point3D
from tests.hand_factory import make_points

DT = 1.0 / 30.0


def _reading(action: Action, pose: Pose, pinch_state: str) -> GestureReading:
    return GestureReading(
        gesture=Gesture(pose.value),
        raw_gesture=Gesture(pose.value),
        pose=pose,
        action=action,
        pinch_state=pinch_state,
    )


def _hand(dx: float = 0.0) -> Hand:
    return Hand(
        tuple(Point3D(p.x + dx, p.y, p.z) for p in make_points()),
        "RIGHT",
        0.95,
    )


def _new_ctrl(**kw) -> CursorController:
    return CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        dead_zone=0.0,
        min_cutoff=200.0,
        beta=0.0,
        max_raw_jump=100.0,
        outlier_max_jump=100.0,
        outlier_max_speed=100.0,
        **kw,
    )


def test_cursor_does_not_move_while_pinch_is_closing():
    ctrl = _new_ctrl()
    # Baseline frame with a steady hand.
    ctrl.update([_hand()], {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "")}, DT)
    # Now drive a hand that translates while the pinch is CLOSING.
    snap = ctrl.update(
        [_hand(dx=0.1)],
        {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "CLOSING")},
        DT,
    )
    assert snap.movement_state == "PINCH_LOCK"
    assert snap.cursor_dx == 0.0
    assert snap.cursor_dy == 0.0


def test_lock_expires_after_the_window():
    ctrl = _new_ctrl()
    ctrl.update([_hand()], {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "")}, DT)
    # Start the pinch; the next several HOLD frames are locked.
    ctrl.update(
        [_hand(dx=0.01)],
        {"RIGHT": _reading(Action.PINCH_START, Pose.OPEN_PALM, "")},
        DT,
    )
    early = ctrl.update(
        [_hand(dx=0.01)],
        {"RIGHT": _reading(Action.PINCH_HOLD, Pose.OPEN_PALM, "")},
        DT,
    )
    assert early.movement_state == "PINCH_LOCK"
    # After more than 150 ms the lock must be lifted (this is a long hold, not
    # a closing/releasing hand) and a deliberate movement should pass through.
    for _ in range(10):
        snap = ctrl.update(
            [_hand(dx=0.5)],
            {"RIGHT": _reading(Action.PINCH_HOLD, Pose.OPEN_PALM, "")},
            0.05,
        )
        if snap.movement_state == "MOVING":
            break
    assert snap.movement_state == "MOVING"


def test_pinch_hold_does_not_extend_the_lock():
    ctrl = _new_ctrl()
    ctrl.update([_hand()], {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "")}, DT)
    ctrl.update(
        [_hand(dx=0.01)],
        {"RIGHT": _reading(Action.PINCH_START, Pose.OPEN_PALM, "")},
        DT,
    )
    # A short delay, then a 200 ms dt hold.
    snap = ctrl.update(
        [_hand(dx=0.1)],
        {"RIGHT": _reading(Action.PINCH_HOLD, Pose.OPEN_PALM, "")},
        0.2,
    )
    # 0.2 s into the hold (well past the 150 ms window).
    assert snap.movement_state == "MOVING"


def test_no_jump_when_the_lock_lifts():
    ctrl = _new_ctrl()
    ctrl.update([_hand()], {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "")}, DT)
    # Hand travels a long distance while the lock holds the cursor still.
    ctrl.update(
        [_hand(dx=0.5)],
        {"RIGHT": _reading(Action.PINCH_START, Pose.OPEN_PALM, "CLOSING")},
        DT,
    )
    # First unlocked frame: the post-START window must have expired.
    # Use a large dt (0.2 s) so we are well past the 150 ms lock window.
    snap = ctrl.update(
        [_hand(dx=0.5)],
        {"RIGHT": _reading(Action.PINCH_HOLD, Pose.OPEN_PALM, "")},
        0.2,
    )
    assert snap.movement_state == "MOVING"
    # The first unlocked dx must be small -- well under the locked distance.
    assert abs(snap.cursor_dx) < 0.1


def test_lock_disabled_by_config_flag():
    ctrl = _new_ctrl(pinch_lock_enabled=False)
    ctrl.update([_hand()], {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "")}, DT)
    snap = ctrl.update(
        [_hand(dx=0.1)],
        {"RIGHT": _reading(Action.NONE, Pose.OPEN_PALM, "CLOSING")},
        DT,
    )
    assert snap.movement_state != "PINCH_LOCK"
    assert snap.movement_state == "MOVING"
