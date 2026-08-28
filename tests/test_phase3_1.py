"""Phase 3.1 - Relative trackpad cursor tests."""

import math
import pytest

from holocontrol.cursor.anchor import (
    index_mcp_anchor,
    index_mcp_hybrid_anchor,
    palm_center,
    get_anchor,
)
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.motion import MotionShaper
from holocontrol.cursor.types import VirtualScreenPoint, NormalizedPoint
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from holocontrol.vision.landmarks import Hand, Point3D
from tests.hand_factory import make_points

DT = 1.0 / 30.0


def make_reading(pose: Pose, action: Action = Action.NONE) -> GestureReading:
    return GestureReading(gesture=Gesture(pose.value), raw_gesture=Gesture(pose.value), pose=pose, action=action)


def shift_points(points, dx=0.0, dy=0.0):
    return tuple(Point3D(p.x + dx, p.y + dy, p.z) for p in points)


def make_shifted_hand(dx=0.0, dy=0.0, handedness="RIGHT"):
    return Hand(shift_points(make_points(), dx, dy), handedness, 0.95)


# ------------------------------------------------------------------ #
# RELATIVE basic
# ------------------------------------------------------------------ #

def test_relative_zero_movement_zero_cursor_delta():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    h = make_shifted_hand()
    ctrl.update([h], {}, DT)  # baseline
    snap = ctrl.update([h], {}, DT)  # same position
    assert snap.hand_dx == pytest.approx(0.0, abs=1e-9)
    assert snap.hand_dy == pytest.approx(0.0, abs=1e-9)
    assert snap.cursor_dx == pytest.approx(0.0, abs=1e-9)
    assert snap.delta == pytest.approx(0.0, abs=1e-9)


def test_relative_positive_x_delta_moves_cursor_positive():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    snap = ctrl.update([make_shifted_hand(dx=0.02)], {}, DT)
    assert snap.hand_dx > 0
    assert snap.cursor_dx > 0
    assert snap.position.x > 0.5


def test_relative_negative_delta_moves_cursor_negative():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand(dx=0.05)], {}, DT)
    snap = ctrl.update([make_shifted_hand(dx=0.03)], {}, DT)  # dx -0.02
    assert snap.hand_dx < 0
    assert snap.cursor_dx < 0


def test_relative_accumulated_movement():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    for i in range(1, 6):
        snap = ctrl.update([make_shifted_hand(dx=0.02 * i)], {}, DT)
    assert snap.position.x > 0.5
    # accumulated: should be > single step
    assert snap.position.x > 0.51


def test_relative_boundary_clamp():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    # large flicks to push to edge
    for i in range(30):
        snap = ctrl.update([make_shifted_hand(dx=0.1 + i * 0.05)], {}, DT)
    assert 0.0 <= snap.position.x <= 1.0
    assert 0.0 <= snap.position.y <= 1.0
    # Should be clamped near 1.0 after many large moves
    assert snap.position.x == pytest.approx(1.0, abs=0.05) or snap.position.x > 0.9


def test_relative_dt_invariance():
    # Same hand speed 1.0 units/s, different FPS: total cursor travel after 1s should be similar.
    def run(dt, steps):
        ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
        speed = 0.8  # units/s
        ctrl.update([make_shifted_hand()], {}, dt)
        for i in range(1, steps + 1):
            x = speed * dt * i
            snap = ctrl.update([make_shifted_hand(dx=x)], {}, dt)
        return snap.position.x

    pos30 = run(1.0 / 30.0, 30)
    pos60 = run(1.0 / 60.0, 60)
    # Should be within 15% (allow filter differences)
    assert pos30 == pytest.approx(pos60, rel=0.15)


def test_relative_subpixel_accumulation():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER", dead_zone=0.0)
    # Use high cutoff so OneEuro is near passthrough for precise subpixel
    # but default filter still accumulates; use tiny steps that would be lost if rounded to int.
    ctrl.update([make_shifted_hand()], {}, DT)
    start_x = ctrl._cursor_pos.x
    for i in range(1, 11):
        snap = ctrl.update([make_shifted_hand(dx=0.001 * i)], {}, DT)
    # 10 steps of 0.001 with gain ~0.6 => ~0.006 total, subpixel preserved
    assert snap.position.x > start_x + 0.002


# ------------------------------------------------------------------ #
# ACCELERATION
# ------------------------------------------------------------------ #

def test_acceleration_slow_low_gain():
    shaper = MotionShaper()
    slow = shaper.relative_gain(0.0)
    assert slow == pytest.approx(shaper.min_gain)


def test_acceleration_medium_larger_gain():
    shaper = MotionShaper()
    slow = shaper.relative_gain(0.1)
    med = shaper.relative_gain(1.0)
    assert med > slow


def test_acceleration_high_max_gain():
    shaper = MotionShaper()
    high = shaper.relative_gain(10.0)
    assert high == pytest.approx(shaper.max_gain)


def test_acceleration_monotonic():
    shaper = MotionShaper()
    speeds = [0.0, 0.2, 0.35, 0.5, 1.0, 2.0, 3.0, 5.0]
    gains = [shaper.relative_gain(s) for s in speeds]
    assert gains == sorted(gains)


def test_acceleration_bounded():
    shaper = MotionShaper()
    for s in [-1, 0, 0.5, 1, 3, 100, float("inf"), float("nan")]:
        g = shaper.relative_gain(s)
        assert shaper.min_gain <= g <= shaper.max_gain
        assert math.isfinite(g)


def test_acceleration_no_discontinuity_at_thresholds():
    shaper = MotionShaper()
    # Check around accel_start and accel_full
    start = shaper._accel_start
    full = shaper._accel_full
    eps = 1e-6
    assert shaper.relative_gain(start - eps) == pytest.approx(shaper.relative_gain(start + eps), abs=0.02)
    assert shaper.relative_gain(full - eps) == pytest.approx(shaper.relative_gain(full + eps), abs=0.02)


def test_acceleration_no_nan_inf():
    shaper = MotionShaper()
    for dx, dy, s in [(0, 0, 0), (0.1, 0.1, float("inf")), (float("nan"), 0, 1), (0.1, 0.1, float("nan"))]:
        g = shaper.relative_gain(s)
        cdx, cdy = shaper.relative_delta(dx, dy, s)
        assert math.isfinite(g)
        assert math.isfinite(cdx) and math.isfinite(cdy)


# ------------------------------------------------------------------ #
# CLUTCH (FIST, debounced)
# ------------------------------------------------------------------ #

def _arm_clutch(ctrl, n=4):
    """Feed n consecutive FIST frames; returns the snapshot after the n-th."""
    snap = None
    for i in range(n):
        snap = ctrl.update(
            [make_shifted_hand(dx=0.01 + 0.02 * i)],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
    return snap


def test_clutch_fist_freezes():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    _arm_clutch(ctrl)
    pos_before = ctrl._cursor_pos
    snap = ctrl.update([make_shifted_hand(dx=0.3)], {"RIGHT": make_reading(Pose.FIST)}, DT)
    assert snap.frozen
    assert snap.movement_state == "FIST_CLUTCH"
    assert snap.position == pos_before


def test_clutch_one_frame_fist_no_freeze():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    snap = ctrl.update([make_shifted_hand(dx=0.02)], {"RIGHT": make_reading(Pose.FIST)}, DT)
    assert not snap.frozen
    assert snap.movement_state != "FIST_CLUTCH"


def test_clutch_moving_hand_during_fist_no_move():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    _arm_clutch(ctrl)
    pos_frozen = ctrl._cursor_pos
    for i in range(5):
        snap = ctrl.update([make_shifted_hand(dx=0.02 + i * 0.03)], {"RIGHT": make_reading(Pose.FIST)}, DT)
        assert snap.frozen
        assert snap.position == pos_frozen


def test_clutch_fist_release_first_frame_no_jump():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    _arm_clutch(ctrl)
    pos_frozen = VirtualScreenPoint(ctrl._cursor_pos.x, ctrl._cursor_pos.y)
    # Release debounce window: non-FIST frames still park until confirmed.
    s_hold = ctrl.update([make_shifted_hand(dx=0.2)], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    assert s_hold.frozen
    assert s_hold.clutch_state == "ACTIVE"
    # Disarming frame: clutch off, baseline established (no jump).
    snap = ctrl.update([make_shifted_hand(dx=0.2)], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    assert not snap.frozen
    assert snap.cursor_dx == pytest.approx(0.0, abs=1e-9)
    assert snap.movement_state == "REBASELINE"
    assert snap.position == pos_frozen


def test_clutch_following_frame_moves_normally():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    _arm_clutch(ctrl)
    ctrl.update([make_shifted_hand(dx=0.2)], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)  # release 1
    ctrl.update([make_shifted_hand(dx=0.2)], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)  # disarm + baseline
    snap = ctrl.update([make_shifted_hand(dx=0.22)], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    assert snap.cursor_dx > 0
    assert snap.position.x > 0.5


# ------------------------------------------------------------------ #
# HAND LOSS
# ------------------------------------------------------------------ #

def test_hand_loss_freezes():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    pos = VirtualScreenPoint(ctrl._cursor_pos.x, ctrl._cursor_pos.y)
    snap = ctrl.update([], {}, DT)
    assert not snap.active
    assert ctrl._cursor_pos == pos


def test_hand_reentry_no_jump():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    ctrl.update([], {}, DT)
    pos = VirtualScreenPoint(ctrl._cursor_pos.x, ctrl._cursor_pos.y)
    snap = ctrl.update([make_shifted_hand(dx=0.2)], {}, DT)
    # First frame after re-entry is baseline
    assert snap.cursor_dx == pytest.approx(0.0, abs=1e-9)
    assert snap.position == pos


def test_hand_reentry_second_frame_resumes():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    ctrl.update([make_shifted_hand()], {}, DT)
    ctrl.update([], {}, DT)
    ctrl.update([make_shifted_hand(dx=0.2)], {}, DT)  # baseline
    snap = ctrl.update([make_shifted_hand(dx=0.22)], {}, DT)
    assert snap.cursor_dx > 0


# ------------------------------------------------------------------ #
# ANCHOR
# ------------------------------------------------------------------ #

def test_anchor_palm_center_known():
    c = palm_center(make_points())
    assert c is not None
    assert c.x == pytest.approx(0.514, abs=1e-9)


def test_anchor_index_mcp():
    c = index_mcp_anchor(make_points())
    assert c is not None
    # index MCP from hand_factory is (0.42, 0.54)
    assert c.x == pytest.approx(0.42, abs=1e-9)
    assert c.y == pytest.approx(0.54, abs=1e-9)


def test_anchor_hybrid_between_index_and_middle():
    c = index_mcp_hybrid_anchor(make_points())
    assert c is not None
    # Should be between index (0.42) and middle (0.48) in x, weighted toward index
    assert 0.42 < c.x < 0.48
    # y between 0.50 and 0.90 weighted
    assert 0.5 < c.y < 0.6


def test_anchor_hybrid_stable_during_pinch():
    base = make_points()
    pinched = list(base)
    # Move index tip substantially (pinch) - hybrid should not change
    pinched[8] = Point3D(pinched[8].x + 0.1, pinched[8].y + 0.1, pinched[8].z)
    pinched[4] = Point3D(pinched[8].x + 0.01, pinched[8].y, pinched[8].z)
    h1 = index_mcp_hybrid_anchor(tuple(base))
    h2 = index_mcp_hybrid_anchor(tuple(pinched))
    assert h1 is not None and h2 is not None
    assert h1.x == pytest.approx(h2.x, abs=1e-9)
    assert h1.y == pytest.approx(h2.y, abs=1e-9)


def test_anchor_selection_config():
    pts = make_points()
    assert get_anchor(pts, "PALM_CENTER") == palm_center(pts)
    assert get_anchor(pts, "INDEX_MCP") == index_mcp_anchor(pts)
    assert get_anchor(pts, "INDEX_MCP_HYBRID") == index_mcp_hybrid_anchor(pts)
    with pytest.raises(ValueError):
        get_anchor(pts, "UNKNOWN_MODE")


def test_controller_anchor_switch():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    assert ctrl.anchor_mode == "PALM_CENTER"
    ctrl.set_anchor_mode("INDEX_MCP")
    assert ctrl.anchor_mode == "INDEX_MCP"
    ctrl.set_anchor_mode("INDEX_MCP_HYBRID")
    assert ctrl.anchor_mode == "INDEX_MCP_HYBRID"


# ------------------------------------------------------------------ #
# COMFORT ZONE
# ------------------------------------------------------------------ #

def test_comfort_zone_warning_inside_false():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    # Hand at center is inside comfort zone
    snap = ctrl.update([make_shifted_hand()], {}, DT)
    # Need second frame to get comfort_warning (first is baseline)
    snap = ctrl.update([make_shifted_hand(dx=0.01)], {}, DT)
    assert not snap.comfort_warning


def test_comfort_zone_warning_outside_true():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    # Move hand far outside comfort zone (0.2-0.8 / 0.15-0.85)
    # Anchor at 0.514+dx ; to exceed x_max 0.8 need dx>0.286
    ctrl.update([make_shifted_hand()], {}, DT)
    snap = ctrl.update([make_shifted_hand(dx=0.4)], {}, DT)
    assert snap.comfort_warning


def test_comfort_zone_does_not_clamp_relative_cursor():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    # Walk the hand outside the comfort zone in sub-outlier steps.
    ctrl.update([make_shifted_hand()], {}, DT)
    for dx in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        snap1 = ctrl.update([make_shifted_hand(dx=dx)], {}, DT)
    # Palm center at 0.514 + 0.30 = 0.814 > 0.8 -> comfort warning.
    assert snap1.comfort_warning
    # Warning is active but the cursor still moves on the next delta.
    snap2 = ctrl.update([make_shifted_hand(dx=0.32)], {}, DT)
    assert snap2.comfort_warning
    assert snap2.cursor_dx != 0
    assert snap2.position is not None


# ------------------------------------------------------------------ #
# PINCH interaction
# ------------------------------------------------------------------ #

def test_virtual_drag_still_works_relative():
    from holocontrol.cursor.types import VirtualDragDemo, VirtualScreenPoint
    # Direct drag demo test (independent of tracking mode)
    demo = VirtualDragDemo()
    demo.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_START)
    assert demo.target.grabbed
    demo.update(VirtualScreenPoint(0.6, 0.5), Action.PINCH_HOLD)
    assert demo.target.x > 0.42


def test_pinch_start_no_cursor_jump_relative():
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="INDEX_MCP_HYBRID")
    h = make_shifted_hand()
    ctrl.update([h], {"RIGHT": make_reading(Pose.OPEN_PALM, Action.NONE)}, DT)
    # Same hand position but pinch starts (anchor should not jump because hybrid uses MCPs)
    snap = ctrl.update([h], {"RIGHT": make_reading(Pose.OPEN_PALM, Action.PINCH_START)}, DT)
    # Hybrid anchor unchanged by fingertip movement, so hand delta ~0 => no jump
    assert snap.cursor_dx == pytest.approx(0.0, abs=1e-6)


def test_dt_guards_no_nan():
    ctrl = CursorController(tracking_mode="RELATIVE")
    h = make_shifted_hand()
    for dt in [0, 1e-9, 1e-12, 10, 1e3, float("nan"), float("inf")]:
        snap = ctrl.update([h], {}, dt)
        assert math.isfinite(snap.velocity)
        assert math.isfinite(snap.gain)
        assert snap.position is not None
        assert math.isfinite(snap.position.x) and math.isfinite(snap.position.y)