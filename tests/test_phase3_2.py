"""Phase 3.2 - Cursor robustness (arbitration, debounce, guards, continuity,
motion calibration) + drag fail-safety.

Everything is synthetic: no camera, no OS input.  Verifies the cursor layer's
interpretation of Pose/Action conflicts, the robustness guards, the hand
continuity model, the calibration recommendations, and VirtualDragDemo safety.
"""

import pytest

from holocontrol import config
from holocontrol.cursor import (
    MotionStageCollector,
    VirtualDragDemo,
    calibrate_cursor_motion,
    recommend_accel,
    recommend_dead_zone,
)
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.motion import MotionShaper
from holocontrol.cursor.types import VirtualScreenPoint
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


def rel_ctrl(**kwargs):
    kwargs.setdefault("tracking_mode", "RELATIVE")
    kwargs.setdefault("anchor_mode", "PALM_CENTER")
    return CursorController(**kwargs)


def _baseline(ctrl, n=1):
    for _ in range(n):
        ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)


# ------------------------------------------------------------------ #
# Arbitration: ACTIVE PINCH > FIST CLUTCH > NORMAL
# ------------------------------------------------------------------ #

def test_transient_fist_during_pinch_moves_cursor():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    # Any number of FIST pose frames while PINCH_HOLD drives the cursor.
    for dx in (0.02, 0.04, 0.06):
        snap = ctrl.update(
            [make_shifted_hand(dx=dx)],
            {"RIGHT": make_reading(Pose.FIST, Action.PINCH_HOLD)},
            DT,
        )
        assert not snap.frozen
        assert snap.movement_state == "PINCH_OVERRIDE"
    assert snap.position.x > 0.5


def test_transient_fist_does_not_gain_fist_streak_during_pinch():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    snap = ctrl.update(
        [make_shifted_hand(dx=0.02)],
        {"RIGHT": make_reading(Pose.FIST, Action.PINCH_HOLD)},
        DT,
    )
    assert snap.clutch_state != "ARMING"
    assert snap.clutch_state in ("RELEASED", "DISABLED_PINCH")


def test_pinch_disarms_armed_clutch_immediately():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    # Arm the FIST clutch.
    for _ in range(4):
        snap = ctrl.update(
            [make_shifted_hand()],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
    assert snap.frozen
    # Same frame that is FIST *and* PINCH_START: pinch wins, no freeze.
    snap = ctrl.update(
        [make_shifted_hand(dx=0.02)],
        {"RIGHT": make_reading(Pose.FIST, Action.PINCH_START)},
        DT,
    )
    assert not snap.frozen
    assert not snap.clutch_state.startswith("ARMING")
    assert snap.clutch_state == "DISABLED_PINCH"


def test_pinch_release_frame_does_not_freeze_even_with_clutch_armed():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    for _ in range(4):
        snap = ctrl.update(
            [make_shifted_hand()],
            {"RIGHT": make_reading(Pose.FIST, Action.PINCH_HOLD)},
            DT,
        )
    assert not snap.frozen  # pinch override, never armed
    snap = ctrl.update(
        [make_shifted_hand(dx=0.02)],
        {"RIGHT": make_reading(Pose.OPEN_PALM, Action.PINCH_RELEASE)},
        DT,
    )
    assert not snap.frozen
    assert snap.movement_state in ("MOVING", "STATIC")


# ------------------------------------------------------------------ #
# FIST clutch debounce (arm after N, disarm after M)
# ------------------------------------------------------------------ #

def test_fist_debounce_requires_confirm_frames():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    snap = None
    for i in range(1, 5):  # 3 below confirm, 4th confirms
        snap = ctrl.update(
            [make_shifted_hand()],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
        assert snap.frozen == (i >= 4)
    assert snap.frozen
    assert snap.clutch_state == "ACTIVE"


def test_fist_debounce_single_transient_fingerspan_never_freezes():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    snap = ctrl.update(
        [make_shifted_hand()],
        {"RIGHT": make_reading(Pose.FIST)},
        DT,
    )
    assert not snap.frozen
    # back to open: streak fully cleared
    snap = ctrl.update(
        [make_shifted_hand()],
        {"RIGHT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert not snap.clutch_state.startswith("ARMING")


def test_clutch_release_needs_debounce_frames():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    for _ in range(4):
        ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.FIST)}, DT)
    assert ctrl._clutch_active
    # 1 non-FIST frame: still held (release debounce window).
    s1 = ctrl.update(
        [make_shifted_hand(dx=0.1)],
        {"RIGHT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert s1.frozen
    assert s1.clutch_state == "ACTIVE"
    # 2nd non-FIST frame: disarm, baseline (REBASELINE, no jump).
    s2 = ctrl.update(
        [make_shifted_hand(dx=0.1)],
        {"RIGHT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert not s2.frozen
    assert s2.movement_state == "REBASELINE"
    assert s2.cursor_dx == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ #
# Movement state / suppress reason reporting
# ------------------------------------------------------------------ #

def test_movement_state_reports_clutch():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    for _ in range(4):
        snap = ctrl.update(
            [make_shifted_hand()],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
    assert snap.movement_state == "FIST_CLUTCH"
    assert snap.suppress_reason == "FIST_CLUTCH"


def test_movement_state_reports_moving_and_dead_zone():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    moving = ctrl.update([make_shifted_hand(dx=0.05)], {}, DT)
    assert moving.movement_state == "MOVING"
    assert moving.cursor_dx > 0
    # A dead-zone controller suppresses sub-threshold filtered movement.
    dz_ctrl = CursorController(
        tracking_mode="RELATIVE", anchor_mode="PALM_CENTER", dead_zone=0.02
    )
    _baseline(dz_ctrl)
    still = dz_ctrl.update([make_shifted_hand(dx=0.05)], {}, DT)
    assert still.movement_state == "DEAD_ZONE"
    assert still.cursor_dx == pytest.approx(0.0, abs=1e-9)


def test_movement_state_hand_lost_and_inactive():
    ctrl = rel_ctrl()
    ctrl.update([make_shifted_hand()], {}, DT)
    snap = ctrl.update([], {}, DT)
    assert not snap.active
    assert snap.movement_state == "HAND_LOST"
    assert snap.suppress_reason == "HAND_LOST"


# ------------------------------------------------------------------ #
# Outlier guard
# ------------------------------------------------------------------ #

def test_large_raw_jump_rejected_and_cursor_parked():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    pos = ctrl._cursor_pos
    snap = ctrl.update([make_shifted_hand(dx=0.3)], {}, DT)
    assert snap.outlier_rejected
    assert snap.movement_state == "OUTLIER_REJECTED"
    assert snap.suppress_reason == "RAW_JUMP"
    assert snap.position == pos
    assert snap.outlier_count == 1
    # Small step afterwards resumes normally.
    snap = ctrl.update([make_shifted_hand(dx=0.32)], {}, DT)
    assert not snap.outlier_rejected


def test_normal_fast_move_not_rejected():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    snap = ctrl.update([make_shifted_hand(dx=0.2)], {}, DT)
    assert not snap.outlier_rejected
    assert snap.movement_state == "MOVING"


def test_hand_speed_outlier_rejected():
    ctrl = CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        outlier_max_jump=1.0,
        outlier_max_speed=1.0,
    )
    _baseline(ctrl)
    snap = ctrl.update([make_shifted_hand(dx=0.5)], {}, DT)
    assert snap.outlier_rejected
    assert snap.suppress_reason == "HAND_SPEED"


# ------------------------------------------------------------------ #
# Direction-flip / zigzag guard
# ------------------------------------------------------------------ #

def test_direction_flip_rejected_after_alternations():
    ctrl = CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        min_cutoff=200.0,      # near-1:1 filtered tracking for a crisp signal
        beta=0.0,
        flip_amp_threshold=0.001,
        flip_max_alternations=2,
        outlier_max_jump=1.0,
        outlier_max_speed=100.0,
        dead_zone=0.0,
    )
    _baseline(ctrl)
    # large + then - then + (alternation count 2) -> reject.
    ctrl.update([make_shifted_hand(dx=0.02)], {}, DT)  # + large
    ctrl.update([make_shifted_hand(dx=0.0)], {}, DT)   # - large (alt 1)
    snap = ctrl.update([make_shifted_hand(dx=0.02)], {}, DT)  # + large (alt 2)
    assert snap.outlier_rejected
    assert snap.suppress_reason == "DIRECTION_FLIP"
    assert snap.flip_guard_count == 1


def test_small_precision_reversal_not_flip():
    ctrl = rel_ctrl()
    _baseline(ctrl)
    # tiny reversals below the amplitude threshold pass through.
    snap = ctrl.update([make_shifted_hand(dx=0.008)], {}, DT)  # +
    snap = ctrl.update([make_shifted_hand(dx=0.004)], {}, DT)  # -
    assert not snap.outlier_rejected
    assert snap.suppress_reason != "DIRECTION_FLIP"


# ------------------------------------------------------------------ #
# Acceleration: fast sweep covers more than slow, same displacement
# ------------------------------------------------------------------ #

def test_fast_sweep_covers_more_than_slow_same_displacement():
    def total_motion(sweep_dx_per_frame, frames):
        # Dead zone off, near-1:1 filter: gain curve does the talking and raw
        # speed ~ filtered speed.  The hand is *moving* (cumulative ramp), so
        # each frame's filtered delta stays at ~sweep_dx_per_frame.
        ctrl = CursorController(
            tracking_mode="RELATIVE", anchor_mode="PALM_CENTER",
            dead_zone=0.0, min_cutoff=200.0, beta=0.0,
        )
        _baseline(ctrl)
        x0 = ctrl._cursor_pos.x
        for i in range(1, frames + 1):
            snap = ctrl.update([make_shifted_hand(dx=sweep_dx_per_frame * i)], {}, DT)
        return ctrl._cursor_pos.x - x0, snap.gain

    # Same 0.10 total hand displacement at realistic measured speeds
    # (precision ~0.10 /s, fast ~0.6 /s; cf. PRECISION p90=0.17, FAST
    # p90=0.66 from the real camera). Slow: 0.003333/frame x 30; fast:
    # 0.02/frame x 5 (kept short so the cursor stays off the 1.0 clamp).
    slow_total, slow_gain = total_motion(0.003333, 30)
    fast_total, fast_gain = total_motion(0.02, 5)
    assert slow_gain < fast_gain
    assert 0.0 < slow_total < 0.4
    # The same displacement must clearly travel farther when fast, not by a
    # vanishing epsilon.
    assert fast_total > 3 * slow_total


def test_acceleration_curve_reaches_max_gain_at_full_speed():
    shaper = MotionShaper()
    assert shaper.relative_gain(0.05) <= shaper.relative_gain(0.3)
    assert shaper.relative_gain(3.0) == pytest.approx(shaper.max_gain)
    assert shaper.relative_gain(0.2) < shaper.relative_gain(1.5)


def test_relative_scale_is_independent_flat_sensitivity():
    a = CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        shaper=MotionShaper(relative_scale=1.0),
    )
    b = CursorController(
        tracking_mode="RELATIVE",
        anchor_mode="PALM_CENTER",
        shaper=MotionShaper(relative_scale=2.0),
    )
    _baseline(a)
    _baseline(b)
    sa = a.update([make_shifted_hand(dx=0.02)], {}, DT)
    sb = b.update([make_shifted_hand(dx=0.02)], {}, DT)
    # same gain curve but 2x base scale -> 2x cursor step.
    assert sa.gain == pytest.approx(sb.gain)
    assert sb.cursor_dx == pytest.approx(2.0 * sa.cursor_dx)


def test_motion_shaper_relative_delta_uses_scale():
    shaper = MotionShaper(relative_scale=1.0)
    shaper2 = MotionShaper(relative_scale=2.5)
    d1x, _ = shaper.relative_delta(0.02, 0.0, 0.5)
    d2x, _ = shaper2.relative_delta(0.02, 0.0, 0.5)
    assert d2x == pytest.approx(2.5 * d1x)


# ------------------------------------------------------------------ #
# Control-hand continuity (transient label flips)
# ------------------------------------------------------------------ #

def test_label_flip_continuity_no_rebaseline_no_switch():
    ctrl = rel_ctrl()
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    # Same physical position, but the label flips RIGHT -> LEFT.
    snap = ctrl.update(
        [make_shifted_hand(handedness="LEFT")],
        {"LEFT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert snap.control_hand == "LEFT"
    assert snap.movement_state not in ("HAND_SWITCH", "REBASELINE")
    assert snap.hand_switch_count == 0
    assert snap.last_switch_reason == "LABEL_FLIP_CONTINUITY"
    # And the cursor keeps moving naturally (filters preserved).
    snap = ctrl.update(
        [make_shifted_hand(dx=0.02, handedness="LEFT")],
        {"LEFT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert snap.cursor_dx > 0


def test_ownership_switch_beyond_continuity_rebaselines_and_counts():
    ctrl = rel_ctrl()
    ctrl.update([make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    pos = ctrl._cursor_pos
    # A different hand shows up far away: real ownership change.
    snap = ctrl.update(
        [make_shifted_hand(dx=0.3, handedness="LEFT")],
        {"LEFT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert snap.movement_state == "HAND_SWITCH"
    assert snap.hand_switch_count == 1
    assert snap.last_switch_reason == "OWNERSHIP_SWITCH"
    assert snap.cursor_dx == pytest.approx(0.0, abs=1e-9)
    assert snap.position == pos
    # following frame resumes tracking from the new hand (no jump).
    snap = ctrl.update(
        [make_shifted_hand(dx=0.32, handedness="LEFT")],
        {"LEFT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert snap.movement_state == "MOVING"
    assert snap.cursor_dx >= 0


def test_continuity_does_not_suppress_legit_second_hand():
    ctrl = rel_ctrl()
    ctrl.update([make_shifted_hand(), make_shifted_hand(dx=0.3, handedness="LEFT")],
                {"RIGHT": make_reading(Pose.OPEN_PALM),
                 "LEFT": make_reading(Pose.OPEN_PALM)}, DT)
    # preferred RIGHT disappears; LEFT takes over at dx=0.3 (beyond 0.08).
    snap = ctrl.update(
        [make_shifted_hand(dx=0.3, handedness="LEFT")],
        {"LEFT": make_reading(Pose.OPEN_PALM)},
        DT,
    )
    assert snap.movement_state == "HAND_SWITCH"
    assert snap.last_switch_reason == "OWNERSHIP_SWITCH"


# ------------------------------------------------------------------ #
# Drag regression + fail-safety
# ------------------------------------------------------------------ #

def test_drag_holds_through_label_flip_continuity():
    drag = VirtualDragDemo()
    drag.update(VirtualScreenPoint(0.43, 0.43), Action.PINCH_START)
    assert drag.target.grabbed
    # Cursor moves on with PINCH_HOLD (as the control-hand action would).
    for i in range(3):
        drag.update(VirtualScreenPoint(0.43 + 0.02 * (i + 1), 0.43), Action.PINCH_HOLD)
    assert drag.target.grabbed
    assert drag.target.x > 0.43


def test_drag_force_release_ends_drag_despite_hold():
    drag = VirtualDragDemo()
    drag.update(VirtualScreenPoint(0.43, 0.43), Action.PINCH_START)
    assert drag.target.grabbed
    drag.force_release()
    assert not drag.target.grabbed
    # Even a still-incoming PINCH_HOLD cannot re-grab without a START.
    drag.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_HOLD)
    assert not drag.target.grabbed
    assert drag._grab_offset == (0.0, 0.0)


def test_drag_release_only_by_pinch_release_or_force():
    drag = VirtualDragDemo()
    drag.update(VirtualScreenPoint(0.43, 0.43), Action.PINCH_START)
    drag.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_HOLD)
    assert drag.target.grabbed
    # OPEN_PALM / FIST poses alone must NOT drop the drag.
    drag.update(VirtualScreenPoint(0.5, 0.5), Action.NONE)
    assert drag.target.grabbed
    drag.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_RELEASE)
    assert not drag.target.grabbed


# ------------------------------------------------------------------ #
# Motion calibration (collectors + recommendations)
# ------------------------------------------------------------------ #

def test_stage_collector_discards_warmup_and_validates():
    col = MotionStageCollector("STILL", sample_frames=4, warmup_frames=3)
    for _ in range(3):
        assert not col.observe_frame(True, "ok", 0.0005, 0.0, DT)
    assert col.in_warmup and len(col.displacements) == 0
    assert col.rejected.get("warmup") == 3
    assert col.observe_frame(True, "ok", 0.0005, 0.0, DT)
    assert len(col.displacements) == 1
    assert col.displacements[0] == pytest.approx(0.0005)
    assert col.speeds[0] == pytest.approx(0.0005 / DT)
    assert not col.observe_frame(False, "outlier", 0.9, 0.0, DT)
    assert col.rejected.get("outlier") == 1
    assert not col.is_done


def test_dead_zone_recommendation_from_still_jitter():
    still = [0.0004, 0.0006, 0.0008, 0.0010, 0.0012, 0.0005] * 10
    precision = [0.02 + i * 0.002 for i in range(30)]
    dz, warning = recommend_dead_zone(still, precision)
    assert dz is not None
    assert dz > 0 and dz < 0.01
    assert dz < precision[0]
    assert warning == ""


def test_dead_zone_rejects_overlapping_stages():
    still = [0.02, 0.021, 0.019, 0.022]
    precision = [0.021, 0.022, 0.020, 0.023]
    dz, warning = recommend_dead_zone(still, precision)
    assert dz is None
    assert "overlap" in warning


def test_accel_recommended_from_precision_and_fast_speeds():
    precision_speeds = [0.10, 0.12, 0.15, 0.18, 0.20] * 10
    fast_speeds = [3.5, 4.0, 4.5, 5.0, 6.0] * 10
    _start, _full, valid, reason = recommend_accel(precision_speeds, fast_speeds)
    assert valid
    assert _start is not None and _full is not None
    assert 0 < _start < _full
    assert reason == ""


def test_accel_rejected_when_not_separable():
    precision_speeds = list(range(0, 30))
    fast_speeds = list(range(1, 40))  # heavy overlap
    _start, _full, valid, reason = recommend_accel(precision_speeds, fast_speeds)
    assert not valid
    assert reason != ""


def test_accel_accepts_fast_with_natural_turnaround_low_tail():
    # A real flick distribution: most PRECISION-like speeds, but the FAST
    # stage's direction reversals are NOT what separates the stages -- a
    # genuine fast upper band is.  old criterion (FAST p10 > ACCEL_START)
    # would reject this; the p90-full band + active-fraction method accepts.
    # PRECISION p90 = 0.16/s (measured = 0.1726 -> start ~0.17).
    precision_speeds = [0.10, 0.12, 0.14, 0.16] * 10
    # 60 turnaround/stationary low-speed frames + 100 genuine flick frames
    # reaching up to 1.05/s (< measured FAST max 1.0548).
    fast_speeds = [0.03, 0.03, 0.05] * 20 + [0.3, 0.5, 0.7, 0.9, 1.05] * 20
    _start, _full, valid, reason = recommend_accel(precision_speeds, fast_speeds)
    assert valid, reason
    assert _start == pytest.approx(0.16, abs=1e-4)
    # ACCEL_FULL sits in the measured FAST upper band (~0.66), well clear of start.
    assert _full >= _start * 2.0


def test_accel_rejects_stationary_fast_even_with_few_spikes():
    # A mostly-stationary "FAST" take with a couple of fast spikes must stay
    # invalid (no cherry-picking): active-fraction gate.
    precision_speeds = [0.10, 0.12, 0.14, 0.16] * 10
    fast_speeds = [0.001, 0.002, 0.001] * 200 + [1.0] * 5
    _start, _full, valid, reason = recommend_accel(precision_speeds, fast_speeds)
    assert not valid
    assert "FAST" in reason


def test_calibrate_cursor_motion_assembles_result():
    def fill(stage, displacements, speeds):
        col = MotionStageCollector(stage, sample_frames=120, warmup_frames=0)
        for d, s in zip(displacements, speeds, strict=True):
            dt = d / s if s > 0 and d > 0 else DT
            col.observe_frame(True, "ok", d, 0.0, dt)
        return col

    still = fill("STILL", [0.0005] * 120, [0.015] * 120)
    precision = fill("PRECISION", [0.02] * 120, [0.2] * 120)
    fast = fill("FAST", [0.1] * 120, [4.0] * 120)
    result = calibrate_cursor_motion({"STILL": still, "PRECISION": precision, "FAST": fast})
    assert result.has_data()
    assert result.dead_zone is not None
    assert result.accel_start is not None and result.accel_full is not None
    assert result.accel_valid
    assert result.accel_start < result.accel_full
    assert result.accel_start == pytest.approx(0.2, abs=1e-4)
    assert result.accel_full == pytest.approx(4.0, abs=1e-4)
    assert result.accel_start_source != ""
    assert result.accel_full_source != ""
    assert result.dead_zone_source != ""
    # All FAST samples are at 4.0/s >> ACCEL_START 0.2 -> fully active.
    fast_stats = result.stages["FAST"]
    assert fast_stats.active_fraction == pytest.approx(1.0, abs=1e-9)
    assert fast_stats.active_p50 == pytest.approx(4.0, abs=1e-4)


def test_calibrate_cursor_motion_missing_stage_reports_reason():
    result = calibrate_cursor_motion({})
    assert not result.has_data()
    assert result.reason != ""


# ------------------------------------------------------------------ #
# Dead zone vs measured real-camera jitter/precision (Phase 3.2.1)
# Derived: DEAD ZONE = STILL p98 (0.00030) x 1.25 = 0.000375.
# ------------------------------------------------------------------ #

def _dz_sustained(ctrl, step, frames):
    # A *moving* hand: cumulative offset grows every frame (ramp, like a
    # genuine sustained move), so the One Euro filtered per-frame deltas
    # converge to `step` instead of decaying to zero.
    _baseline(ctrl)
    x0 = ctrl._cursor_pos.x
    last = None
    moving_frames = 0
    for i in range(1, frames + 1):
        last = ctrl.update([make_shifted_hand(dx=step * i)], {}, DT)
        if ctrl._cursor_pos.x - x0 > 0:
            moving_frames += 1
    return last, (ctrl._cursor_pos.x - x0), moving_frames


def test_still_jitter_p50_is_suppressed():
    # Measured STILL p50 displacement = 0.00007 -> far below the dead zone.
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    snap, dist, moving_frames = _dz_sustained(ctrl, 0.00007, 120)
    assert dist == pytest.approx(0.0, abs=1e-9)
    assert moving_frames == 0
    assert snap.movement_state == "DEAD_ZONE"


def test_jitter_above_still_p50_is_suppressed():
    # Measured STILL p90 displacement = 0.00016 -> still below the dead zone.
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    snap, dist, moving_frames = _dz_sustained(ctrl, 0.00016, 120)
    assert dist == pytest.approx(0.0, abs=1e-9)
    assert moving_frames == 0
    assert snap.movement_state == "DEAD_ZONE"


def test_still_p98_boundary_is_deterministic():
    # Measured STILL p98 = 0.00030 < 0.000375 dead zone: every frame makes the
    # same decision (fully suppressed), no flapping between MOVING/DEAD_ZONE.
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    _baseline(ctrl)
    states = set()
    for _ in range(60):
        snap = ctrl.update([make_shifted_hand(dx=0.0003)], {}, DT)
        states.add(snap.movement_state)
    assert states == {"DEAD_ZONE"}
    assert ctrl._cursor_pos.x == pytest.approx(config.CURSOR_RELATIVE_INIT_X, abs=1e-9)


def test_genuine_precision_movement_is_not_continuously_destroyed():
    # Real PRECISION displacement p50 = 0.00364.  Even a modest sustained
    # 0.001/frame move must accumulate -- the dead zone only parks per-frame
    # filtered steps below 0.000375, and sustained motion pushes the filtered
    # delta above it.  (Old 0.002 dead zone would park these below PRECISION
    # p50 and caused the "sometimes doesn't move" feel.)
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    snap, dist, moving_frames = _dz_sustained(ctrl, 0.001, 40)
    assert moving_frames == 0 or moving_frames < 40  # ramp-up suppressed, then moves
    assert dist > 0.004
    assert dist < 0.05
    assert snap.movement_state == "MOVING"


def test_precision_p90_displacement_moves_promptly():
    # Real PRECISION displacement p90 = 0.00569 -> clearly above the dead zone
    # from the very first frames (no visible dead-start).
    ctrl = CursorController(tracking_mode="RELATIVE", anchor_mode="PALM_CENTER")
    snap, dist, moving_frames = _dz_sustained(ctrl, 0.0057, 20)
    assert dist > 0.01
    assert snap.movement_state == "MOVING"
    assert moving_frames >= 3  # moves almost immediately, not after 30+ frames


# ------------------------------------------------------------------ #
# Full-suite regression guard for legacy behavior
# ------------------------------------------------------------------ #

def test_legacy_low_speed_still_tracks_with_min_gain():
    ctrl = CursorController(
        tracking_mode="RELATIVE", anchor_mode="PALM_CENTER", dead_zone=0.0
    )
    _baseline(ctrl)
    snap = ctrl.update([make_shifted_hand(dx=0.01)], {}, DT)
    assert snap.gain == pytest.approx(0.6, abs=0.15)  # precision regime
    assert snap.cursor_dx > 0
