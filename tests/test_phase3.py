"""Phase 3 virtual-cursor tests (no camera/OS required).

Covers: anchor, active-region mapping, One Euro filter, dead zone, motion
shaping, hand selection/switch, FIST freeze, pinch marker state, click
targets panel, and the local virtual-drag demo.
"""

from __future__ import annotations

import math

import pytest

from holocontrol.cursor.anchor import palm_center
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.filters import DeadZone, OneEuroFilter
from holocontrol.cursor.mapping import ActiveRegionMapping
from holocontrol.cursor.motion import MotionShaper
from holocontrol.cursor.types import (
    CursorMode,
    NormalizedPoint,
    TargetPanel,
    VirtualDragDemo,
    VirtualScreenPoint,
    pinch_marker_state,
)
from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
from holocontrol.vision.landmarks import Hand, Point3D

from tests.hand_factory import make_points


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #

DEFAULT_REGION = ActiveRegionMapping().region


def make_reading(pose: Pose, action: Action = Action.NONE) -> GestureReading:
    return GestureReading(
        gesture=Gesture(pose.value),
        raw_gesture=Gesture(pose.value),
        pose=pose,
        action=action,
    )


def shift_points(points, dx: float = 0.0, dy: float = 0.0) -> tuple[Point3D, ...]:
    return tuple(Point3D(p.x + dx, p.y + dy, p.z) for p in points)


def make_shifted_hand(
    dx: float = 0.0,
    dy: float = 0.0,
    handedness: str = "RIGHT",
) -> Hand:
    return Hand(
        points=shift_points(make_points(), dx, dy),
        handedness=handedness,
        score=0.95,
    )


def expected_raw(dx: float, dy: float) -> VirtualScreenPoint:
    anchor = palm_center(shift_points(make_points(), dx, dy))
    assert anchor is not None
    return ActiveRegionMapping().map(anchor)


DT = 1.0 / 30.0


# ------------------------------------------------------------------ #
# ANCHOR
# ------------------------------------------------------------------ #

def test_palm_center_known_geometry():
    center = palm_center(make_points())
    assert center is not None
    # Mean of wrist(0.5,0.9) + index/or/ring/pinky MCPs from hand_factory.
    assert center.x == pytest.approx(0.514, abs=1e-9)
    assert center.y == pytest.approx(0.606, abs=1e-9)


def test_palm_center_clamps_to_unit_square():
    pts = list(make_points())
    pts[0] = Point3D(0.5, 5.0, 0.0)  # mean y now exceeds 1.0
    center = palm_center(tuple(pts))
    assert center is not None
    assert center.y == 1.0
    assert 0.0 <= center.x <= 1.0


def test_palm_center_missing_landmark_safety():
    pts = list(make_points())
    pts[0] = Point3D(math.nan, 0.9, 0.0)
    pts[5] = Point3D(0.42, math.nan, 0.0)
    pts[9] = Point3D(math.inf, 0.5, 0.0)
    pts[13] = Point3D(math.nan, math.nan, 0.0)
    center = palm_center(tuple(pts))  # only pinky MCP survives -> < 3 valid
    assert center is None


def test_palm_center_short_tuple_safe():
    assert palm_center((Point3D(0.5, 0.9, 0.0), Point3D(0.4, 0.8, 0.0))) is None
    assert palm_center(()) is None


# ------------------------------------------------------------------ #
# MAPPING
# ------------------------------------------------------------------ #

def test_mapping_center_maps_center():
    m = ActiveRegionMapping()
    out = m.map(NormalizedPoint(0.5, 0.5))
    assert out.x == pytest.approx(0.5)
    assert out.y == pytest.approx(0.5)


def test_mapping_region_corners_map_virtual_corners():
    m = ActiveRegionMapping()
    x_min, x_max, y_min, y_max = m.region
    assert m.map(NormalizedPoint(x_min, y_min)) == VirtualScreenPoint(0, 0)
    assert m.map(NormalizedPoint(x_max, y_min)) == VirtualScreenPoint(1, 0)
    assert m.map(NormalizedPoint(x_min, y_max)) == VirtualScreenPoint(0, 1)
    assert m.map(NormalizedPoint(x_max, y_max)) == VirtualScreenPoint(1, 1)


def test_mapping_outside_region_clamps():
    m = ActiveRegionMapping()
    assert m.map(NormalizedPoint(0.0, 0.5)).x == pytest.approx(0.0)
    assert m.map(NormalizedPoint(1.0, 0.5)).x == pytest.approx(1.0)
    assert m.map(NormalizedPoint(0.5, 1.0)).y == pytest.approx(1.0)
    assert m.map(NormalizedPoint(-0.5, -3.0)) == VirtualScreenPoint(0, 0)


def test_mapping_mirror_behavior():
    m = ActiveRegionMapping(mirror_x=True)
    plain = ActiveRegionMapping()
    for p in (NormalizedPoint(0.2, 0.15), NormalizedPoint(0.5, 0.5), NormalizedPoint(0.8, 0.85)):
        mirrored = m.map(p)
        regular = plain.map(p)
        assert mirrored.x == pytest.approx(1.0 - regular.x)
        assert mirrored.y == pytest.approx(regular.y)


def test_mapping_invalid_config_rejected():
    with pytest.raises(ValueError):
        ActiveRegionMapping(x_min=0.8, x_max=0.2)
    with pytest.raises(ValueError):
        ActiveRegionMapping(x_min=0.2, x_max=0.2)
    with pytest.raises(ValueError):
        ActiveRegionMapping(y_min=-0.1, y_max=0.5)
    with pytest.raises(ValueError):
        ActiveRegionMapping(y_min=0.3, y_max=1.2)
    with pytest.raises(ValueError):
        ActiveRegionMapping(x_min=math.nan, x_max=0.8)


# ------------------------------------------------------------------ #
# ONE EURO FILTER
# ------------------------------------------------------------------ #

def test_one_euro_constant_position_converges():
    f = OneEuroFilter()
    assert f.update(0.5, DT) == pytest.approx(0.5)
    for _ in range(30):
        assert f.update(0.5, DT) == pytest.approx(0.5)


def test_one_euro_small_jitter_suppressed():
    f = OneEuroFilter()
    f.update(0.5, DT)
    for _ in range(10):
        f.update(0.5, DT)
    worst = 0.0
    for i in range(60):
        noise = 0.001 * math.sin(i * 13)  # deterministic small jitter
        out = f.update(0.5 + noise, DT)
        worst = max(worst, abs(out - 0.5))
    assert worst <= 0.001


def test_one_euro_fast_movement_responsive():
    f = OneEuroFilter()
    f.update(0.0, DT)
    out = 0.0
    for _ in range(20):  # throttle to 0.5 normalized units in 20 frames
        out = f.update(0.5, DT)
    assert out > 0.30  # far ahead of a heavy EMA would be


def test_one_euro_reset_works():
    f = OneEuroFilter()
    f.update(0.2, DT)
    for _ in range(10):
        f.update(0.9, DT)
    f.reset()
    assert f.update(0.7, DT) == pytest.approx(0.7)  # re-anchors immediately


def test_one_euro_zero_and_large_dt_safe():
    f = OneEuroFilter()
    out0 = f.update(0.5, 0.0)
    assert math.isfinite(out0)
    out1 = f.update(0.7, -1.0)
    assert math.isfinite(out1)
    out2 = f.update(0.9, 1e9)
    assert math.isfinite(out2)
    assert out2 == pytest.approx(0.9)


# ------------------------------------------------------------------ #
# DEAD ZONE
# ------------------------------------------------------------------ #

def test_dead_zone_tiny_movement_ignored():
    dz = DeadZone(0.01)
    assert dz.update(VirtualScreenPoint(0.5, 0.5)) == VirtualScreenPoint(0.5, 0.5)
    assert dz.update(VirtualScreenPoint(0.507, 0.5)) is None
    assert dz.update(VirtualScreenPoint(0.506, 0.506)) is None


def test_dead_zone_meaningful_movement_passes():
    dz = DeadZone(0.01)
    dz.update(VirtualScreenPoint(0.5, 0.5))
    out = dz.update(VirtualScreenPoint(0.52, 0.5))
    assert out == VirtualScreenPoint(0.52, 0.5)


# ------------------------------------------------------------------ #
# MOTION SHAPING
# ------------------------------------------------------------------ #

def _velocities():
    return [0.0, 0.1, 0.3, 0.7, 1.5, 2.5, 5.0, 20.0]


def test_motion_linear_mapping():
    shaper = MotionShaper(mode=CursorMode.LINEAR)
    out = shaper.apply(
        VirtualScreenPoint(0.2, 0.2), VirtualScreenPoint(0.8, 0.8), DT, 5.0
    )
    assert out == VirtualScreenPoint(0.8, 0.8)


def test_motion_acceleration_monotonic():
    shaper = MotionShaper(mode=CursorMode.ACCELERATED)
    gains = [shaper.gain(v) for v in _velocities()]
    assert gains == sorted(gains)


def test_motion_gain_bounded():
    shaper = MotionShaper(mode=CursorMode.ACCELERATED)
    for v in [float("-inf"), 0.0, 0.01, 0.3, 1.0, 3.0, 100.0, float("inf")]:
        g = shaper.gain(v)
        assert shaper.min_gain <= g <= shaper.max_gain


def test_motion_no_nan_inf():
    shaper = MotionShaper(mode=CursorMode.ACCELERATED)
    for dt in (1e-9, 0.0, -1.0, 1.0, 1e9):
        for v in (0.0, float("inf"), float("nan")):
            g = shaper.gain(v)
            out = shaper.apply(
                VirtualScreenPoint(0.3, 0.3), VirtualScreenPoint(0.9, 0.9), dt, v
            )
            assert math.isfinite(g)
            assert math.isfinite(out.x) and math.isfinite(out.y)


def test_motion_first_frame_snaps():
    shaper = MotionShaper(mode=CursorMode.ACCELERATED)
    target = VirtualScreenPoint(0.9, 0.2)
    assert shaper.apply(None, target, DT, 7.0) == target


# ------------------------------------------------------------------ #
# HAND SELECTION
# ------------------------------------------------------------------ #

def test_preferred_hand_selected():
    ctrl = CursorController(preferred_hand="RIGHT")
    snap = ctrl.update(
        [make_shifted_hand(handedness="RIGHT"), make_shifted_hand(dx=0.1, handedness="LEFT")],
        {},
        DT,
    )
    assert snap.active
    assert snap.control_hand == "RIGHT"


def test_missing_preferred_falls_back():
    ctrl = CursorController(preferred_hand="RIGHT")
    snap = ctrl.update([make_shifted_hand(dx=0.1, handedness="LEFT")], {}, DT)
    assert snap.active
    assert snap.control_hand == "LEFT"


def test_hand_switch_resets_and_anti_flaps():
    ctrl = CursorController(tracking_mode="ABSOLUTE", anchor_mode="PALM_CENTER", preferred_hand="RIGHT", switch_confirm_frames=5)

    s1 = ctrl.update([make_shifted_hand(handedness="RIGHT")], {}, DT)
    assert s1.control_hand == "RIGHT"

    # Preferred disappears -> immediate fallback to LEFT, signal re-anchored.
    s2 = ctrl.update([make_shifted_hand(dx=0.12, dy=0.05, handedness="LEFT")], {}, DT)
    assert s2.control_hand == "LEFT"
    left_raw = expected_raw(0.12, 0.05)
    assert s2.raw is not None
    assert s2.raw.x == pytest.approx(left_raw.x)
    assert s2.raw.y == pytest.approx(left_raw.y)
    assert s2.position is not None
    assert s2.position.x == pytest.approx(left_raw.x)  # snapped, no stale filter

    # Preferred reappears alongside LEFT -> stays LEFT until confirm frames.
    for _ in range(4):
        s = ctrl.update(
            [
                make_shifted_hand(dx=0.2, handedness="RIGHT"),
                make_shifted_hand(dx=0.12, dy=0.05, handedness="LEFT"),
            ],
            {},
            DT,
        )
        assert s.control_hand == "LEFT"
    s5 = ctrl.update(
        [
            make_shifted_hand(dx=0.2, handedness="RIGHT"),
            make_shifted_hand(dx=0.12, dy=0.05, handedness="LEFT"),
        ],
        {},
        DT,
    )
    assert s5.control_hand == "RIGHT"


def test_no_hands_inactive():
    ctrl = CursorController()
    snap = ctrl.update([], {}, DT)
    assert not snap.active
    assert snap.control_hand is None
    assert snap.position is None


# ------------------------------------------------------------------ #
# CURSOR ACTIVATION / FIST FREEZE
# ------------------------------------------------------------------ #

def test_fist_freeze_parks_cursor():
    ctrl = CursorController()
    s1 = ctrl.update(
        [make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT
    )
    assert s1.active and not s1.frozen
    parked = s1.position
    assert parked is not None

    # Phase 3.2: FIST clutch arms only after N consecutive FIST frames.
    tracked = None
    for _ in range(3):
        s = ctrl.update(
            [make_shifted_hand(dx=0.01)],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
        assert not s.frozen  # arming frames still track
        tracked = s

    # Arming FIST frame 4 -> clutch engaged, hand moves but cursor stays parked
    # at the last tracked position (dead zone is calibration-derived now, so the
    # small 0.01 arming steps legitimately move the cursor).
    s2 = ctrl.update(
        [make_shifted_hand(dx=0.35)],
        {"RIGHT": make_reading(Pose.FIST)},
        DT,
    )
    assert s2.frozen
    assert s2.position == tracked.position


def test_single_fist_frame_does_not_freeze():
    """One transient FIST frame (classifier error) must not freeze the cursor."""
    ctrl = CursorController()
    s1 = ctrl.update(
        [make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT
    )
    snap = ctrl.update(
        [make_shifted_hand(dx=0.02)],
        {"RIGHT": make_reading(Pose.FIST)},
        DT,
    )
    assert not snap.frozen
    assert snap.movement_state != "FIST_CLUTCH"


def test_unfreeze_resumes_and_snaps():
    ctrl = CursorController(tracking_mode="ABSOLUTE", anchor_mode="PALM_CENTER")
    s1 = ctrl.update(
        [make_shifted_hand()], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT
    )
    # Arm the clutch (4 consecutive FIST frames).
    for _ in range(4):
        ctrl.update(
            [make_shifted_hand(dx=0.35)],
            {"RIGHT": make_reading(Pose.FIST)},
            DT,
        )
    parked = ctrl._emit
    assert parked is not None
    # Release: two non-FIST frames disarm (release debounce), then tracking
    # resumes and re-anchors toward the (clamped) new raw position.
    s3 = None
    for _ in range(5):
        s3 = ctrl.update(
            [make_shifted_hand(dx=0.35)],
            {"RIGHT": make_reading(Pose.OPEN_PALM)},
            DT,
        )
    assert not s3.frozen
    new_raw = expected_raw(0.35, 0.0)
    assert s3.position is not None
    assert s3.position.x == pytest.approx(new_raw.x)
    assert s3.position.y == pytest.approx(new_raw.y)


def test_freezing_on_fist_can_be_disabled():
    ctrl = CursorController(freeze_on_fist=False)
    s2 = ctrl.update(
        [make_shifted_hand(dx=0.1)],
        {"RIGHT": make_reading(Pose.FIST)},
        DT,
    )
    assert not s2.frozen


def test_anchor_failure_parks_without_crashing():
    pts = list(make_points())
    pts[0] = Point3D(math.nan, math.nan, 0.0)
    pts[5] = Point3D(math.nan, math.nan, 0.0)
    pts[9] = Point3D(math.nan, math.nan, 0.0)
    hand = Hand(tuple(pts), "RIGHT", 0.95)
    ctrl = CursorController(tracking_mode="ABSOLUTE")
    snap = ctrl.update([hand], {"RIGHT": make_reading(Pose.OPEN_PALM)}, DT)
    assert snap.active
    assert snap.raw is None
    assert snap.position is None


def test_discontinuity_guard_resets_signal():
    ctrl = CursorController(tracking_mode="ABSOLUTE", max_raw_jump=0.3)
    ctrl.update([make_shifted_hand()], {}, DT)
    snap = ctrl.update([make_shifted_hand(dx=1.2)], {}, DT)
    assert snap.position is not None
    assert snap.position.x == pytest.approx(1.0)  # snapped, not swept


def test_controller_first_frame_snaps_to_raw():
    ctrl = CursorController(tracking_mode="ABSOLUTE", anchor_mode="PALM_CENTER")
    snap = ctrl.update([make_shifted_hand()], {}, DT)
    raw = expected_raw(0.0, 0.0)
    assert snap.raw is not None
    assert snap.position is not None
    assert snap.position.x == pytest.approx(raw.x)
    assert snap.position.y == pytest.approx(raw.y)


# ------------------------------------------------------------------ #
# PINCH VISUAL STATE
# ------------------------------------------------------------------ #

def test_pinch_marker_states():
    assert pinch_marker_state(Action.PINCH_START) == "PRESSED"
    assert pinch_marker_state(Action.PINCH_HOLD) == "PRESSED"
    assert pinch_marker_state(Action.PINCH_RELEASE) == "RELEASED"
    assert pinch_marker_state(Action.NONE) == "NORMAL"


# ------------------------------------------------------------------ #
# CLICK TARGETS PANEL
# ------------------------------------------------------------------ #

def test_target_panel_has_five_defaults():
    panel = TargetPanel()
    names = [t.name for t in panel.targets]
    assert names == ["CENTER", "TOP LEFT", "TOP RIGHT", "BOTTOM LEFT", "BOTTOM RIGHT"]


def test_target_panel_select_and_release():
    panel = TargetPanel()
    center = VirtualScreenPoint(0.5, 0.5)
    panel.update(center, Action.PINCH_START)
    assert panel.selected_name() == "CENTER"
    panel.update(center, Action.PINCH_HOLD)
    assert panel.selected_name() == "CENTER"
    panel.update(center, Action.PINCH_RELEASE)
    assert panel.selected_name() is None


def test_target_panel_pinch_outside_selects_nothing():
    panel = TargetPanel()
    # Between the center and the corner targets (no target at 0.3,0.3).
    panel.update(VirtualScreenPoint(0.3, 0.3), Action.PINCH_START)
    assert panel.selected_name() is None


# ------------------------------------------------------------------ #
# VIRTUAL DRAG DEMO
# ------------------------------------------------------------------ #

def test_drag_start_over_target_selects():
    demo = VirtualDragDemo()
    assert not demo.target.grabbed
    demo.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_START)
    assert demo.target.grabbed
    assert demo._grab_offset == pytest.approx((0.08, 0.08))


def test_drag_hold_moves_target():
    demo = VirtualDragDemo()
    demo.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_START)
    demo.update(VirtualScreenPoint(0.6, 0.5), Action.PINCH_HOLD)
    assert demo.target.x == pytest.approx(0.52)
    assert demo.target.y == pytest.approx(0.42)


def test_drag_release_drops():
    demo = VirtualDragDemo()
    demo.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_START)
    demo.update(VirtualScreenPoint(0.8, 0.8), Action.PINCH_RELEASE)
    assert not demo.target.grabbed
    demo.update(VirtualScreenPoint(0.2, 0.2), Action.PINCH_HOLD)
    assert demo.target.x == pytest.approx(0.42)
    assert demo.target.y == pytest.approx(0.42)


def test_drag_pinch_outside_target_starts_nothing():
    demo = VirtualDragDemo()
    demo.update(VirtualScreenPoint(0.05, 0.05), Action.PINCH_START)
    assert not demo.target.grabbed
    demo.update(VirtualScreenPoint(0.7, 0.7), Action.PINCH_HOLD)
    assert demo.target.x == pytest.approx(0.42)
    assert demo.target.y == pytest.approx(0.42)


def test_drag_clamps_to_surface():
    demo = VirtualDragDemo()
    demo.update(VirtualScreenPoint(0.5, 0.5), Action.PINCH_START)
    demo.update(VirtualScreenPoint(1.5, -0.5), Action.PINCH_HOLD)
    assert demo.target.x == pytest.approx(1.0 - demo.target.w)
    assert demo.target.y == pytest.approx(0.0)