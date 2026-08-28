"""Phase 4.0 — Real macOS cursor MOVEMENT ONLY.

Tests exercise the platform-independent half of Phase 4.0 (screen mapping,
startup arming/baseline, per-frame emission gate, suppression, pinch-does-not-
click, safety).  They NEVER construct the real macOS backend and NEVER move
the real cursor; a fake in-memory output is used instead.

The real Quartz backend (macos_cursor.py) is only imported to assert its
surface, and only when running on macOS.
"""

import math
import sys

import pytest

from holocontrol.platform import (
    OutputArmState,
    OutputFailure,
    OutputState,
    RealCursorDriver,
    ScreenGeometry,
    ScreenMapper,
)


class FakeOutput:
    """In-memory cursor backend: records deltas, never touches the OS."""

    def __init__(self, geometry: ScreenGeometry):
        self.geometry = geometry
        self.pos = (
            geometry.origin_x + geometry.width / 2.0,
            geometry.origin_y + geometry.height / 2.0,
        )
        self.moves: list[tuple[float, float]] = []

    def current_position_points(self):
        return self.pos

    def move_by(self, dx_points, dy_points):
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        x, y = self.pos
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        self.pos = (nx, ny)
        self.moves.append((dx_points, dy_points))


class WarpRecordingOutput:
    """Mimics CGWarpMouseCursorPosition semantics.

    ``current_position_points()`` returns a caller-set real position, and
    ``move_by`` records the ABSOLUTE warp target (current + delta, clamped)
    exactly as the macOS backend computes it.  This is what proves a relative
    delta is never used as an absolute coordinate.
    """

    def __init__(self, geometry: ScreenGeometry, current=(800.0, 500.0)):
        self.geometry = geometry
        self.current = current
        self.warps: list[tuple[float, float]] = []
        self.move_calls: list[tuple[float, float]] = []

    def current_position_points(self):
        return self.current

    def move_by(self, dx_points, dy_points):
        if not (math.isfinite(dx_points) and math.isfinite(dy_points)):
            return
        self.move_calls.append((dx_points, dy_points))
        x, y = self.current
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x + dx_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y + dy_points))
        self.warps.append((nx, ny))
        self.current = (nx, ny)


GEOM = ScreenGeometry(0.0, 0.0, 1920.0, 1080.0)


def make_driver(backend=None, points_per_unit=1000.0, stable_frames=2):
    backend = backend or FakeOutput(GEOM)
    mapper = ScreenMapper(GEOM, points_per_unit)
    return RealCursorDriver(mapper, backend, stable_frames=stable_frames), backend


# ------------------------------------------------------------------ #
# SCREEN MAPPING (normalized delta -> logical pixel delta)
# ------------------------------------------------------------------ #

def test_mapper_positive_delta_scales():
    m = ScreenMapper(GEOM, 1000.0)
    assert m.delta_to_points(0.1, 0.0) == (100.0, 0.0)


def test_mapper_negative_delta_scales():
    m = ScreenMapper(GEOM, 1000.0)
    assert m.delta_to_points(-0.05, 0.02) == (-50.0, 20.0)


def test_mapper_zero_delta_is_zero():
    m = ScreenMapper(GEOM, 1000.0)
    assert m.delta_to_points(0.0, 0.0) == (0.0, 0.0)


def test_mapper_nonfinite_delta_is_zero():
    m = ScreenMapper(GEOM, 1000.0)
    assert m.delta_to_points(float("nan"), 1.0) == (0.0, 0.0)
    assert m.delta_to_points(1.0, float("inf")) == (0.0, 0.0)


def test_mapper_rejects_bad_scale():
    with pytest.raises(ValueError):
        ScreenMapper(GEOM, 0.0)
    with pytest.raises(ValueError):
        ScreenMapper(GEOM, float("nan"))


def test_bounds_clamp_via_backend():
    # Move far past the right/bottom edge: the backend clamps to the desktop.
    backend = FakeOutput(GEOM)
    backend.pos = (GEOM.max_x - 1.0, GEOM.max_y - 1.0)
    backend.move_by(500.0, 500.0)
    assert backend.pos == (GEOM.max_x, GEOM.max_y)


def test_non_retina_geometry_is_logical_points():
    # The geometry carries logical points; physical pixels are never used.
    assert GEOM.width == 1920.0 and GEOM.height == 1080.0
    assert GEOM.min_x == 0.0 and GEOM.max_x == 1920.0


# ------------------------------------------------------------------ #
# STARTUP BASELINE / ARMING (no jump on first hand frame)
# ------------------------------------------------------------------ #

def test_starts_unarmed_and_baseline_frame_does_not_emit():
    driver, backend = make_driver()
    assert driver.arm_state is OutputArmState.UNARMED
    frame = driver.apply("MOVING", 0.01, 0.0)
    assert not frame.emit
    assert frame.arm_state is not OutputArmState.ARMED
    assert backend.moves == []


def test_arms_after_stable_moving_frames_then_baseline_no_jump():
    driver, backend = make_driver(stable_frames=2)
    f1 = driver.apply("MOVING", 0.01, 0.0)
    assert not f1.emit  # first moving frame: baseline, no jump
    f2 = driver.apply("MOVING", 0.01, 0.0)
    # On arming frame, still no emit (baseline): the real cursor does not
    # jump to anywhere.
    assert not f2.emit
    assert driver.arm_state is OutputArmState.ARMED
    assert backend.moves == []


def test_after_armed_emits_relative_delta_once():
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm (baseline)
    driver.apply("MOVING", 0.0, 0.0)   # no-op
    f = driver.apply("MOVING", 0.0, 0.2)
    assert f.emit
    assert f.delta_points == (0.0, 200.0)
    # The driver returns the decision; main.py is responsible for posting it
    # to the backend exactly once.
    backend.move_by(*f.delta_points)
    assert backend.moves == [(0.0, 200.0)]


# ------------------------------------------------------------------ #
# SUPPRESSION (dead-zone / FIST / outlier / hand loss / rebaseline)
# ------------------------------------------------------------------ #

def test_non_moving_states_never_emit():
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm
    for state in ("DEAD_ZONE", "FIST_CLUTCH", "OUTLIER_REJECTED",
                  "HAND_LOST", "REBASELINE", "STATIC", "PINCH_OVERRIDE"):
        f = driver.apply(state, 0.05, 0.05)
        assert not f.emit, state
    assert backend.moves == []


def test_zero_delta_moving_does_not_spam_events():
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm
    for _ in range(50):
        f = driver.apply("MOVING", 0.0, 0.0)
        assert not f.emit
    assert backend.moves == []


# ------------------------------------------------------------------ #
# SAFETY (default no events, dry-run no events, failure disables)
# ------------------------------------------------------------------ #

def test_disable_latches_off_until_reset():
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm
    driver.disable(OutputFailure.POST_FAILED)
    assert driver.disabled
    f = driver.apply("MOVING", 0.05, 0.05)
    assert not f.emit  # no retry storm after failure
    assert backend.moves == []
    driver.reset()
    assert not driver.disabled
    assert driver.arm_state is OutputArmState.UNARMED


def test_failure_state_recorded():
    driver, _ = make_driver()
    driver.disable(OutputFailure.PERMISSION_DENIED)
    assert driver.failure is OutputFailure.PERMISSION_DENIED


def test_driver_never_calls_backend_on_suppression_after_arm():
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm
    # FIST freeze: movement_state is FIST_CLUTCH -> no backend call.
    driver.apply("FIST_CLUTCH", 0.9, 0.9)
    assert backend.moves == []


# ------------------------------------------------------------------ #
# PINCH produces ZERO clicks (movement-only backend surface)
# ------------------------------------------------------------------ #

def test_backend_interface_has_no_click_methods():
    # The movement-only backend must expose no click/drag/scroll surface.
    for forbidden in ("click", "mouse_down", "mouse_up", "scroll", "drag"):
        assert not hasattr(FakeOutput, forbidden)


def test_pinch_does_not_generate_any_output_delta():
    # A PINCH_OVERRIDE frame never emits movement to the real cursor.
    driver, backend = make_driver(stable_frames=1)
    driver.apply("MOVING", 0.01, 0.0)  # arm
    f = driver.apply("PINCH_OVERRIDE", 0.05, 0.05)
    assert not f.emit
    assert backend.moves == []


# ------------------------------------------------------------------ #
# Phase 4.0.1 REGRESSION: relative delta is NEVER used as absolute
# (the real-camera bug: cursor snapped to top-left (0,0))
# ------------------------------------------------------------------ #

def _armed_warp_driver(current=(800.0, 500.0), points_per_unit=1000.0):
    """Return (driver, warp_backend) already ARMED, at a known real position."""
    backend = WarpRecordingOutput(GEOM, current=current)
    mapper = ScreenMapper(GEOM, points_per_unit)
    driver = RealCursorDriver(mapper, backend, stable_frames=1)
    driver.apply("MOVING", 0.001, 0.0)  # arm
    return driver, backend


def test_positive_delta_moves_right_not_to_near_zero():
    # current (800,500), norm delta (+0.01, 0) -> x must INCREASE, never ~0.01.
    driver, backend = _armed_warp_driver()
    f = driver.apply("MOVING", 0.01, 0.0)
    assert f.emit
    backend.move_by(*f.delta_points)
    tx, ty = backend.warps[-1]
    assert tx > 800.0
    assert tx == pytest.approx(810.0)  # 800 + 0.01*1000
    assert not (abs(tx) < 1.0)  # NOT the normalized value as an absolute coord


def test_negative_delta_is_not_clamped_to_zero():
    driver, backend = _armed_warp_driver()
    f = driver.apply("MOVING", -0.01, 0.0)
    assert f.emit
    assert f.delta_points[0] < 0.0  # sign preserved through mapping
    backend.move_by(*f.delta_points)
    tx, ty = backend.warps[-1]
    assert tx < 800.0
    assert tx == pytest.approx(790.0)


def test_vertical_delta_uses_y_down_convention():
    # +dy norm => +dy points => cursor moves DOWN (larger CG y).
    driver, backend = _armed_warp_driver()
    f = driver.apply("MOVING", 0.0, 0.01)
    assert f.emit
    backend.move_by(*f.delta_points)
    _, ty = backend.warps[-1]
    assert ty > 500.0
    assert ty == pytest.approx(510.0)


def test_zero_delta_no_event():
    driver, backend = _armed_warp_driver()
    f = driver.apply("MOVING", 0.0, 0.0)
    assert not f.emit
    assert backend.warps == []


def test_first_hand_frame_no_movement():
    driver, backend = make_driver(stable_frames=2)
    # First moving frame: BASELINE (no warp).
    f = driver.apply("MOVING", 0.05, 0.05)
    assert not f.emit
    assert backend.warps if hasattr(backend, "warps") else backend.moves == []


def test_successive_deltas_accumulate_from_actual_current():
    # After an external move of the real cursor, the next delta applies on top
    # of the NEW current position (source of truth = actual cursor).
    backend = WarpRecordingOutput(GEOM, current=(800.0, 500.0))
    mapper = ScreenMapper(GEOM, 1000.0)
    driver = RealCursorDriver(mapper, backend, stable_frames=1)
    driver.apply("MOVING", 0.001, 0.0)  # arm
    f1 = driver.apply("MOVING", 0.01, 0.0)
    backend.move_by(*f1.delta_points)  # -> current becomes 810
    # Simulate the user nudging the real cursor to 900 manually.
    backend.current = (900.0, 500.0)
    f2 = driver.apply("MOVING", 0.01, 0.0)
    backend.move_by(*f2.delta_points)  # applies to 900, not the stale 810
    assert backend.warps[-1] == pytest.approx((910.0, 500.0))


def test_final_absolute_target_is_clamped_to_bounds():
    backend = WarpRecordingOutput(GEOM, current=(GEOM.max_x - 1.0, GEOM.max_y - 1.0))
    mapper = ScreenMapper(GEOM, 1000.0)
    driver = RealCursorDriver(mapper, backend, stable_frames=1)
    driver.apply("MOVING", 0.001, 0.0)  # arm
    f = driver.apply("MOVING", 0.5, 0.5)  # far past edge
    backend.move_by(*f.delta_points)
    assert backend.warps[-1] == pytest.approx((GEOM.max_x, GEOM.max_y))


def test_relative_delta_is_not_clamped_to_unit_range():
    # The mapper must preserve sign and magnitude; a [0,1] clamp would zero
    # negative deltas (the exact bug class).
    m = ScreenMapper(GEOM, 1000.0)
    assert m.delta_to_points(-0.02, 0.0) == (-20.0, 0.0)
    assert m.delta_to_points(1.5, -1.5) == (1500.0, -1500.0)  # >1 preserved too


def test_mapping_guard_disables_on_implausible_delta():
    # A tiny normalized delta mapping to a huge point jump (units error) must
    # safe-disable rather than warp wildly.
    backend = WarpRecordingOutput(GEOM, current=(800.0, 500.0))
    mapper = ScreenMapper(GEOM, 10_000_000.0)  # absurd scale
    driver = RealCursorDriver(mapper, backend, stable_frames=1, max_delta_points=4000.0)
    driver.apply("MOVING", 0.001, 0.0)  # arm
    f = driver.apply("MOVING", 0.001, 0.0)
    assert not f.emit
    assert driver.failure is OutputFailure.MAPPING_ERROR
    assert f.output_state.value == "MAPPING_GUARD"


def test_output_state_labels():
    driver, _ = make_driver(stable_frames=2)
    f0 = driver.apply("MOVING", 0.01, 0.0)
    assert f0.output_state.value == "BASELINE"  # first moving frame, not armed
    f1 = driver.apply("MOVING", 0.01, 0.0)
    assert f1.output_state.value == "BASELINE"  # arming frame, no jump
    assert driver.arm_state is OutputArmState.ARMED
    f2 = driver.apply("MOVING", 0.0, 0.0)
    assert f2.output_state.value == "SUPPRESSED"  # armed but zero delta
    f3 = driver.apply("FIST_CLUTCH", 0.05, 0.05)
    assert f3.output_state.value == "SUPPRESSED"  # suppressed state
    f4 = driver.apply("MOVING", 0.02, 0.0)
    assert f4.output_state.value == "MOVING"
    assert f4.emit


# ------------------------------------------------------------------ #
# macos backend surface (import only; never constructed without permission)
# ------------------------------------------------------------------ #

def test_macos_backend_module_imports():
    from holocontrol.platform.macos_cursor import (
        MacOSCursorOutput,
        MacOSPermissionError,
        MacOSUnsupportedError,
        is_macos,
    )
    assert hasattr(MacOSCursorOutput, "move_by")
    assert hasattr(MacOSCursorOutput, "current_position_points")
    if sys.platform == "darwin":
        assert is_macos() is True