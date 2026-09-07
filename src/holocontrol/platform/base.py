"""Platform-independent output layer for the real macOS cursor (Phase 4.0).

This module holds everything that does NOT touch the OS:

* the minimal ``CursorOutput`` interface (movement only -- YAGNI: no click /
  scroll methods yet),
* ``ScreenGeometry`` / ``ScreenMapper``: the pure mapping from a normalized
  HoloControl cursor delta to a logical macOS screen delta, plus bounds
  clamping.  This is the explicit "scaling layer" between the virtual unit
  screen and physical pixels,
* ``RealCursorDriver``: the startup arming / baseline state machine that
  decides, per camera frame, whether a movement should be emitted and, if so,
  what delta.  It is backend-agnostic and never calls the OS itself.

The only OS-touching code lives in ``macos_cursor.py`` via a
``CursorOutput`` implementation.  Keeping the two halves separate means the
whole decision process is unit-testable with a fake output and the real macOS
cursor is never moved during a test run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class OutputArmState(str, Enum):
    """Startup / safety arm states for the real cursor pipeline."""

    UNARMED = "UNARMED"
    """No real movement may be emitted (startup, or output disabled)."""
    BASELINING = "BASELINING"
    """A control hand is detected; acquiring the current real cursor position."""
    ARMED = "ARMED"
    """Baseline acquired; relative movement is allowed."""


class OutputFailure(str, Enum):
    """Why the real cursor output stopped emitting (safe disable)."""

    NONE = "NONE"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    UNSUPPORTED = "UNSUPPORTED"
    POST_FAILED = "POST_FAILED"
    MAPPING_ERROR = "MAPPING_ERROR"


class OutputState(str, Enum):
    """Per-frame output decision label (mirrors the driver's decision)."""

    UNARMED = "UNARMED"
    BASELINE = "BASELINE"
    MOVING = "MOVING"
    SUPPRESSED = "SUPPRESSED"
    MAPPING_GUARD = "MAPPING_GUARD"
    DISABLED_ERROR = "DISABLED_ERROR"


@dataclass(frozen=True)
class ScreenGeometry:
    """Logical (not physical) screen coordinates, in CGEvent global space.

    CGEvent positions use *logical points* with the origin at the TOP-LEFT of
    the primary display and y increasing downward (this is the only coordinate
    space CGEvent accepts).  ``width``/``height`` are the logical (points)
    size of the unified desktop; on Retina displays the physical pixel size is
    a multiple of these by the backing scale factor.
    """

    origin_x: float
    origin_y: float
    width: float
    height: float

    @property
    def min_x(self) -> float:
        return self.origin_x

    @property
    def max_x(self) -> float:
        return self.origin_x + self.width

    @property
    def min_y(self) -> float:
        return self.origin_y

    @property
    def max_y(self) -> float:
        return self.origin_y + self.height


class CursorOutput(Protocol):
    """Backend that moves the real OS cursor (movement only; Phase 4.0)."""

    def move_by(
        self,
        dx_points: float,
        dy_points: float,
        *,
        dragged: bool = False,
    ) -> None:
        """Move the cursor by (dx, dy) logical points, in CG y-down space.

        When ``dragged`` is True the backend posts a left-button-dragged event
        (button is DOWN); otherwise it warps normally (button UP).
        Implementations must clamp to the desktop bounds and never inject
        clicks or key events.
        """
        ...

    def warp_to(self, x_points: float, y_points: float) -> None:
        """Move the cursor to an absolute position in logical points.

        Used only by the double-click snap, which repositions the pointer by
        at most the promotion radius before posting the second click.
        Implementations must clamp to the desktop bounds.
        """
        ...

    def current_position_points(self) -> tuple[float, float]:
        """Return the current cursor position in logical points (y-down)."""
        ...


@dataclass
class ScreenMapper:
    """Pure scaling: normalized cursor delta -> logical screen delta.

    The Phase 3 model is::

        cursor_delta = hand_delta * CURSOR_RELATIVE_SCALE * relative_gain(speed)

    that normalized delta is then scaled here by ``points_per_unit`` (the
    logical screen size the unit virtual screen maps onto) so a hand sweep
    traverses a sensible distance on the real desktop.  The mapping is
    deliberately a single linear factor + the platform's own clamp, keeping
    sensitivity (RELATIVE_SCALE / gain) fully separate from the OS scaling.
    """

    def __init__(
        self,
        geometry: ScreenGeometry,
        points_per_unit: float,
    ) -> None:
        if not (points_per_unit > 0 and math.isfinite(points_per_unit)):
            raise ValueError("points_per_unit must be > 0 and finite")
        self.geometry = geometry
        self.points_per_unit = points_per_unit

    def delta_to_points(
        self,
        delta_x: float,
        delta_y: float,
    ) -> tuple[float, float]:
        """Map a normalized cursor delta to a logical-point delta.

        Returns (0.0, 0.0) for zero / non-finite input so suppressed frames
        and bad deltas never move the real cursor.
        """
        if not (math.isfinite(delta_x) and math.isfinite(delta_y)):
            return (0.0, 0.0)
        if delta_x == 0.0 and delta_y == 0.0:
            return (0.0, 0.0)
        return (delta_x * self.points_per_unit, delta_y * self.points_per_unit)


@dataclass
class RealCursorFrame:
    """The per-frame decision produced by ``RealCursorDriver``."""

    armed: bool
    arm_state: OutputArmState
    output_state: OutputState
    emit: bool
    """Whether a movement should be sent to the backend this frame."""
    delta_norm: tuple[float, float]
    """Normalized RELATIVE cursor delta (Phase 3 output), sign-preserved."""
    delta_points: tuple[float, float]
    """Logical-point delta to apply (y-down), zero when not emitting."""
    position_points: tuple[float, float]
    """Current real cursor position in logical points (y-down)."""
    target_points: tuple[float, float]
    """Absolute target the backend is asked to warp to (y-down)."""
    bounds_points: tuple[float, float, float, float]
    """Desktop bounds (min_x, min_y, max_x, max_y) in logical points."""


class RealCursorDriver:
    """Startup arming + per-frame emission gate for the real cursor.

    Safety model (spec):

    * startup UNARMED; a control hand must be detected and stable before the
      first movement is emitted (ARMED).  The very first hand frame MUST NOT
      jump the real cursor -- the driver baselines to the cursor's current
      position instead.
    * only "MOVING" frames with a non-zero cursor delta and no suppression
      reason emit exactly one movement request; dead-zone / FIST / outlier /
      hand-loss / rebaseline frames emit nothing (no event spam).
    * ``disable()`` (e.g. on an injected-event failure) latches the driver off
      until explicitly ``reset()``, so a CGEvent failure cannot cause a retry
      storm.

    The driver takes the already-computed ``CursorSnapshot`` from the Phase 3
    controller and only decides *whether and how far* to move -- it does not
    recompute cursory motion.
    """

    def __init__(
        self,
        mapper: ScreenMapper,
        backend: CursorOutput,
        stable_frames: int = 2,
        max_delta_points: float = 4000.0,
    ) -> None:
        self._mapper = mapper
        self._backend = backend
        self._stable_required = max(1, stable_frames)
        self._max_delta_points = max(0.0, max_delta_points)
        self._stable_seen = 0
        self._arm_state = OutputArmState.UNARMED
        self._failure = OutputFailure.NONE
        self._disabled = False
        self._position = (0.0, 0.0)
        self._has_position = False

    # -- public API ------------------------------------------------------

    @property
    def arm_state(self) -> OutputArmState:
        return self._arm_state

    @property
    def failure(self) -> OutputFailure:
        return self._failure

    @property
    def disabled(self) -> bool:
        return self._disabled

    @property
    def position_points(self) -> tuple[float, float]:
        return self._position

    @property
    def bounds_points(self) -> tuple[float, float, float, float]:
        g = self._mapper.geometry
        return (g.min_x, g.min_y, g.max_x, g.max_y)

    def reset(self) -> None:
        """Re-arm from scratch (used on hand loss re-entry / explicit resume)."""
        self._arm_state = OutputArmState.UNARMED
        self._stable_seen = 0
        self._disabled = False
        self._failure = OutputFailure.NONE
        self._has_position = False

    def disable(self, failure: OutputFailure) -> None:
        """Safe-disable: stop emitting, remember why, do not retry in a loop."""
        self._disabled = True
        self._failure = failure

    # -- per-frame decision ---------------------------------------------

    def apply(
        self,
        movement_state: str,
        cursor_dx: float,
        cursor_dy: float,
    ) -> RealCursorFrame:
        if self._disabled:
            return self._frame(OutputState.DISABLED_ERROR, emit=False)

        self._refresh_position()

        # Arming: only MOVING frames with a real delta drive the baseline
        # forward; suppressed frames neither arm nor emit.  The first cam frames
        # (and the arming frame) are BASELINE -- no warp, no jump.
        if self._arm_state is not OutputArmState.ARMED:
            if movement_state == "MOVING" and (cursor_dx != 0.0 or cursor_dy != 0.0):
                self._stable_seen += 1
                if self._stable_seen >= self._stable_required:
                    self._arm_state = OutputArmState.ARMED
            return self._frame(
                OutputState.BASELINE, emit=False, delta_norm=(cursor_dx, cursor_dy),
            )

        if movement_state != "MOVING":
            return self._frame(
                OutputState.SUPPRESSED, emit=False, delta_norm=(cursor_dx, cursor_dy),
            )
        if cursor_dx == 0.0 and cursor_dy == 0.0:
            return self._frame(
                OutputState.SUPPRESSED, emit=False, delta_norm=(cursor_dx, cursor_dy),
            )

        dx, dy = self._mapper.delta_to_points(cursor_dx, cursor_dy)
        # Mapping safety guard: a delta far beyond any plausible flick means a
        # units/coordinate regression; disable instead of warping wildly.
        if self._max_delta_points > 0.0 and math.hypot(dx, dy) > self._max_delta_points:
            self.disable(OutputFailure.MAPPING_ERROR)
            return self._frame(
                OutputState.MAPPING_GUARD, emit=False, delta_norm=(cursor_dx, cursor_dy),
            )
        if dx == 0.0 and dy == 0.0:
            return self._frame(
                OutputState.SUPPRESSED, emit=False, delta_norm=(cursor_dx, cursor_dy),
            )
        return self._frame(
            OutputState.MOVING,
            emit=True,
            delta_norm=(cursor_dx, cursor_dy),
            delta=(dx, dy),
        )

    # -- internals -------------------------------------------------------

    def _refresh_position(self) -> None:
        try:
            self._position = self._backend.current_position_points()
            self._has_position = True
        except Exception:
            # A backend that cannot read position still allows movement via
            # deltas; keep the last known position.
            self._has_position = self._has_position

    def _frame(
        self,
        output_state: OutputState,
        emit: bool,
        delta_norm: tuple[float, float] = (0.0, 0.0),
        delta: tuple[float, float] = (0.0, 0.0),
    ) -> RealCursorFrame:
        px, py = self._position
        dx, dy = delta
        tx = min(self._mapper.geometry.max_x, max(self._mapper.geometry.min_x, px + dx))
        ty = min(self._mapper.geometry.max_y, max(self._mapper.geometry.min_y, py + dy))
        g = self._mapper.geometry
        return RealCursorFrame(
            armed=self._arm_state is OutputArmState.ARMED,
            arm_state=self._arm_state,
            output_state=output_state,
            emit=emit,
            delta_norm=delta_norm,
            delta_points=delta,
            position_points=self._position,
            target_points=(tx, ty),
            bounds_points=(g.min_x, g.min_y, g.max_x, g.max_y),
        )
