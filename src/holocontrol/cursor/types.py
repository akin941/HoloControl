"""Phase 3 virtual-cursor value types.

Pure Python, platform-independent, MediaPipe/OpenCV-free.  The cursor layer
consumes the project's own normalized landmark data and gesture readings
(Pose/Action) and produces a virtual cursor that lives exclusively inside
the HoloControl debug window -- no OS mouse involvement.

Virtual screen model:
    * NormalizedPoint   -- camera/normalized image space [0, 1]^2.
    * VirtualScreenPoint -- position on the virtual screen.  Phase 3 uses a
      unit virtual screen [0, 1]^2 rendered into the preview window; the
      distinct type exists so a later phase can swap in real screen space
      without touching the mapping/filter pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from math import hypot

from holocontrol.gestures.types import Action

_EPS = 1e-9


def clamp01(value: float) -> float:
    """Clamp into [0, 1]."""
    return min(1.0, max(0.0, value))


@dataclass(frozen=True)
class NormalizedPoint:
    """A point in normalized image/camera space, axis values in [0, 1]."""

    x: float
    y: float


@dataclass(frozen=True)
class VirtualScreenPoint:
    """A point on the virtual screen (Phase 3: unit square [0, 1]^2)."""

    x: float
    y: float

    def __sub__(self, other: VirtualScreenPoint) -> VirtualScreenPoint:
        return VirtualScreenPoint(self.x - other.x, self.y - other.y)

    def dist(self, other: VirtualScreenPoint) -> float:
        return hypot(self.x - other.x, self.y - other.y)


class CursorMode(str, Enum):
    """Motion shaping mode."""

    LINEAR = "LINEAR"
    ACCELERATED = "ACCELERATED"


class TrackingMode(str, Enum):
    """Camera->screen tracking mode."""

    ABSOLUTE = "ABSOLUTE"
    RELATIVE = "RELATIVE"


class AnchorMode(str, Enum):
    """Anchor selection mode."""

    PALM_CENTER = "PALM_CENTER"
    INDEX_MCP = "INDEX_MCP"
    INDEX_MCP_HYBRID = "INDEX_MCP_HYBRID"
    INDEX_TIP = "INDEX_TIP"


class MovementState(str, Enum):
    """Per-frame decision the cursor pipeline made (Phase 3.2).

    The value explains why this frame moved (MOVING), did not move because
    there was nothing to track (STATIC / HAND_LOST / ANCHOR_UNAVAILABLE),
    or was explicitly suppressed (DEAD_ZONE / FIST_CLUTCH / PINCH_OVERRIDE /
    REBASELINE / HAND_SWITCH / OUTLIER_REJECTED).
    """

    MOVING = "MOVING"
    STATIC = "STATIC"
    DEAD_ZONE = "DEAD_ZONE"
    FIST_CLUTCH = "FIST_CLUTCH"
    PINCH_OVERRIDE = "PINCH_OVERRIDE"
    PINCH_LOCK = "PINCH_LOCK"
    SCROLL = "SCROLL"
    """T20: the ring-pinch scroll gesture is held; the pointer is frozen
    while the (still-tracked) hand delta drives ScrollController instead."""
    REBASELINE = "REBASELINE"
    HAND_SWITCH = "HAND_SWITCH"
    HAND_LOST = "HAND_LOST"
    ANCHOR_UNAVAILABLE = "ANCHOR_UNAVAILABLE"
    OUTLIER_REJECTED = "OUTLIER_REJECTED"


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile of a sorted-able list of finite floats.

    Returns 0.0 for an empty list.  Non-finite values are ignored.  `p` is a
    fraction in [0, 1] (0.90 == 90th percentile).
    """
    clean = [v for v in values if v is not None and abs(v) == abs(v)]
    if not clean:
        return 0.0
    if p is None or not math.isfinite(p) or p <= 0.0:
        return min(clean)
    if p >= 1.0:
        return max(clean)
    order = sorted(clean)
    idx = min(len(order) - 1, math.ceil(p * len(order)) - 1)
    return order[idx]


@dataclass(frozen=True)
class CursorSnapshot:
    """Immutable per-frame cursor pipeline output (debug + controller state)."""

    active: bool
    """A control hand is driving the cursor this frame."""
    control_hand: str | None = None
    """'LEFT'/'RIGHT' label of the hand driving the cursor."""
    raw: NormalizedPoint | None = None
    """Pre-filter anchor position (ABSOLUTE: region-mapped; RELATIVE: hand pos)."""
    position: VirtualScreenPoint | None = None
    """Final cursor position (ABSOLUTE: filtered; RELATIVE: accumulated)."""
    velocity: float = 0.0
    """Control-hand anchor speed in normalized units/sec."""
    delta: float = 0.0
    """Emitted cursor step this frame (normalized units)."""
    frozen: bool = False
    """Cursor parked because FIST freeze is active."""
    dt: float = 0.0
    """Frame delta time actually consumed by the pipeline."""
    region: tuple[float, float, float, float] = (0.2, 0.8, 0.15, 0.85)
    """Active camera / comfort region (x_min, x_max, y_min, y_max)."""
    # Phase 3.1 additions
    tracking_mode: str = "ABSOLUTE"
    anchor_mode: str = "PALM_CENTER"
    hand_dx: float = 0.0
    hand_dy: float = 0.0
    gain: float = 1.0
    cursor_dx: float = 0.0
    cursor_dy: float = 0.0
    comfort_warning: bool = False
    # Phase 3.2 additions
    movement_state: str = "STATIC"
    suppress_reason: str = ""
    base_scale: float = 1.0
    dead_zone_active: bool = False
    clutch_state: str = "RELEASED"
    outlier_rejected: bool = False
    outlier_count: int = 0
    flip_guard_count: int = 0
    hand_switch_count: int = 0
    last_switch_reason: str = ""
    speed_p50: float = 0.0
    speed_p90: float = 0.0
    speed_max: float = 0.0


def pinch_marker_state(action: Action) -> str:
    """Map an Action to the virtual-cursor marker appearance name.

    NONE/PINCH_RELEASE -> normal marker; PINCH_START/PINCH_HOLD -> pressed.
    Kept separate from rendering so the visual state is unit-testable.
    """
    if action in (Action.PINCH_START, Action.PINCH_HOLD):
        return "PRESSED"
    if action == Action.PINCH_RELEASE:
        return "RELEASED"
    return "NORMAL"


@dataclass
class ClickTarget:
    """One square hit-target of the Phase 3 click precision panel."""

    name: str
    cx: float
    cy: float
    size: float
    selected: bool = field(default=False)

    def contains(self, p: VirtualScreenPoint | None) -> bool:
        if p is None:
            return False
        return (
            abs(p.x - self.cx) <= self.size / 2
            and abs(p.y - self.cy) <= self.size / 2
        )


def default_click_targets() -> list[ClickTarget]:
    """Five precision targets: CENTER + four corners (unit virtual screen)."""
    s = 0.08
    return [
        ClickTarget("CENTER", 0.50, 0.50, s),
        ClickTarget("TOP LEFT", 0.08, 0.08, s),
        ClickTarget("TOP RIGHT", 0.92, 0.08, s),
        ClickTarget("BOTTOM LEFT", 0.08, 0.92, s),
        ClickTarget("BOTTOM RIGHT", 0.92, 0.92, s),
    ]


class TargetPanel:
    """Visual-only click precision panel.

    PINCH_START over a target selects it (visual feedback only, no OS
    event); PINCH_RELEASE clears the selection.  PINCH_HOLD keeps it.
    """

    def __init__(self, targets: list[ClickTarget] | None = None) -> None:
        self.targets = targets if targets is not None else default_click_targets()

    def update(self, cursor: VirtualScreenPoint | None, action: Action) -> None:
        if action == Action.PINCH_START:
            hit = next(
                (t for t in self.targets if t.contains(cursor)),
                None,
            )
            for t in self.targets:
                t.selected = t is hit
        elif action == Action.PINCH_RELEASE:
            for t in self.targets:
                t.selected = False

    def selected_name(self) -> str | None:
        for t in self.targets:
            if t.selected:
                return t.name
        return None


@dataclass
class DragTarget:
    """Draggable demo rectangle in unit virtual-screen coordinates."""

    x: float
    y: float
    w: float
    h: float
    grabbed: bool = False

    def contains(self, p: VirtualScreenPoint | None) -> bool:
        if p is None:
            return False
        return self.x <= p.x <= self.x + self.w and self.y <= p.y <= self.y + self.h


class VirtualDragDemo:
    """Fully local drag demo: PINCH to grab, HOLD to move, RELEASE to drop.

    Pure virtual state inside the HoloControl window.  It never touches the
    real macOS cursor or any other application.
    """

    def __init__(
        self,
        surface_w: float = 1.0,
        surface_h: float = 1.0,
        x: float = 0.42,
        y: float = 0.42,
        w: float = 0.16,
        h: float = 0.16,
    ) -> None:
        self.surface_w = surface_w
        self.surface_h = surface_h
        self.target = DragTarget(x, y, w, h)
        self._grab_offset = (0.0, 0.0)

    def update(self, cursor: VirtualScreenPoint | None, action: Action) -> None:
        if action == Action.PINCH_START:
            if cursor is not None and self.target.contains(cursor):
                self.target.grabbed = True
                self._grab_offset = (cursor.x - self.target.x, cursor.y - self.target.y)
            else:
                self.target.grabbed = False
        elif action == Action.PINCH_HOLD:
            if cursor is not None and self.target.grabbed:
                max_x = self.surface_w - self.target.w
                max_y = self.surface_h - self.target.h
                self.target.x = min(max_x, max(0.0, cursor.x - self._grab_offset[0]))
                self.target.y = min(max_y, max(0.0, cursor.y - self._grab_offset[1]))
        elif action == Action.PINCH_RELEASE:
            self.target.grabbed = False

    def force_release(self) -> None:
        """Fail-safe drop used on hand loss or explicit abort.

        Unconditional: ends the drag regardless of the current action/pose
        (spec: only PINCH_RELEASE or an explicit safety condition such as
        hand loss may end a drag).
        """
        self.target.grabbed = False
        self._grab_offset = (0.0, 0.0)
