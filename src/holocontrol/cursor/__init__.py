"""HoloControl Phase 3 virtual cursor package.

Platform-independent, MediaPipe/OpenCV-free, unit-testable cursor layer.
Consumes landmark data and gesture readings; emits a virtual cursor that
lives strictly inside the HoloControl debug window (no OS input).
"""

from holocontrol.cursor.anchor import (
    all_anchors,
    get_anchor,
    index_mcp_anchor,
    index_mcp_hybrid_anchor,
    palm_center,
)
from holocontrol.cursor.calibration import (
    CURSOR_CALIB_STAGES,
    MotionCalibrationResult,
    MotionStageCollector,
    MotionStageStats,
    calibrate_cursor_motion,
    recommend_accel,
    recommend_dead_zone,
)
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.filters import DeadZone, OneEuroFilter
from holocontrol.cursor.mapping import ActiveRegionMapping
from holocontrol.cursor.motion import MotionShaper
from holocontrol.cursor.types import (
    AnchorMode,
    ClickTarget,
    CursorMode,
    CursorSnapshot,
    DragTarget,
    MovementState,
    NormalizedPoint,
    TargetPanel,
    TrackingMode,
    VirtualDragDemo,
    VirtualScreenPoint,
    default_click_targets,
    percentile,
    pinch_marker_state,
)

__all__ = [
    "CURSOR_CALIB_STAGES",
    "ActiveRegionMapping",
    "AnchorMode",
    "ClickTarget",
    "CursorController",
    "CursorMode",
    "CursorSnapshot",
    "DeadZone",
    "DragTarget",
    "MotionCalibrationResult",
    "MotionShaper",
    "MotionStageCollector",
    "MotionStageStats",
    "MovementState",
    "NormalizedPoint",
    "OneEuroFilter",
    "TargetPanel",
    "TrackingMode",
    "VirtualDragDemo",
    "VirtualScreenPoint",
    "all_anchors",
    "calibrate_cursor_motion",
    "default_click_targets",
    "get_anchor",
    "index_mcp_anchor",
    "index_mcp_hybrid_anchor",
    "palm_center",
    "percentile",
    "pinch_marker_state",
    "recommend_accel",
    "recommend_dead_zone",
]
