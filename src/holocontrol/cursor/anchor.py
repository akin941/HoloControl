"""Cursor anchor selection: palm center, index MCP, and hybrid.

Rationale (Phase 3.1 re-evaluation):

    PALM_CENTER       -- centroid of wrist + 4 MCPs; lowest jitter, pinch-
                         invariant, exists in every pose. Phase 3 default.
    INDEX_MCP         -- single index finger base; intuitive pointing axis,
                         but asymmetric and orbits wrist during yaw.
    INDEX_MCP_HYBRID  -- **Phase 3.1 default**. Blend of index MCP (dominant),
                         middle MCP (lateral stability), and a small wrist
                         contribution (anchors the hand's global translation).
                         Weighting keeps the anchor near the index base
                         (natural pointing direction) while dampening wrist
                         jitter and yaw bias. Pinch moves only fingertip/
                         DIP, so MCPs barely shift -> no click-time jump.
    INDEX_TIP         -- intentionally NOT default (pinch moves the tip
                         substantially). Kept only for debug comparison if
                         needed.

All anchors are computed in normalized image space; the preview pipeline
mirrors the points upstream, so x ∈ [0,1], y ∈ [0,1].
"""

from __future__ import annotations

import math

from holocontrol.cursor.types import NormalizedPoint, clamp01
from holocontrol.vision.landmarks import (
    INDEX_FINGER_MCP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_MCP,
    PINKY_MCP,
    RING_FINGER_MCP,
    WRIST,
)

_PALM_INDICES = (
    WRIST,
    INDEX_FINGER_MCP,
    MIDDLE_FINGER_MCP,
    RING_FINGER_MCP,
    PINKY_MCP,
)
_MIN_ANCHOR_POINTS = 3

# Hybrid anchor weights (sum to 1.0 when all three landmarks are finite).
HYBRID_W_INDEX = 0.55
HYBRID_W_MIDDLE = 0.30
HYBRID_W_WRIST = 0.15


def palm_center(points) -> NormalizedPoint | None:
    """Centroid of wrist + 4 MCP landmarks."""
    xs: list[float] = []
    ys: list[float] = []
    for idx in _PALM_INDICES:
        if idx >= len(points):
            continue
        p = points[idx]
        if not all(math.isfinite(v) for v in (p.x, p.y)):
            continue
        xs.append(p.x)
        ys.append(p.y)
    if len(xs) < _MIN_ANCHOR_POINTS:
        return None
    return NormalizedPoint(
        clamp01(sum(xs) / len(xs)),
        clamp01(sum(ys) / len(ys)),
    )


def index_mcp_anchor(points) -> NormalizedPoint | None:
    """Single index MCP landmark."""
    if len(points) <= INDEX_FINGER_MCP:
        return None
    p = points[INDEX_FINGER_MCP]
    if not all(math.isfinite(v) for v in (p.x, p.y)):
        return None
    return NormalizedPoint(clamp01(p.x), clamp01(p.y))


def index_mcp_hybrid_anchor(points) -> NormalizedPoint | None:
    """Weighted blend: index MCP + middle MCP + small wrist."""
    candidates: list[tuple[int, float]] = [
        (INDEX_FINGER_MCP, HYBRID_W_INDEX),
        (MIDDLE_FINGER_MCP, HYBRID_W_MIDDLE),
        (WRIST, HYBRID_W_WRIST),
    ]
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    for idx, w in candidates:
        if idx >= len(points):
            continue
        p = points[idx]
        if not all(math.isfinite(v) for v in (p.x, p.y)):
            continue
        xs.append(p.x)
        ys.append(p.y)
        ws.append(w)
    if not xs:
        return None
    total = sum(ws)
    # Renormalize so missing landmarks don't shift the blend toward 0.
    ws = [w / total for w in ws]
    x = sum(xi * wi for xi, wi in zip(xs, ws, strict=True))
    y = sum(yi * wi for yi, wi in zip(ys, ws, strict=True))
    return NormalizedPoint(clamp01(x), clamp01(y))


def index_tip_anchor(points) -> NormalizedPoint | None:
    """Index fingertip (debug/comparison only; NOT default)."""
    if len(points) <= INDEX_FINGER_TIP:
        return None
    p = points[INDEX_FINGER_TIP]
    if not all(math.isfinite(v) for v in (p.x, p.y)):
        return None
    return NormalizedPoint(clamp01(p.x), clamp01(p.y))


def get_anchor(points, mode: str) -> NormalizedPoint | None:
    """Dispatch to the anchor selected by CURSOR_ANCHOR_MODE."""
    m = mode.upper()
    if m == "PALM_CENTER":
        return palm_center(points)
    if m == "INDEX_MCP":
        return index_mcp_anchor(points)
    if m == "INDEX_MCP_HYBRID":
        return index_mcp_hybrid_anchor(points)
    if m == "INDEX_TIP":
        return index_tip_anchor(points)
    raise ValueError(f"unknown anchor mode: {mode!r}")


def all_anchors(points) -> dict[str, NormalizedPoint | None]:
    """All anchors for debug visualization."""
    return {
        "PALM_CENTER": palm_center(points),
        "INDEX_MCP": index_mcp_anchor(points),
        "HYBRID": index_mcp_hybrid_anchor(points),
    }
