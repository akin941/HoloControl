"""Synthetic hand landmark builder.

Constructs plausible 21-landmark hands with controllable finger extension,
exact thumb-tip distances, and optional 3D world landmarks with rotation.

Originally test-only (``tests/hand_factory.py``); moved into the package
(T24) because ``holocontrol.scenario`` -- production code, not a test --
needs to generate hands from a scripted description.  Production code
cannot import from ``tests/``, so ``tests/hand_factory.py`` now re-exports
everything from here, keeping every existing ``from tests.hand_factory
import ...`` in the test suite working unchanged.

Phase 2.1: supports producing both image-space and world-space landmarks
for the same hand pose, enabling rotation-invariant testing.
"""

from __future__ import annotations

import math
from typing import Literal

from holocontrol.vision.landmarks import (
    INDEX_FINGER_DIP,
    INDEX_FINGER_MCP,
    INDEX_FINGER_PIP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_DIP,
    MIDDLE_FINGER_MCP,
    MIDDLE_FINGER_PIP,
    MIDDLE_FINGER_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_FINGER_DIP,
    RING_FINGER_MCP,
    RING_FINGER_PIP,
    RING_FINGER_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    Hand,
    Point3D,
)

# Default image-space positions.
WRIST_POS = Point3D(0.5, 0.90, 0.0)
MIDDLE_MCP_POS = Point3D(0.48, 0.50, 0.0)
EXPECTED_SCALE = math.hypot(MIDDLE_MCP_POS.x - WRIST_POS.x, MIDDLE_MCP_POS.y - WRIST_POS.y)

_THUMB_REST = {
    THUMB_CMC: Point3D(0.40, 0.78, 0.0),
    THUMB_MCP: Point3D(0.36, 0.70, 0.0),
    THUMB_IP: Point3D(0.35, 0.62, 0.0),
}

_FINGER_MCPS = {
    "index": Point3D(0.42, 0.54, 0.0),
    "middle": Point3D(0.48, 0.50, 0.0),
    "ring": Point3D(0.55, 0.53, 0.0),
    "pinky": Point3D(0.62, 0.56, 0.0),
}


class FingerStates:
    def __init__(
        self,
        index: bool = True,
        middle: bool = True,
        ring: bool = True,
        pinky: bool = True,
    ) -> None:
        self.index = index
        self.middle = middle
        self.ring = ring
        self.pinky = pinky


def _finger_joints(mcp: Point3D, extended: bool) -> tuple[Point3D, Point3D, Point3D]:
    """Return (pip, dip, tip). Extended fingers are nearly straight (180°);
    folded fingers bend ~90° at the PIP joint so that 3D angle detection
    works correctly in tests."""
    x, y = mcp.x, mcp.y
    if extended:
        # Straight: PIP, DIP, TIP all along the finger axis (~180° at PIP).
        pip = Point3D(x, y - 0.025, 0.0)
        dip = Point3D(x, y - 0.050, 0.0)
        tip = Point3D(x + 0.005, y - 0.075, 0.0)
    else:
        # Curled: PIP extends along finger axis, then DIP and TIP bend ~90°
        # toward the palm (+Y = back toward wrist, +Z = inward).
        pip = Point3D(x, y - 0.025, 0.0)
        dip = Point3D(x, y - 0.020, 0.025)
        tip = Point3D(x + 0.005, y + 0.005, 0.030)
    return pip, dip, tip


def make_points(
    fingers: FingerStates | None = None,
    *,
    thumb_anchor: Literal["index", "middle"] | None = "index",
    thumb_gap: float = 0.6,
) -> tuple[Point3D, ...]:
    """Build 21 image-space landmarks. `thumb_gap` is the exact horizontal
    distance from the anchor fingertip to the thumb tip, in hand-scale
    units, so the corresponding pinch ratio equals `thumb_gap` exactly."""
    f = fingers or FingerStates()

    pts: dict[int, Point3D] = {WRIST: WRIST_POS}
    for name, ext in (
        ("index", f.index),
        ("middle", f.middle),
        ("ring", f.ring),
        ("pinky", f.pinky),
    ):
        base = {
            "index": (INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP),
            "middle": (MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP),
            "ring": (RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_DIP, RING_FINGER_TIP),
            "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
        }[name]
        mcp_pos = _FINGER_MCPS[name]
        pip, dip, tip = _finger_joints(mcp_pos, ext)
        pts[base[0]] = mcp_pos
        pts[base[1]] = pip
        pts[base[2]] = dip
        pts[base[3]] = tip

    for idx, pos in _THUMB_REST.items():
        pts[idx] = pos

    if thumb_anchor == "index":
        anchor_idx, anchor_ext = INDEX_FINGER_TIP, f.index
    elif thumb_anchor == "middle":
        anchor_idx, anchor_ext = MIDDLE_FINGER_TIP, f.middle
    else:
        anchor_idx = None

    if anchor_idx is not None:
        anchor = pts[anchor_idx]
        mcp_name = "index" if anchor_idx == INDEX_FINGER_TIP else "middle"
        if not anchor_ext:
            virtual = Point3D(anchor.x, _FINGER_MCPS[mcp_name].y - 0.17, 0.0)
            pts[THUMB_TIP] = Point3D(virtual.x + thumb_gap * EXPECTED_SCALE, virtual.y, 0.0)
        else:
            pts[THUMB_TIP] = Point3D(anchor.x + thumb_gap * EXPECTED_SCALE, anchor.y, 0.0)
    else:
        pts[THUMB_TIP] = Point3D(0.34, 0.58, 0.0)

    return tuple(pts[i] for i in range(21))


# ------------------------------------------------------------------ #
# 3D world landmarks
# ------------------------------------------------------------------ #

# Default world-space positions (meters, relative to wrist).
# These form a canonical "open palm facing camera" pose.
_WORLD_WRIST = Point3D(0.0, 0.0, 0.0)
_WORLD_MCP = {
    "index": Point3D(-0.03, -0.06, 0.0),
    "middle": Point3D(0.0, -0.06, 0.0),
    "ring": Point3D(0.03, -0.06, 0.0),
    "pinky": Point3D(0.06, -0.05, 0.0),
}
_WORLD_FINGER_LEN = 0.065  # approx MCP-to-TIP length in meters
_WORLD_THUMB_CMC = Point3D(-0.05, -0.02, 0.0)
_WORLD_THUMB_LEN = 0.055


def _rotate_x(p: Point3D, deg: float) -> Point3D:
    """Rotate around X axis (pitch: tilting toward/away from camera)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return Point3D(p.x, p.y * c - p.z * s, p.y * s + p.z * c)


def _rotate_y(p: Point3D, deg: float) -> Point3D:
    """Rotate around Y axis (yaw: turning left/right)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return Point3D(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)


def _rotate_z(p: Point3D, deg: float) -> Point3D:
    """Rotate around Z axis (roll: tilting sideways)."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return Point3D(p.x * c - p.y * s, p.x * s + p.y * c, p.z)


def _rotate(p: Point3D, rx: float, ry: float, rz: float) -> Point3D:
    """Apply X, Y, Z rotations in order."""
    p = _rotate_x(p, rx)
    p = _rotate_y(p, ry)
    p = _rotate_z(p, rz)
    return p


def make_world_landmarks(
    fingers: FingerStates | None = None,
    *,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[Point3D, ...]:
    """Build 21 world-space landmarks (meters, wrist-centered).

    All joints are first assembled in canonical (unrotated) space so that
    intrinsic joint angles are correct, then the entire hand is rotated as
    a rigid body.  This guarantees rotation-invariant PIP angles.
    """
    f = fingers or FingerStates()
    rx, ry, rz = rotation

    # -- build canonical hand --
    canon: dict[int, Point3D] = {WRIST: _WORLD_WRIST}

    for name, ext, mcp_idx, pip_idx, dip_idx, tip_idx in (
        ("index", f.index, INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP),
        ("middle", f.middle, MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP),
        ("ring", f.ring, RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_DIP, RING_FINGER_TIP),
        ("pinky", f.pinky, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    ):
        mcp = _WORLD_MCP[name]
        canon[mcp_idx] = mcp
        if ext:
            canon[pip_idx] = Point3D(mcp.x, mcp.y - _WORLD_FINGER_LEN * 0.35, mcp.z)
            canon[dip_idx] = Point3D(mcp.x, mcp.y - _WORLD_FINGER_LEN * 0.65, mcp.z)
            canon[tip_idx] = Point3D(mcp.x, mcp.y - _WORLD_FINGER_LEN, mcp.z)
        else:
            canon[pip_idx] = Point3D(mcp.x, mcp.y - _WORLD_FINGER_LEN * 0.35, mcp.z)
            canon[dip_idx] = Point3D(mcp.x + 0.005, mcp.y - _WORLD_FINGER_LEN * 0.2, 0.02)
            canon[tip_idx] = Point3D(mcp.x + 0.01, mcp.y - _WORLD_FINGER_LEN * 0.05, 0.03)

    # Thumb: simpler 3-joint chain.
    cmc = _WORLD_THUMB_CMC
    canon[THUMB_CMC] = cmc
    t_mcp = Point3D(cmc.x - 0.01, cmc.y - _WORLD_THUMB_LEN * 0.4, cmc.z)
    canon[THUMB_MCP] = t_mcp
    canon[THUMB_IP] = Point3D(t_mcp.x - 0.01, t_mcp.y - _WORLD_THUMB_LEN * 0.7, t_mcp.z)
    canon[THUMB_TIP] = Point3D(t_mcp.x - 0.01, t_mcp.y - _WORLD_THUMB_LEN, t_mcp.z)

    # -- rotate as rigid body --
    rotated = {idx: _rotate(pt, rx, ry, rz) for idx, pt in canon.items()}
    return tuple(rotated[i] for i in range(21))


def make_hand(
    fingers: FingerStates | None = None,
    *,
    handedness: str = "RIGHT",
    score: float = 0.95,
    thumb_anchor: Literal["index", "middle"] | None = "index",
    thumb_gap: float = 0.6,
    world_rotation: tuple[float, float, float] | None = None,
) -> Hand:
    """Build a complete Hand with both image and optional world landmarks."""
    world_pts = None
    if world_rotation is not None:
        world_pts = make_world_landmarks(fingers, rotation=world_rotation)
    return Hand(
        points=make_points(fingers, thumb_anchor=thumb_anchor, thumb_gap=thumb_gap),
        handedness=handedness,
        score=score,
        world_landmarks=world_pts,
    )
