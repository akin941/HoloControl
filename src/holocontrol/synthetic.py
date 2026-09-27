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


# ------------------------------------------------------------------ #
# Physically consistent 3D hands (drag reliability)
# ------------------------------------------------------------------ #
# ``make_hand`` builds image landmarks that are flat and independent of the
# world landmarks, which cannot show what tilting a hand does to the 2D
# contact ratio. ``make_hand_3d`` builds ONE rigid 3D hand in metres, rotates
# it, and derives both the world landmarks and an orthographic image
# projection from it, so the 2D and 3D readings agree the way a camera's do.
# Used by docs/analysis/DRAG_RELIABILITY.md's tilt experiment and its tests.

Shape3D = Literal["pinch", "open_pinch", "fist"]


def _chain(start: Point3D, steps: tuple[tuple[float, float, float], ...]) -> list[Point3D]:
    pts = [start]
    p = start
    for dx, dy, dz in steps:
        p = Point3D(p.x + dx, p.y + dy, p.z + dz)
        pts.append(p)
    return pts


def _canonical_3d(shape: Shape3D) -> dict[int, Point3D]:
    pts: dict[int, Point3D] = {WRIST: Point3D(0.0, 0.0, 0.0)}
    if shape == "fist":
        for base, mx, my in ((INDEX_FINGER_MCP, -0.025, -0.085), (MIDDLE_FINGER_MCP, 0.0, -0.088),
                             (RING_FINGER_MCP, 0.022, -0.083), (PINKY_MCP, 0.040, -0.072)):
            pts[base] = Point3D(mx, my, 0.0)
            pts[base + 1] = Point3D(mx, my - 0.030, -0.015)
            pts[base + 2] = Point3D(mx, my - 0.022, -0.038)
            pts[base + 3] = Point3D(mx, my - 0.004, -0.040)
        pts[THUMB_CMC] = Point3D(-0.030, -0.025, -0.005)
        pts[THUMB_MCP] = Point3D(-0.042, -0.050, -0.020)
        pts[THUMB_IP] = Point3D(-0.030, -0.075, -0.040)
        pts[THUMB_TIP] = Point3D(-0.008, -0.092, -0.048)
        return pts
    # Pinch "O": index bent toward the thumb, the other fingers curled.
    fingers = (
        (INDEX_FINGER_MCP, Point3D(-0.025, -0.085, 0.0),
         ((0.0, -0.035, -0.010), (0.004, -0.018, -0.014), (0.006, -0.010, -0.016))),
        (MIDDLE_FINGER_MCP, Point3D(0.0, -0.088, 0.0),
         ((0.0, -0.030, -0.018), (0.0, -0.005, -0.022), (0.0, 0.010, -0.015))),
        (RING_FINGER_MCP, Point3D(0.022, -0.083, 0.0),
         ((0.0, -0.027, -0.017), (0.0, -0.004, -0.020), (0.0, 0.009, -0.014))),
        (PINKY_MCP, Point3D(0.040, -0.072, 0.0),
         ((0.0, -0.022, -0.014), (0.0, -0.003, -0.016), (0.0, 0.008, -0.011))),
    )
    for base, mcp, steps in fingers:
        for k, p in enumerate(_chain(mcp, steps)):
            pts[base + k] = p
    gap = 0.012 if shape == "pinch" else 0.045
    itip = pts[INDEX_FINGER_TIP]
    tip = Point3D(itip.x - gap, itip.y + 0.004, itip.z)
    pts[THUMB_CMC] = Point3D(-0.030, -0.025, -0.005)
    pts[THUMB_MCP] = Point3D(-0.045, -0.045, -0.012)
    pts[THUMB_IP] = Point3D(
        (pts[THUMB_MCP].x + tip.x) / 2 - 0.006, (pts[THUMB_MCP].y + tip.y) / 2,
        (pts[THUMB_MCP].z + tip.z) / 2,
    )
    pts[THUMB_TIP] = tip
    return pts


def make_hand_3d(
    shape: Shape3D,
    *,
    pitch: float = 0.0,
    yaw: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    handedness: str = "RIGHT",
    score: float = 0.95,
) -> Hand:
    """One rigid 3D hand, rotated, with a matching orthographic projection.

    ``shape`` is "pinch" (fingertips touching, ~1.2 cm apart centre to
    centre), "open_pinch" (the same hand with the thumb ~4.5 cm away) or
    "fist". ``pitch``/``yaw`` are degrees; ``offset`` moves the hand in
    normalized image coordinates.
    """
    canon = _canonical_3d(shape)
    world = {i: _rotate(p, pitch, yaw, 0.0) for i, p in canon.items()}
    ox, oy = offset
    image = {i: Point3D(0.5 + ox + p.x * 2.5, 0.6 + oy + p.y * 2.5, p.z * 2.5) for i, p in world.items()}
    return Hand(
        points=tuple(image[i] for i in range(21)),
        handedness=handedness,
        score=score,
        world_landmarks=tuple(world[i] for i in range(21)),
    )


# ------------------------------------------------------------------ #
# Anatomical posed hands (pose-classifier robustness)
# ------------------------------------------------------------------ #
# A kinematic hand: every finger is a chain of three segments with real
# proportions (cm), flexed at MCP / PIP / DIP by given angles toward the palm
# side. The whole hand is then rotated and seen through a pinhole camera, so
# the image landmarks show real perspective foreshortening, and the world
# landmarks are exact (or deliberately perturbed to model MediaPipe's depth
# estimate, which is the least certain axis). See
# docs/analysis/POSE_CLASSIFIER.md.

# (MCP x, MCP y) in cm from the wrist, palm in the XY plane, fingers along -Y;
# segment lengths proximal / middle / distal phalanx in cm.
_ANAT_FINGERS: dict[str, tuple[tuple[float, float], tuple[float, float, float]]] = {
    "index": ((-2.6, -8.6), (3.9, 2.2, 1.6)),
    "middle": ((-0.6, -9.0), (4.4, 2.6, 1.7)),
    "ring": ((1.3, -8.6), (4.1, 2.5, 1.7)),
    "pinky": ((3.0, -7.8), (3.2, 1.8, 1.6)),
}
_ANAT_BASE = {"index": INDEX_FINGER_MCP, "middle": MIDDLE_FINGER_MCP,
              "ring": RING_FINGER_MCP, "pinky": PINKY_MCP}
# Degrees of flexion (MCP, PIP, DIP) per finger for the named poses. A
# finger's flexion is the bend AWAY from straight: 0 = fully straight.
FLEX_STRAIGHT = (0.0, 0.0, 0.0)
FLEX_CURLED = (80.0, 100.0, 60.0)


def _finger_chain_3d(
    mcp: tuple[float, float], lengths: tuple[float, float, float],
    flex: tuple[float, float, float], spread_deg: float,
) -> list[Point3D]:
    """MCP, PIP, DIP, TIP in cm. Flexion bends toward -Z (the palm side,
    which faces the camera at rotation 0); spread rotates in the palm plane."""
    pts = [Point3D(mcp[0], mcp[1], 0.0)]
    heading = 0.0
    x, y, z = mcp[0], mcp[1], 0.0
    sp = math.radians(spread_deg)
    for length, bend in zip(lengths, flex, strict=True):
        heading += math.radians(bend)
        # direction: along -Y rotated by spread in XY, tilted toward -Z by heading
        dy = -math.cos(heading) * math.cos(sp)
        dx = math.cos(heading) * math.sin(sp)
        dz = -math.sin(heading)
        x, y, z = x + dx * length, y + dy * length, z + dz * length
        pts.append(Point3D(x, y, z))
    return pts


def make_posed_hand(
    flex: dict[str, tuple[float, float, float]],
    *,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    thumb: Literal["out", "folded"] = "out",
    spread: float = 8.0,
    depth_scale: float = 1.0,
    distance_cm: float = 50.0,
    handedness: str = "RIGHT",
) -> Hand:
    """A kinematic hand posed by per-finger (MCP, PIP, DIP) flexion angles.

    ``pitch``/``yaw``/``roll`` rotate the whole hand (degrees) about the
    wrist. ``depth_scale`` < 1 compresses the WORLD landmarks' camera-axis
    component, modelling a landmark model that underestimates depth; the image
    landmarks are unaffected. ``distance_cm`` is the wrist-to-camera distance.
    """
    canon: dict[int, Point3D] = {WRIST: Point3D(0.0, 0.0, 0.0)}
    spreads = {"index": -spread, "middle": 0.0, "ring": spread * 0.7, "pinky": spread * 1.5}
    for name, (mcp, lengths) in _ANAT_FINGERS.items():
        chain = _finger_chain_3d(mcp, lengths, flex.get(name, FLEX_STRAIGHT), spreads[name])
        base = _ANAT_BASE[name]
        for k, p in enumerate(chain):
            canon[base + k] = p
    if thumb == "out":
        canon[THUMB_CMC] = Point3D(-2.2, -2.2, -0.3)
        canon[THUMB_MCP] = Point3D(-4.2, -3.8, -0.6)
        canon[THUMB_IP] = Point3D(-5.8, -5.4, -0.8)
        canon[THUMB_TIP] = Point3D(-7.0, -6.8, -0.9)
    else:  # folded across the palm, over the curled middle phalanges
        canon[THUMB_CMC] = Point3D(-2.2, -2.2, -0.5)
        canon[THUMB_MCP] = Point3D(-3.4, -4.4, -1.8)
        canon[THUMB_IP] = Point3D(-2.2, -6.2, -3.0)
        canon[THUMB_TIP] = Point3D(-0.4, -7.2, -3.4)

    world_cm = {i: _rotate(p, pitch, yaw, roll) for i, p in canon.items()}
    focal = 0.9  # normalized image units per (cm / cm): hand ~ 0.18 of frame at 50 cm
    image = {
        i: Point3D(
            0.5 + focal * p.x / (distance_cm + p.z),
            0.75 + focal * p.y / (distance_cm + p.z),
            focal * p.z / distance_cm,
        )
        for i, p in world_cm.items()
    }
    world = {i: Point3D(p.x / 100.0, p.y / 100.0, p.z * depth_scale / 100.0) for i, p in world_cm.items()}
    return Hand(
        points=tuple(image[i] for i in range(21)),
        handedness=handedness,
        score=0.95,
        world_landmarks=tuple(world[i] for i in range(21)),
    )
