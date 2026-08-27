"""3D-aware landmark geometry for gesture detection.

Phase 2.4: 2D evidence for POINT/FIST veto.

Key additions:
- _compute_2d_point_evidence(): image-space evidence that index is extended
  relative to other fingers, independent of 3D curl angles.
- _compute_fist_veto(): when 2D strongly contradicts 3D FIST, set veto flag.
- 2D evidence uses fingertip-to-palm distances normalized by palm scale.
"""

from __future__ import annotations

import math

from holocontrol import config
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
    Point3D,
)

from holocontrol.gestures.types import HandFeatures

HAND_SCALE_MIN = 1e-3

_FINGERS = {
    "index": (INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP),
    "middle": (MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP),
    "ring": (RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_DIP, RING_FINGER_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

_FINGER_TIPS = {
    "index": INDEX_FINGER_TIP,
    "middle": MIDDLE_FINGER_TIP,
    "ring": RING_FINGER_TIP,
    "pinky": PINKY_TIP,
}

_FINGER_MCPS = {
    "index": INDEX_FINGER_MCP,
    "middle": MIDDLE_FINGER_MCP,
    "ring": RING_FINGER_MCP,
    "pinky": PINKY_MCP,
}

_FIST_WEIGHTS = {"index": 0.2, "middle": 0.2, "ring": 0.3, "pinky": 0.3}


# ------------------------------------------------------------------ #
# Primitives
# ------------------------------------------------------------------ #


def dist(a: Point3D, b: Point3D) -> float:
    """2D Euclidean distance (image-plane)."""
    return math.hypot(a.x - b.x, a.y - b.y)


def dist3(a: Point3D, b: Point3D) -> float:
    """3D Euclidean distance (world coordinates)."""
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _angle_deg(a: Point3D, vertex: Point3D, c: Point3D) -> float:
    """Angle at *vertex* formed by rays vertex->a and vertex->c.

    Returns degrees in [0, 180].  A straight line yields ~180.
    """
    ux, uy, uz = a.x - vertex.x, a.y - vertex.y, a.z - vertex.z
    vx, vy, vz = c.x - vertex.x, c.y - vertex.y, c.z - vertex.z
    dot = ux * vx + uy * vy + uz * vz
    mag = math.sqrt((ux * ux + uy * uy + uz * uz) * (vx * vx + vy * vy + vz * vz))
    if mag < 1e-12:
        return 180.0
    cos_a = max(-1.0, min(1.0, dot / mag))
    return math.degrees(math.acos(cos_a))


def _pip_angle(pts: tuple[Point3D, ...], mcp: int, pip: int, dip: int) -> float:
    """PIP joint angle in degrees (180 = straight, lower = curled)."""
    return _angle_deg(pts[mcp], pts[pip], pts[dip])


def _curl_from_pip(angle: float) -> float:
    """Map PIP angle to [0, 1] curl score.

    Linear mapping: 180 deg -> 0.0 (extended), 90 deg -> 1.0 (curled).
    Clamped to [0, 1].
    """
    return max(0.0, min(1.0, 1.0 - (angle - 90.0) / 90.0))


def _is_extended(angle: float) -> bool:
    """Binary extension flag from PIP angle."""
    return angle >= config.PIP_EXTENDED_THRESHOLD


def _sigmoid(x: float, k: float = 10.0, x0: float = 0.0) -> float:
    """Clamped sigmoid: ~0 for x << x0, ~1 for x >> x0."""
    z = k * (x - x0)
    z = max(-10.0, min(10.0, z))
    return 1.0 / (1.0 + math.exp(-z))


# ------------------------------------------------------------------ #
# Scale
# ------------------------------------------------------------------ #


def hand_scale(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None = None,
) -> float:
    """Reference palm size: wrist to middle-finger MCP."""
    if world_pts is not None:
        return dist3(world_pts[WRIST], world_pts[MIDDLE_FINGER_MCP])
    return dist(image_pts[WRIST], image_pts[MIDDLE_FINGER_MCP])


# ------------------------------------------------------------------ #
# 2D image-space evidence (independent of 3D curl angles)
# ------------------------------------------------------------------ #


def _palm_center(pts: tuple[Point3D, ...]) -> Point3D:
    """Approximate palm center from wrist and middle MCP (2D)."""
    w = pts[WRIST]
    m = pts[MIDDLE_FINGER_MCP]
    return Point3D((w.x + m.x) / 2.0, (w.y + m.y) / 2.0, 0.0)


def _compute_2d_point_evidence(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """Compute 2D image-space evidence for POINT vs FIST.

    Returns (point_2d, fist_2d) in [0, 1].

    point_2d: how much the 2D image suggests index is extended.
      - index tip far from palm center relative to other tips
      - index tip above index MCP (lower y in image = higher on screen)
      - other tips close to palm (curled toward palm)

    fist_2d: how much the 2D image suggests all fingers are curled.
      - all tips close to palm center
      - no finger tip far from its MCP
    """
    scale = hand_scale(image_pts)
    if scale < HAND_SCALE_MIN:
        return 0.0, 0.0

    palm = _palm_center(image_pts)

    # Distances from each fingertip to palm center, normalized by scale.
    tip_dists = {}
    for name, tip_idx in _FINGER_TIPS.items():
        d = dist(image_pts[tip_idx], palm) / scale
        tip_dists[name] = d

    # Distances from each fingertip to its own MCP, normalized by scale.
    tip_mcp_dists = {}
    for name in _FINGER_TIPS:
        tip_idx = _FINGER_TIPS[name]
        mcp_idx = _FINGER_MCPS[name]
        d = dist(image_pts[tip_idx], image_pts[mcp_idx]) / scale
        tip_mcp_dists[name] = d

    # ---- POINT 2D evidence ----
    # Index tip should be far from palm, other tips close to palm.
    index_palm_dist = tip_dists["index"]
    others_palm_avg = (tip_dists["middle"] + tip_dists["ring"] + tip_dists["pinky"]) / 3.0

    # Relative: index farther than others from palm.
    if others_palm_avg > 1e-6:
        relative_ratio = index_palm_dist / others_palm_avg
    else:
        relative_ratio = 1.0

    # Absolute: index should be at least somewhat far from palm.
    absolute_score = min(1.0, index_palm_dist / 0.8)

    # Index should be extended relative to its MCP.
    index_ext_score = min(1.0, tip_mcp_dists["index"] / 0.6)

    # Others should be close to palm (curled).
    others_curled = 1.0 - min(1.0, others_palm_avg / 0.6)

    point_2d = (
        min(1.0, max(0.0, (relative_ratio - 1.0) / 1.0)) * 0.3
        + absolute_score * 0.2
        + index_ext_score * 0.2
        + others_curled * 0.3
    )

    # ---- FIST 2D evidence ----
    # All tips should be close to palm center.
    all_dists = [tip_dists[n] for n in ("index", "middle", "ring", "pinky")]
    avg_palm_dist = sum(all_dists) / 4.0
    max_palm_dist = max(all_dists)

    # All tips should be close to palm.
    close_score = 1.0 - min(1.0, avg_palm_dist / 0.5)

    # No finger should be far from palm.
    no_far = 1.0 if max_palm_dist < 0.6 else 0.0

    # All tips should be close to their MCPs (curled).
    avg_mcp_dist = sum(tip_mcp_dists[n] for n in _FINGER_TIPS) / 4.0
    curled_mcp = 1.0 - min(1.0, avg_mcp_dist / 0.4)

    fist_2d = close_score * 0.4 + no_far * 0.3 + curled_mcp * 0.3

    return min(1.0, max(0.0, point_2d)), min(1.0, max(0.0, fist_2d))


def _compute_3d_evidence(
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """Compute 3D evidence for POINT vs FIST from world landmarks.

    Returns (point_3d, fist_3d) in [0, 1].
    Uses the same logic as 2D but on world coordinates.
    """
    if world_pts is None:
        return 0.0, 0.0

    scale = hand_scale(None, world_pts)
    if scale < HAND_SCALE_MIN:
        return 0.0, 0.0

    palm = Point3D(
        (world_pts[WRIST].x + world_pts[MIDDLE_FINGER_MCP].x) / 2.0,
        (world_pts[WRIST].y + world_pts[MIDDLE_FINGER_MCP].y) / 2.0,
        (world_pts[WRIST].z + world_pts[MIDDLE_FINGER_MCP].z) / 2.0,
    )

    tip_dists = {}
    for name, tip_idx in _FINGER_TIPS.items():
        d = dist3(world_pts[tip_idx], palm) / scale
        tip_dists[name] = d

    tip_mcp_dists = {}
    for name in _FINGER_TIPS:
        d = dist3(world_pts[_FINGER_TIPS[name]], world_pts[_FINGER_MCPS[name]]) / scale
        tip_mcp_dists[name] = d

    # POINT 3D
    index_palm_dist = tip_dists["index"]
    others_palm_avg = (tip_dists["middle"] + tip_dists["ring"] + tip_dists["pinky"]) / 3.0
    if others_palm_avg > 1e-6:
        relative_ratio = index_palm_dist / others_palm_avg
    else:
        relative_ratio = 1.0
    absolute_score = min(1.0, index_palm_dist / 0.8)
    index_ext_score = min(1.0, tip_mcp_dists["index"] / 0.6)
    others_curled = 1.0 - min(1.0, others_palm_avg / 0.6)
    point_3d = (
        min(1.0, max(0.0, (relative_ratio - 1.0) / 1.0)) * 0.3
        + absolute_score * 0.2
        + index_ext_score * 0.2
        + others_curled * 0.3
    )

    # FIST 3D
    all_dists = [tip_dists[n] for n in ("index", "middle", "ring", "pinky")]
    avg_palm_dist = sum(all_dists) / 4.0
    max_palm_dist = max(all_dists)
    close_score = 1.0 - min(1.0, avg_palm_dist / 0.5)
    no_far = 1.0 if max_palm_dist < 0.6 else 0.0
    avg_mcp_dist = sum(tip_mcp_dists[n] for n in _FINGER_TIPS) / 4.0
    curled_mcp = 1.0 - min(1.0, avg_mcp_dist / 0.4)
    fist_3d = close_score * 0.4 + no_far * 0.3 + curled_mcp * 0.3

    return min(1.0, max(0.0, point_3d)), min(1.0, max(0.0, fist_3d))


def _compute_fist_veto(
    point_2d: float,
    fist_2d: float,
    point_3d: float,
    fist_3d: float,
    fist_score: float,
) -> bool:
    """Determine if FIST score should be vetoed due to 2D/3D conflict.

    Veto when:
      - 2D strongly suggests POINT (point_2d > 0.5)
      - 3D claims FIST (fist_3d > 0.5 or fist_score > 0.5)
      - 2D and 3D disagree (fist_2d < 0.3 while fist_3d > 0.5)
    """
    if point_2d > 0.5 and fist_score > 0.5:
        return True
    if fist_2d < 0.3 and fist_3d > 0.5:
        return True
    return False


# ------------------------------------------------------------------ #
# Hybrid pinch ratios (2D primary, 3D corroboration)
# ------------------------------------------------------------------ #


def _compute_pinch_ratios(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
    tip_a: int,
    tip_b: int,
) -> tuple[float | None, float | None, float | None]:
    """Return (hybrid_ratio, ratio_2d, ratio_3d) for two fingertips."""
    img_scale = hand_scale(image_pts)
    r2d = None
    if img_scale >= HAND_SCALE_MIN:
        r2d = dist(image_pts[tip_a], image_pts[tip_b]) / img_scale

    r3d = None
    if world_pts is not None:
        w_scale = hand_scale(image_pts, world_pts)
        if w_scale >= HAND_SCALE_MIN:
            r3d = dist3(world_pts[tip_a], world_pts[tip_b]) / w_scale

    hybrid = r2d if r2d is not None else r3d
    return hybrid, r2d, r3d


# ------------------------------------------------------------------ #
# 2D-primary contact scores for action detector
# ------------------------------------------------------------------ #


def _compute_pinch_contact_2d(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """2D-primary contact score for pinch action detection.

    Returns (contact_2d, support_3d):
      - contact_2d: [0, 1] where 0=touching, 1=far apart (image-plane).
      - support_3d: 1.0 if 3D also agrees close, 0.0 otherwise.
    """
    scale = hand_scale(image_pts)
    if scale < HAND_SCALE_MIN:
        return 1.0, 0.0

    r2d = dist(image_pts[THUMB_TIP], image_pts[INDEX_FINGER_TIP]) / scale
    contact_2d = min(1.0, max(0.0, r2d))

    support_3d = 0.0
    if world_pts is not None:
        w_scale = hand_scale(image_pts, world_pts)
        if w_scale >= HAND_SCALE_MIN:
            r3d = dist3(world_pts[THUMB_TIP], world_pts[INDEX_FINGER_TIP]) / w_scale
            if r3d < config.PINCH_CONTACT_ENTER_2D:
                support_3d = 1.0

    return contact_2d, support_3d


def _compute_local_tip_gap(image_pts: tuple[Point3D, ...]) -> float:
    """Local fingertip gap, normalized by mean distal phalanx length.

    tip_gap_local =
        dist2(thumb_tip, index_tip)
        / mean(dist2(index_DIP, index_TIP), dist2(thumb_IP, thumb_TIP))

    When the tips genuinely touch, the tip-tip gap is a small fraction of
    the distal phalanx length.  This is a more contact-specific signal than
    the global hand-scale-normalized ratio, especially when the hand moves
    toward/away from the camera (distal phalanx shrinks with ~the same
    perspective as the gap).

    Returns +inf when the local scale denominator is degenerate (returns a
    large sentinel so it can never be mistaken for contact).
    """
    gap = dist(image_pts[THUMB_TIP], image_pts[INDEX_FINGER_TIP])
    index_phalanx = dist(image_pts[INDEX_FINGER_DIP], image_pts[INDEX_FINGER_TIP])
    thumb_phalanx = dist(image_pts[THUMB_IP], image_pts[THUMB_TIP])
    local_scale = (index_phalanx + thumb_phalanx) / 2.0
    if local_scale < HAND_SCALE_MIN:
        return float("inf")
    return gap / local_scale


# ------------------------------------------------------------------ #
# Contact distances (normalized, [0,1]) -- 2D primary
# ------------------------------------------------------------------ #


def _compute_contact_distances(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
    scale: float,
) -> tuple[float, float, float, float]:
    """Return thumb-to-fingertip distances normalized by hand scale."""
    if scale < HAND_SCALE_MIN:
        return 1.0, 1.0, 1.0, 1.0

    thumb = image_pts[THUMB_TIP]
    result = []
    for name in ("index", "middle", "ring", "pinky"):
        tip_idx = _FINGER_TIPS[name]
        d = dist(thumb, image_pts[tip_idx]) / scale
        result.append(min(1.0, max(0.0, d)))
    return result[0], result[1], result[2], result[3]


def thumb_nearest_finger(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None = None,
) -> str:
    """Which non-thumb fingertip is closest to thumb tip (always 2D)."""
    thumb = image_pts[THUMB_TIP]
    best_name, best_d = "index", dist(thumb, image_pts[INDEX_FINGER_TIP])
    for name, tip_idx in (
        ("middle", MIDDLE_FINGER_TIP),
        ("ring", RING_FINGER_TIP),
        ("pinky", PINKY_TIP),
    ):
        d = dist(thumb, image_pts[tip_idx])
        if d < best_d:
            best_name, best_d = name, d
    return best_name


def nearest_finger_name(
    thumb_index_dist: float,
    thumb_middle_dist: float,
    thumb_ring_dist: float,
    thumb_pinky_dist: float,
) -> str | None:
    """Which finger is nearest the thumb from pre-computed contact distances."""
    dists = {
        "index": thumb_index_dist,
        "middle": thumb_middle_dist,
        "ring": thumb_ring_dist,
        "pinky": thumb_pinky_dist,
    }
    best_name = min(dists, key=dists.get)  # type: ignore[arg-type]
    if dists[best_name] > config.CLOSE_FINGER_RATIO:
        return None
    return best_name


# ------------------------------------------------------------------ #
# Standalone pinch ratio functions (backward compat)
# ------------------------------------------------------------------ #


def pinch_ratio(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None = None,
) -> float | None:
    """Thumb tip <-> index tip distance, normalized by hand scale (2D primary)."""
    hybrid, _, _ = _compute_pinch_ratios(image_pts, world_pts, THUMB_TIP, INDEX_FINGER_TIP)
    return hybrid


def middle_pinch_ratio(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None = None,
) -> float | None:
    """Thumb tip <-> middle tip distance, normalized by hand scale (2D primary)."""
    hybrid, _, _ = _compute_pinch_ratios(image_pts, world_pts, THUMB_TIP, MIDDLE_FINGER_TIP)
    return hybrid


# ------------------------------------------------------------------ #
# Finger curl scores (3D when available, else 2D)
# ------------------------------------------------------------------ #


def _finger_curl(
    pts: tuple[Point3D, ...], mcp: int, pip: int, dip: int, tip: int
) -> tuple[float, bool]:
    """Return (curl_score, is_extended) for one non-thumb finger."""
    angle = _pip_angle(pts, mcp, pip, dip)
    return _curl_from_pip(angle), _is_extended(angle)


def _thumb_extension_ratio(pts: tuple[Point3D, ...], *, use_3d: bool = False) -> float:
    """Thumb extension: ratio of tip-to-wrist vs IP-to-wrist distance."""
    d_fn = dist3 if use_3d else dist
    d_tip = d_fn(pts[THUMB_TIP], pts[WRIST])
    d_ip = d_fn(pts[THUMB_IP], pts[WRIST])
    if d_ip < 1e-12:
        return 1.0
    return d_tip / d_ip


# ------------------------------------------------------------------ #
# Per-gesture score functions
# ------------------------------------------------------------------ #


def _score_point(
    index_curl: float,
    middle_curl: float,
    ring_curl: float,
    pinky_curl: float,
    index_ext: bool,
) -> float:
    """POINT score: index extended + others curled, relative advantage."""
    if not index_ext:
        return 0.0
    others_avg = (middle_curl + ring_curl + pinky_curl) / 3.0
    advantage = others_avg - index_curl
    relative_score = max(0.0, min(1.0, advantage))
    index_ext_score = 1.0 - index_curl
    others_curled = min(middle_curl, ring_curl, pinky_curl)
    return relative_score * 0.4 + index_ext_score * 0.3 + others_curled * 0.3


def _score_fist(
    index_curl: float,
    middle_curl: float,
    ring_curl: float,
    pinky_curl: float,
    avg_finger_curl: float,
    index_ext: bool,
    middle_ext: bool,
) -> float:
    """FIST score: all four fingers curled, high average curl."""
    curled_count = sum(1 for c in (index_curl, middle_curl, ring_curl, pinky_curl) if c > 0.5)
    if curled_count < 3:
        return 0.0
    if index_ext or middle_ext:
        return 0.0
    curl_score = min(1.0, avg_finger_curl * 1.3)
    full_bonus = 0.2 if curled_count == 4 else 0.0
    return min(1.0, curl_score + full_bonus)


def _score_two_finger(
    index_ext: bool,
    middle_ext: bool,
    ring_ext: bool,
    pinky_ext: bool,
    index_curl: float,
    middle_curl: float,
    ring_curl: float,
    pinky_curl: float,
) -> float:
    """TWO_FINGER: index+middle extended, ring+pinky curled."""
    if not (index_ext and middle_ext):
        return 0.0
    if ring_ext or pinky_ext:
        return 0.0
    curled_evidence = (ring_curl + pinky_curl) / 2.0
    return min(1.0, 0.5 + curled_evidence * 0.5)


def _score_open_palm(
    index_ext: bool,
    middle_ext: bool,
    ring_ext: bool,
    pinky_ext: bool,
    index_curl: float,
    middle_curl: float,
    ring_curl: float,
    pinky_curl: float,
) -> float:
    """OPEN_PALM: all four fingers extended."""
    if not (index_ext and middle_ext and ring_ext and pinky_ext):
        return 0.0
    ext_evidence = (index_curl + middle_curl + ring_curl + pinky_curl) / 4.0
    return min(1.0, 0.5 + (1.0 - ext_evidence) * 0.5)


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #


def compute_features(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None = None,
) -> HandFeatures:
    """Extract all Phase 2.4 geometric features from one hand's landmarks.

    Phase 2.4: adds 2D/3D evidence scores and fist veto flag.
    """
    pts = world_pts if world_pts is not None else image_pts

    curls: dict[str, float] = {}
    exts: dict[str, bool] = {}
    for name, (mcp, pip, dip, tip) in _FINGERS.items():
        curl, ext = _finger_curl(pts, mcp, pip, dip, tip)
        curls[name] = curl
        exts[name] = ext

    avg_curl = sum(curls[n] * _FIST_WEIGHTS[n] for n in _FINGERS)
    use_3d = world_pts is not None
    thumb_ext_ratio = _thumb_extension_ratio(pts, use_3d=use_3d)

    is_fist = not any(exts.values())

    # Hybrid pinch ratios (2D primary).
    pinch_hybrid, pinch_2d, pinch_3d = _compute_pinch_ratios(
        image_pts, world_pts, THUMB_TIP, INDEX_FINGER_TIP,
    )
    mpinch_hybrid, mpinch_2d, mpinch_3d = _compute_pinch_ratios(
        image_pts, world_pts, THUMB_TIP, MIDDLE_FINGER_TIP,
    )

    # 2D-primary contact for action detector.
    pinch_contact_2d, pinch_support_3d = _compute_pinch_contact_2d(image_pts, world_pts)

    # Phase 2.5: local fingertip gap (normalized by distal phalanx length).
    local_tip_gap = _compute_local_tip_gap(image_pts)

    # Contact distances (2D primary for reliability).
    scale = hand_scale(image_pts, world_pts)
    c_idx, c_mid, c_rng, c_pnk = _compute_contact_distances(
        image_pts, world_pts, scale,
    )

    # Per-gesture scores (pose only).
    s_point = _score_point(curls["index"], curls["middle"], curls["ring"], curls["pinky"], exts["index"])
    s_fist = _score_fist(curls["index"], curls["middle"], curls["ring"], curls["pinky"], avg_curl, exts["index"], exts["middle"])
    s_two = _score_two_finger(exts["index"], exts["middle"], exts["ring"], exts["pinky"], curls["index"], curls["middle"], curls["ring"], curls["pinky"])
    s_palm = _score_open_palm(exts["index"], exts["middle"], exts["ring"], exts["pinky"], curls["index"], curls["middle"], curls["ring"], curls["pinky"])

    # Phase 2.4: 2D/3D evidence and veto.
    point_2d, fist_2d = _compute_2d_point_evidence(image_pts, world_pts)
    point_3d, fist_3d = _compute_3d_evidence(world_pts)
    veto = _compute_fist_veto(point_2d, fist_2d, point_3d, fist_3d, s_fist)

    return HandFeatures(
        index_extended=exts["index"],
        middle_extended=exts["middle"],
        ring_extended=exts["ring"],
        pinky_extended=exts["pinky"],
        pinch_ratio=pinch_hybrid,
        middle_pinch_ratio=mpinch_hybrid,
        pinch_2d=pinch_2d,
        pinch_3d=pinch_3d,
        middle_pinch_2d=mpinch_2d,
        middle_pinch_3d=mpinch_3d,
        thumb_index_dist=c_idx,
        thumb_middle_dist=c_mid,
        thumb_ring_dist=c_rng,
        thumb_pinky_dist=c_pnk,
        index_curl=curls["index"],
        middle_curl=curls["middle"],
        ring_curl=curls["ring"],
        pinky_curl=curls["pinky"],
        avg_finger_curl=avg_curl,
        thumb_extended=thumb_ext_ratio >= config.THUMB_EXTENDED_RATIO,
        fist=is_fist,
        point_score=s_point,
        fist_score=s_fist,
        pinch_score=0.0,
        middle_pinch_score=0.0,
        two_finger_score=s_two,
        open_palm_score=s_palm,
        pinch_contact_2d=pinch_contact_2d,
        pinch_support_3d=pinch_support_3d,
        point_2d_evidence=point_2d,
        point_3d_evidence=point_3d,
        fist_2d_evidence=fist_2d,
        fist_3d_evidence=fist_3d,
        fist_veto=veto,
        thumb_index_local_gap=local_tip_gap,
    )


# ------------------------------------------------------------------ #
# Legacy API (image-space only, for backward compat with old tests)
# ------------------------------------------------------------------ #


def finger_extended(
    points: tuple[Point3D, ...], mcp: int, pip: int, tip: int
) -> bool:
    """Legacy 2D finger extension test (tip vs pip distance to wrist)."""
    return dist(points[tip], points[WRIST]) > dist(points[pip], points[WRIST])
