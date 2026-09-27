"""3D-aware landmark geometry for gesture detection.

Phase 2.4: 2D evidence for POINT/FIST veto.
Phase 2.7: multi-evidence POINT2D / FIST2D and margin-gated FIST veto.

Key additions:
- _compute_2d_point_evidence(): image-space evidence that index is extended.
  POINT2D now requires *multiple independent* index signals (A: index own
  projected extension, B: index leading others, C: others folded to their
  own MCPs, D: index MCP->PIP->DIP->TIP chain consistency) and a hard
  A-and-D gate, so a real FIST (whose index is merely the longest curled
  finger) can never accumulate strong POINT evidence.
- FIST2D now also rewards uniform tightness (all four tips folded toward
  their own MCPs) and penalizes index-lead.
- _compute_fist_veto(): margin-gated.  FIST is suppressed only when POINT2D
  is strong AND exceeds FIST2D by FIST_VETO_MIN_POINT_ADVANTAGE; the reason
  and margin are returned for the debug overlay.
- 2D evidence uses per-finger tip-to-own-MCP projected distances normalized
  by palm scale, rather than raw tip-to-palm-center offsets.
"""

from __future__ import annotations

import bisect
import math

from holocontrol import config
from holocontrol.gestures.types import HandFeatures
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
    THUMB_IP,
    THUMB_TIP,
    WRIST,
    Point3D,
)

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


def _cos_similarity_2d(
    u: tuple[float, float], v: tuple[float, float]
) -> float:
    """Cosine of the angle between two 2D vectors, in [-1, 1].

    ~1.0 for collinear/forward, ~0 for perpendicular, negative when the
    second segment folds back toward the palm.
    """
    mag = math.hypot(u[0], u[1]) * math.hypot(v[0], v[1])
    if mag < 1e-12:
        return 0.0
    cos = (u[0] * v[0] + u[1] * v[1]) / mag
    return max(-1.0, min(1.0, cos))


def _seg_2d(a: Point3D, b: Point3D) -> tuple[float, float]:
    return (b.x - a.x, b.y - a.y)


def _chain_extension_2d(
    image_pts: tuple[Point3D, ...], name: str, scale: float
) -> float:
    """Projected chain consistency + length for one finger, in [0, 1].

    Rewards an image-space finger whose MCP->PIP->DIP->TIP segments stay
    consecutively collinear (forward) and whose tip is far from its MCP.
    A curled finger whose DIP->TIP segment folds back scores ~0 even if
    its tip lands far in scale units.
    """
    mcp_idx, pip_idx, dip_idx, tip_idx = _FINGERS[name]
    mcp = image_pts[mcp_idx]
    pip = image_pts[pip_idx]
    dip = image_pts[dip_idx]
    tip = image_pts[tip_idx]
    v0 = _seg_2d(mcp, pip)
    v1 = _seg_2d(pip, dip)
    v2 = _seg_2d(dip, tip)
    straight = (
        max(0.0, _cos_similarity_2d(v0, v1))
        * max(0.0, _cos_similarity_2d(v1, v2))
    )
    length = dist(mcp, tip) / scale
    return straight * min(1.0, length / config.POINT2D_CHAIN_DENOM)


def _compute_2d_point_evidence(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """Compute 2D image-space evidence for POINT vs FIST.

    Returns (point_2d, fist_2d) in [0, 1].

    point_2d requires MULTIPLE independent signals before it can be strong:
      A: index own projected extension (tip far from its own MCP)
      B: index extension clearly leading middle/ring/pinky
      C: other fingers folded toward their own MCPs (genuine curl)
      D: index MCP->PIP->DIP->TIP chain consistent with a straight POINT

    A and D act as a hard gate: without them the composite is damped so a
    merely long-but-curled index cannot accumulate POINT evidence.

    fist_2d rewards uniform tightness:
      - all tips close to the palm center
      - all tip-to-own-MCP distances small (low projected extension)
      - all finger chains folded/bent (not extended)
      - index NOT leading others
    """
    scale = hand_scale(image_pts)
    if scale < HAND_SCALE_MIN:
        return 0.0, 0.0

    palm = _palm_center(image_pts)

    # Distances from each fingertip to its own MCP, normalized by scale.
    tip_mcp_dists = {}
    tip_palm_dists = {}
    for name in _FINGER_TIPS:
        tip_idx = _FINGER_TIPS[name]
        tip_mcp_dists[name] = dist(image_pts[tip_idx], image_pts[_FINGER_MCPS[name]]) / scale
        tip_palm_dists[name] = dist(image_pts[tip_idx], palm) / scale

    others_ext_avg = (tip_mcp_dists["middle"] + tip_mcp_dists["ring"] + tip_mcp_dists["pinky"]) / 3.0
    index_lead = tip_mcp_dists["index"] - others_ext_avg

    # ---- POINT 2D evidence ----
    # A) index own projected extension
    a_index_ext = min(1.0, tip_mcp_dists["index"] / config.POINT2D_INDEX_EXT_DENOM)
    # D) index chain straight + long
    d_index_chain = _chain_extension_2d(image_pts, "index", scale)
    # B) index clearly more extended than the other three
    b_index_lead = min(1.0, max(0.0, index_lead / config.POINT2D_INDEX_LEAD_DENOM))
    # C) others really folded onto their own MCPs
    c_others_folded = 1.0 - min(1.0, others_ext_avg / config.POINT2D_OTHERS_FOLD_DENOM)

    point_2d = (
        a_index_ext * 0.30
        + b_index_lead * 0.25
        + c_others_folded * 0.20
        + d_index_chain * 0.25
    )

    # Gate: a genuinely pointing index must satisfy BOTH its own extension
    # and chain consistency.  A curled-but-longest index (real FIST) fails
    # the gate and its POINT evidence is damped far below the veto threshold.
    if (a_index_ext < config.POINT2D_MIN_INDEX_EXT
            or d_index_chain < config.POINT2D_MIN_CHAIN_EXT):
        point_2d *= config.POINT2D_GATE_DAMP

    # Projection-reliability gate: when the finger axis is foreshortened
    # relative to the palm width (hand end-on to the camera), normalized
    # tip-to-MCP distances inflate and the image cannot judge extension.
    # Damp POINT2D so an end-on FIST is never vetoed by a degenerate view.
    palm_width = dist(image_pts[INDEX_FINGER_MCP], image_pts[PINKY_MCP])
    if palm_width > HAND_SCALE_MIN and scale / palm_width < config.POINT2D_MIN_FINGER_AXIS_RATIO:
        point_2d *= config.POINT2D_GATE_DAMP

    # ---- FIST 2D evidence ----
    all_names = ("index", "middle", "ring", "pinky")
    avg_ext = sum(tip_mcp_dists[n] for n in all_names) / 4.0
    avg_chain = sum(_chain_extension_2d(image_pts, n, scale) for n in all_names) / 4.0
    avg_palm_dist = sum(tip_palm_dists[n] for n in all_names) / 4.0

    close_palm = 1.0 - min(1.0, avg_palm_dist / 0.5)
    low_ext = 1.0 - min(1.0, avg_ext / 0.4)
    folded = 1.0 - min(1.0, avg_chain / 0.4)
    index_not_lead = 1.0 - min(1.0, max(0.0, index_lead / config.POINT2D_INDEX_LEAD_DENOM))

    fist_2d = (
        close_palm * 0.2
        + low_ext * 0.3
        + folded * 0.3
        + index_not_lead * 0.2
    )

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

    scale = hand_scale(None, world_pts)  # type: ignore[arg-type]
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
) -> tuple[bool, str, float]:
    """Margin-gated FIST suppression decision.

    FIST is suppressed only when the 2D image shows a genuinely pointing
    index (composite point_2d strong) AND that index evidence clearly
    exceeds the FIST 2D evidence by at least FIST_VETO_MIN_POINT_ADVANTAGE.
    A weak or moderate POINT2D reading -- or one that does not dominate
    FIST2D -- can never veto a real FIST.

    Returns (suppress, reason, margin):
      - suppress: True only when both gates are satisfied
      - reason:   "POINT_ADVANTAGE" when suppressed; "POINT2D_STRONG" when
                  the composite is above threshold but the advantage margin
                  is insufficient; else "NONE"
      - margin:   point_2d - fist_2d (for the debug overlay)
    """
    margin = point_2d - fist_2d
    if point_2d < config.FIST_VETO_POINT_2D_THRESHOLD:
        return False, "NONE", margin
    if margin >= config.FIST_VETO_MIN_POINT_ADVANTAGE:
        return True, "POINT_ADVANTAGE", margin
    return False, "POINT2D_STRONG", margin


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


def _compute_middle_pinch_contact_2d(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """Thumb<->middle 2D-primary contact score (T19), mirroring
    ``_compute_pinch_contact_2d`` for the right-click channel.

    Returns (contact_2d, support_3d): contact_2d is [0, 1] where 0=touching,
    1=far apart (image-plane); support_3d is 1.0 if 3D also agrees close.
    """
    scale = hand_scale(image_pts)
    if scale < HAND_SCALE_MIN:
        return 1.0, 0.0

    r2d = dist(image_pts[THUMB_TIP], image_pts[MIDDLE_FINGER_TIP]) / scale
    contact_2d = min(1.0, max(0.0, r2d))

    support_3d = 0.0
    if world_pts is not None:
        w_scale = hand_scale(image_pts, world_pts)
        if w_scale >= HAND_SCALE_MIN:
            r3d = dist3(world_pts[THUMB_TIP], world_pts[MIDDLE_FINGER_TIP]) / w_scale
            if r3d < config.PINCH_CONTACT_ENTER_2D:
                support_3d = 1.0

    return contact_2d, support_3d


def _compute_ring_pinch_contact_2d(
    image_pts: tuple[Point3D, ...],
    world_pts: tuple[Point3D, ...] | None,
) -> tuple[float, float]:
    """Thumb<->ring 2D-primary contact score (T20), mirroring
    ``_compute_pinch_contact_2d`` / ``_compute_middle_pinch_contact_2d`` for
    the scroll-mode channel.

    Returns (contact_2d, support_3d): contact_2d is [0, 1] where 0=touching,
    1=far apart (image-plane); support_3d is 1.0 if 3D also agrees close.
    """
    scale = hand_scale(image_pts)
    if scale < HAND_SCALE_MIN:
        return 1.0, 0.0

    r2d = dist(image_pts[THUMB_TIP], image_pts[RING_FINGER_TIP]) / scale
    contact_2d = min(1.0, max(0.0, r2d))

    support_3d = 0.0
    if world_pts is not None:
        w_scale = hand_scale(image_pts, world_pts)
        if w_scale >= HAND_SCALE_MIN:
            r3d = dist3(world_pts[THUMB_TIP], world_pts[RING_FINGER_TIP]) / w_scale
            if r3d < config.PINCH_CONTACT_ENTER_2D:
                support_3d = 1.0

    return contact_2d, support_3d


def _compute_world_pinch_3d(
    world_pts: tuple[Point3D, ...] | None,
    finger_tip: int,
    finger_mcp: int,
) -> tuple[float | None, float | None]:
    """Tilt-invariant (contact_3d, reach_3d) for one thumb<->finger channel.

    Both are world-space distances divided by the world wrist-to-middle-MCP
    length, so rotating the hand relative to the camera changes neither --
    unlike the 2D contact ratio, whose palm-length denominator foreshortens
    as the palm pitches (docs/analysis/DRAG_RELIABILITY.md).
    """
    if world_pts is None:
        return None, None
    palm = dist3(world_pts[WRIST], world_pts[MIDDLE_FINGER_MCP])
    if palm < HAND_SCALE_MIN:
        return None, None
    contact = dist3(world_pts[THUMB_TIP], world_pts[finger_tip]) / palm
    reach = dist3(world_pts[finger_tip], world_pts[finger_mcp]) / palm
    return contact, reach


def _compute_local_tip_gap_for(
    image_pts: tuple[Point3D, ...], other_tip: int, other_dip: int
) -> float:
    """Local fingertip gap between the thumb and one other fingertip,
    normalized by the mean distal phalanx length of the two fingers.

    tip_gap_local =
        dist2(thumb_tip, other_tip)
        / mean(dist2(other_DIP, other_TIP), dist2(thumb_IP, thumb_TIP))

    When the tips genuinely touch, the tip-tip gap is a small fraction of
    the distal phalanx length.  This is a more contact-specific signal than
    the global hand-scale-normalized ratio, especially when the hand moves
    toward/away from the camera (distal phalanx shrinks with ~the same
    perspective as the gap).

    Returns +inf when the local scale denominator is degenerate (returns a
    large sentinel so it can never be mistaken for contact).
    """
    gap = dist(image_pts[THUMB_TIP], image_pts[other_tip])
    other_phalanx = dist(image_pts[other_dip], image_pts[other_tip])
    thumb_phalanx = dist(image_pts[THUMB_IP], image_pts[THUMB_TIP])
    local_scale = (other_phalanx + thumb_phalanx) / 2.0
    if local_scale < HAND_SCALE_MIN:
        return float("inf")
    return gap / local_scale


def _compute_local_tip_gap(image_pts: tuple[Point3D, ...]) -> float:
    """Thumb<->index local fingertip gap.  See ``_compute_local_tip_gap_for``."""
    return _compute_local_tip_gap_for(image_pts, INDEX_FINGER_TIP, INDEX_FINGER_DIP)


def _compute_middle_local_tip_gap(image_pts: tuple[Point3D, ...]) -> float:
    """Thumb<->middle local fingertip gap (T19), computed exactly like the
    index one but normalized by the middle finger's own distal phalanx --
    the middle finger is longer than the index, so reusing the index scale
    would misjudge contact."""
    return _compute_local_tip_gap_for(image_pts, MIDDLE_FINGER_TIP, MIDDLE_FINGER_DIP)


def _compute_ring_local_tip_gap(image_pts: tuple[Point3D, ...]) -> float:
    """Thumb<->ring local fingertip gap (T20), for the scroll-mode channel."""
    return _compute_local_tip_gap_for(image_pts, RING_FINGER_TIP, RING_FINGER_DIP)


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


def _straightness_table() -> tuple[list[float], list[float]]:
    """(straightness, PIP flexion degrees) pairs for an anatomical finger.

    Straightness = |TIP - MCP| / (|PIP - MCP| + |DIP - PIP| + |TIP - DIP|):
    1.0 for a straight finger, lower as it curls. The finger is modelled with
    typical phalanx proportions (proximal : middle : distal = 3.9 : 2.2 : 1.6,
    an index finger) and the natural DIP-follows-PIP coupling (DIP flexion ~
    0.6 x PIP flexion), so a straightness value maps back to the PIP flexion
    that would produce it. Finger-to-finger differences are <= 0.03 in
    straightness (docs/analysis/POSE_CLASSIFIER.md).
    """
    lengths = (3.9, 2.2, 1.6)
    pairs = []
    for tenth in range(0, 1801):
        flex = tenth / 10.0
        x = y = 0.0
        heading = 0.0
        for length, bend in zip(lengths, (0.0, flex, flex * 0.6), strict=True):
            heading += math.radians(bend)
            x += math.cos(heading) * length
            y += math.sin(heading) * length
        pairs.append((math.hypot(x, y) / sum(lengths), flex))
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]


_STRAIGHTNESS, _STRAIGHTNESS_FLEX = _straightness_table()


def _equivalent_pip_angle(
    pts: tuple[Point3D, ...], mcp: int, pip: int, dip: int, tip: int
) -> float:
    """PIP angle equivalent to the whole finger's straightness.

    The single-joint PIP angle is measured from one ~2 cm segment pair, so a
    few millimetres of landmark noise swing it by 8-14 degrees and bias it
    downward -- across the 145 degree "extended" line a relaxed open finger
    sits near. Straightness uses the whole chain (MCP to TIP). On a clean
    finger with natural DIP coupling it reproduces the PIP angle, so every
    existing threshold keeps its meaning; it is just far less noise-sensitive.
    """
    chain = dist3(pts[mcp], pts[pip]) + dist3(pts[pip], pts[dip]) + dist3(pts[dip], pts[tip])
    if chain < 1e-12:
        return 180.0
    s = dist3(pts[mcp], pts[tip]) / chain
    i = bisect.bisect_left(_STRAIGHTNESS, s)
    i = min(len(_STRAIGHTNESS) - 1, i)
    return 180.0 - _STRAIGHTNESS_FLEX[i]


def _finger_curl(
    pts: tuple[Point3D, ...], mcp: int, pip: int, dip: int, tip: int
) -> tuple[float, bool]:
    """Return (curl_score, is_extended) for one non-thumb finger."""
    angle = _equivalent_pip_angle(pts, mcp, pip, dip, tip)
    return _curl_from_pip(angle), _is_extended(angle)


def _is_curled(curl: float) -> bool:
    """Finger genuinely folded: PIP (equivalent) angle at or below
    config.PIP_CURLED_THRESHOLD. Between that and PIP_EXTENDED_THRESHOLD a
    finger is "relaxed" -- neither extended nor folded."""
    return curl >= _curl_from_pip(config.PIP_CURLED_THRESHOLD) - 1e-9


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
    """POINT score: index extended + others curled, relative advantage.

    The other three must be genuinely curled, not merely "not extended": a
    relaxed ring or pinky in an open hand is not a folded finger, and
    treating it as one made open palms read as POINT.
    """
    if not index_ext:
        return 0.0
    if not (_is_curled(middle_curl) and _is_curled(ring_curl) and _is_curled(pinky_curl)):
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
    if (
        not _is_curled(index_curl)
        and _is_curled(middle_curl)
        and _is_curled(ring_curl)
        and _is_curled(pinky_curl)
    ):
        # A half-bent index over three genuinely folded fingers is a bent
        # POINT, not a fist. A fist the landmark model under-reads has ALL
        # fingers similarly half-bent and stays a fist, so the disengage
        # gesture is exactly as reachable as before.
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
    """OPEN_PALM: all four fingers extended.

    Deliberately strict: OPEN_PALM is the engage gesture, so a hand with ring
    and pinky half folded (a lazy V) must never pass it. A relaxed open hand
    that misses this reads UNKNOWN -- the safe failure -- not POINT.
    """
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
    middle_pinch_contact_2d, middle_pinch_support_3d = _compute_middle_pinch_contact_2d(
        image_pts, world_pts,
    )
    ring_pinch_contact_2d, ring_pinch_support_3d = _compute_ring_pinch_contact_2d(
        image_pts, world_pts,
    )

    # Phase 2.5: local fingertip gap (normalized by distal phalanx length).
    local_tip_gap = _compute_local_tip_gap(image_pts)
    # T19: thumb<->middle local gap, for the right-click channel.
    middle_local_tip_gap = _compute_middle_local_tip_gap(image_pts)
    # T20: thumb<->ring local gap, for the scroll-mode channel.
    ring_local_tip_gap = _compute_ring_local_tip_gap(image_pts)

    index_contact_3d, index_reach_3d = _compute_world_pinch_3d(
        world_pts, INDEX_FINGER_TIP, INDEX_FINGER_MCP
    )
    middle_contact_3d, middle_reach_3d = _compute_world_pinch_3d(
        world_pts, MIDDLE_FINGER_TIP, MIDDLE_FINGER_MCP
    )
    ring_contact_3d, ring_reach_3d = _compute_world_pinch_3d(
        world_pts, RING_FINGER_TIP, RING_FINGER_MCP
    )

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

    # Phase 2.4/2.7: 2D/3D evidence and margin-gated veto.
    point_2d, fist_2d = _compute_2d_point_evidence(image_pts, world_pts)
    point_3d, fist_3d = _compute_3d_evidence(world_pts)
    veto, veto_reason, veto_margin = _compute_fist_veto(point_2d, fist_2d, point_3d, fist_3d)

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
        middle_pinch_contact_2d=middle_pinch_contact_2d,
        middle_pinch_support_3d=middle_pinch_support_3d,
        ring_pinch_contact_2d=ring_pinch_contact_2d,
        ring_pinch_support_3d=ring_pinch_support_3d,
        point_2d_evidence=point_2d,
        point_3d_evidence=point_3d,
        fist_2d_evidence=fist_2d,
        fist_3d_evidence=fist_3d,
        fist_veto=veto,
        fist_veto_reason=veto_reason,
        fist_veto_margin=veto_margin,
        thumb_index_local_gap=local_tip_gap,
        thumb_middle_local_gap=middle_local_tip_gap,
        thumb_ring_local_gap=ring_local_tip_gap,
        pinch_contact_3d=index_contact_3d,
        index_reach_3d=index_reach_3d,
        middle_pinch_contact_3d=middle_contact_3d,
        middle_reach_3d=middle_reach_3d,
        ring_pinch_contact_3d=ring_contact_3d,
        ring_reach_3d=ring_reach_3d,
    )


# ------------------------------------------------------------------ #
# Legacy API (image-space only, for backward compat with old tests)
# ------------------------------------------------------------------ #


def finger_extended(
    points: tuple[Point3D, ...], mcp: int, pip: int, tip: int
) -> bool:
    """Legacy 2D finger extension test (tip vs pip distance to wrist)."""
    return dist(points[tip], points[WRIST]) > dist(points[pip], points[WRIST])
