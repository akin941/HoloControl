"""Hand landmark data types and pure coordinate helpers.

Operates on plain tuples/lists so gesture logic in later phases never needs
to import MediaPipe or OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

# MediaPipe hand landmark indices (21 points, fixed model output order).
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_FINGER_MCP = 5
INDEX_FINGER_PIP = 6
INDEX_FINGER_DIP = 7
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_MCP = 9
MIDDLE_FINGER_PIP = 10
MIDDLE_FINGER_DIP = 11
MIDDLE_FINGER_TIP = 12
RING_FINGER_MCP = 13
RING_FINGER_PIP = 14
RING_FINGER_DIP = 15
RING_FINGER_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

NUM_LANDMARKS = 21


class Point3D(NamedTuple):
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class Hand:
    """One detected hand: 21 landmarks plus metadata.

    `points` are normalized image coordinates ([0, 1] by convention; small
    out-of-range values from the detector are legal and preserved).
    `handedness` is the normalized uppercase label "LEFT" or "RIGHT".
    `world_landmarks` are3D world coordinates (meters, relative to wrist)
    from MediaPipe's world landmark model.  When present, gesture geometry
    uses these for rotation-invariant 3D calculations.
    """

    points: tuple[Point3D, ...]
    handedness: str
    score: float
    world_landmarks: tuple[Point3D, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.points) != NUM_LANDMARKS:
            raise ValueError(f"expected {NUM_LANDMARKS} landmarks, got {len(self.points)}")
        if self.handedness not in ("LEFT", "RIGHT"):
            raise ValueError(f"handedness must be LEFT or RIGHT, got {self.handedness!r}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if self.world_landmarks is not None and len(self.world_landmarks) != NUM_LANDMARKS:
            raise ValueError(
                f"expected {NUM_LANDMARKS} world landmarks, got {len(self.world_landmarks)}"
            )


def normalize_handedness(raw: str | None) -> str | None:
    """Map a raw detector label to the canonical 'LEFT'/'RIGHT'.

    Returns None for anything unparseable so callers can skip gracefully
    instead of crashing on unexpected category names or empty strings.
    """
    if raw is None:
        return None
    label = raw.strip().upper()
    if label == "LEFT":
        return "LEFT"
    if label == "RIGHT":
        return "RIGHT"
    return None


def clamp01(value: float) -> float:
    """Clamp a value into [0, 1]."""
    return min(1.0, max(0.0, value))


def mirror_x(points: tuple[Point3D, ...] | list[Point3D]) -> tuple[Point3D, ...]:
    """Flip landmark x coordinates (selfie-view mirroring).

    Detection runs on the raw (unmirrored) camera frame -- that is what
    MediaPipe's handedness model assumes -- while the on-screen preview is
    mirrored to feel natural. Mirroring the *points* (not the frame) keeps a
    single source of truth for both views.
    """
    return tuple(Point3D(1.0 - p.x, p.y, p.z) for p in points)


# Pixel drawing pairs between landmark indices (skeleton edges). Defined
# locally instead of importing MediaPipe's solutions constants so this stays
# independent of the legacy mp.solutions API.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12), (9, 12),
    # Ring
    (13, 14), (14, 15), (15, 16), (13, 17),
    # Pinky + palm edges
    (17, 18), (18, 19), (19, 20), (0, 17),
)
