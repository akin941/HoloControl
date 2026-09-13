"""Backward-compatible re-export.

The synthetic hand builder moved to ``holocontrol.synthetic`` (T24) because
production code (``holocontrol.scenario``) needs it too, and production code
cannot import from ``tests/``.  Every existing
``from tests.hand_factory import ...`` in this test suite keeps working
unchanged through this re-export.
"""

from __future__ import annotations

from holocontrol.synthetic import (
    EXPECTED_SCALE,
    MIDDLE_MCP_POS,
    WRIST_POS,
    FingerStates,
    make_hand,
    make_points,
    make_world_landmarks,
)

__all__ = [
    "EXPECTED_SCALE",
    "MIDDLE_MCP_POS",
    "WRIST_POS",
    "FingerStates",
    "make_hand",
    "make_points",
    "make_world_landmarks",
]
