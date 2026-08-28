"""HoloControl platform / OS input layer (Phase 4.0).

Phase 4.0 introduces the *first* OS-input surface: real macOS cursor
movement only (no clicks, no keys, no drag, no scroll).  The architecture is
split so the cursor core stays platform-independent:

* ``base.py``       -- pure, platform-independent output interface, screen
  mapping, and the startup arming / emission gate (unit-testable, never moves
  a real cursor).
* ``macos_cursor.py`` -- the ONLY OS-touching code: Quartz/CoreGraphics
  CGEvent backend, lazy-imported and used only on ``--real-cursor``.

Everything else in HoloControl continues to run virtual-only by default.
"""

from holocontrol.platform.base import (
    CursorOutput,
    OutputArmState,
    OutputFailure,
    OutputState,
    RealCursorDriver,
    RealCursorFrame,
    ScreenGeometry,
    ScreenMapper,
)

__all__ = [
    "CursorOutput",
    "OutputArmState",
    "OutputFailure",
    "OutputState",
    "RealCursorDriver",
    "RealCursorFrame",
    "ScreenGeometry",
    "ScreenMapper",
]