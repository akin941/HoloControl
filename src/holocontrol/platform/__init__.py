"""HoloControl platform / OS input layer (Phase 4, T19).

Phase 4 adds the OS-input surface: real macOS cursor movement and a real left
mouse button with native click / double-click / drag semantics (opt-in only).
T19 adds a second, independent right mouse button (thumb-to-middle pinch),
with its own calibration and no drag path. The architecture keeps the
cursor core platform-independent:

* ``base.py``       -- pure, platform-independent output interface, screen
  mapping, and the startup arming / emission gate (unit-testable, never moves
  a real cursor).
* ``button.py``     -- pure button Up/Down state machine (click/hold/drag),
  reused as two independent instances (left and right); unit-testable,
  never clicks a real cursor.
* ``macos_cursor.py`` -- the ONLY OS-touching code: Quartz/CoreGraphics
  CGEvent backend (movement, left button with drag, right button with no
  drag), lazy-imported and used only on ``--real-cursor`` /
  ``--real-left-button`` / ``--real-right-button``.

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
from holocontrol.platform.button import (
    ButtonController,
    ButtonDebugLatch,
    ButtonDecision,
    ButtonEmergency,
    ButtonEvent,
    ButtonLastEventView,
    ButtonState,
    ClickDecision,
    ClickSequenceTracker,
    DoubleClickReason,
    DragGate,
    compute_emergency,
)

__all__ = [
    "ButtonController",
    "ButtonDebugLatch",
    "ButtonDecision",
    "ButtonEmergency",
    "ButtonEvent",
    "ButtonLastEventView",
    "ButtonState",
    "ClickDecision",
    "ClickSequenceTracker",
    "CursorOutput",
    "DoubleClickReason",
    "DragGate",
    "OutputArmState",
    "OutputFailure",
    "OutputState",
    "RealCursorDriver",
    "RealCursorFrame",
    "ScreenGeometry",
    "ScreenMapper",
    "compute_emergency",
]
