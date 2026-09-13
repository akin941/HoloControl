"""HoloControl platform / OS input layer (Phase 4, T19, T20).

Phase 4 adds the OS-input surface: real macOS cursor movement and a real left
mouse button with native click / double-click / drag semantics (opt-in only).
T19 adds a second, independent right mouse button (thumb-to-middle pinch),
with its own calibration and no drag path. T20 adds scrolling (thumb-to-ring
pinch drives hand-movement-to-notches scroll wheel events), which -- unlike
the two buttons -- has no "held" OS state to protect (a scroll post is fire-
and-forget), so it needs no button-style state machine, only a per-frame cap
enforced in both the pure controller and the backend. The architecture keeps
the cursor core platform-independent:

* ``base.py``       -- pure, platform-independent output interface, screen
  mapping, and the startup arming / emission gate (unit-testable, never moves
  a real cursor).
* ``button.py``     -- pure button Up/Down state machine (click/hold/drag),
  reused as two independent instances (left and right); unit-testable,
  never clicks a real cursor.
* ``scroll.py``     -- pure scroll decision layer (bank hand movement into
  discrete notches while held, with a per-frame cap); unit-testable, never
  scrolls a real screen.
* ``macos_cursor.py`` -- the ONLY OS-touching code: Quartz/CoreGraphics
  CGEvent backend (movement, left button with drag, right button with no
  drag, scroll wheel), lazy-imported and used only on ``--real-cursor`` /
  ``--real-left-button`` / ``--real-right-button`` / ``--real-scroll``.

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
from holocontrol.platform.scroll import ScrollController, ScrollDecision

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
    "ScrollController",
    "ScrollDecision",
    "compute_emergency",
]
