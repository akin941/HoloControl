"""Per-frame pipeline as a class: hands in, decisions out.

Extracted from ``main.py``'s 400-line ``run_loop`` (Phase 4.2.3 / T12).  The
class holds the gesture engine, the cursor controller, the button state
machine, the double-click tracker and the drag gate.  It performs no I/O:
the caller supplies hands and timestamps and applies the returned decisions
to whatever output it has (the real OS, a fake, or nothing).  That is what
makes the same code path testable, replayable and live.

The caller applies the output.  Keep that ordering identical to today:
movement first (with the drag gate), then the button, then the snap before
the press.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from holocontrol import config
from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import Action, CalibrationProfile, Pose
from holocontrol.platform import (
    ButtonController,
    ButtonEvent,
    ClickSequenceTracker,
    DoubleClickReason,
)
from holocontrol.vision.landmarks import Hand, mirror_x


@dataclass(frozen=True)
class SessionFrame:
    """Everything one processed frame produced."""

    seq: int
    t: float
    dt: float
    readings: dict[str, Any]
    cursor: Any
    action: Action
    real_frame: Any = None
    button_event: str = "NONE"
    button_state: str = "UP"
    click_state: int = 1
    double_click_reason: str = "FIRST_CLICK"
    double_click_age_ms: float = 0.0
    double_click_distance: float = 0.0
    snapped: bool = False
    emergency: str = ""
    drag_suppressed: bool = False


class Session:
    """The per-frame pipeline: hands in, decisions out.

    Holds the gesture engine, the cursor controller, the button state
    machine, the double-click tracker and the drag gate.  It performs no I/O:
    the caller supplies hands and timestamps and applies the returned
    decisions to whatever output it has (the real OS, a fake, or nothing).
    """

    def __init__(
        self,
        *,
        profile: CalibrationProfile | None = None,
        mirror: bool = True,
        button_enabled: bool = False,
    ) -> None:
        self._mirror = bool(mirror)
        self._engine = GestureEngine(profile=profile)
        self._controller = CursorController()
        self._button: ButtonController | None = (
            ButtonController() if button_enabled else None
        )
        self._clicks: ClickSequenceTracker | None = (
            ClickSequenceTracker(
                window_seconds=config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS,
                max_distance_points=config.CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS,
            )
            if button_enabled
            else None
        )
        self._last_display_hands: list[Hand] = []

    @property
    def engine(self) -> GestureEngine:
        return self._engine

    @property
    def controller(self) -> CursorController:
        return self._controller

    @property
    def button(self) -> ButtonController | None:
        return self._button

    @property
    def clicks(self) -> ClickSequenceTracker | None:
        return self._clicks

    @property
    def last_display_hands(self) -> list[Hand]:
        return self._last_display_hands

    def step(
        self,
        hands: list[Hand],
        t: float,
        dt: float,
        seq: int = 0,
    ) -> SessionFrame:
        # Priming: when a clean click is pending and still inside the
        # window, shorten the arming confirmation.  The clock comes from the
        # caller (the loop uses time.monotonic(); replay uses the trace's own
        # t).  This is the one place where the refactor removes a clock call
        # from the gesture pipeline, and it is what lets replay share the
        # code.
        if self._clicks is not None:
            self._engine.set_primed(self._clicks.pending_within_window(t))

        readings = self._engine.update(hands)

        # Mirror for display only; the cursor controller always gets the
        # raw hands (or the mirrored ones when the preview is flipped).
        if self._mirror:
            display_hands = [
                Hand(mirror_x(h.points), h.handedness, h.score, h.world_landmarks)
                for h in hands
            ]
        else:
            display_hands = list(hands)
        self._last_display_hands = display_hands

        cursor = self._controller.update(display_hands, readings, dt)

        # Control-hand selection and action.
        control = cursor.control_hand or "RIGHT"
        reading = readings.get(control)
        if reading is not None:
            action: Action = reading.action
        else:
            action = Action.NONE

        return SessionFrame(
            seq=seq,
            t=t,
            dt=dt,
            readings=readings,
            cursor=cursor,
            action=action,
        )
