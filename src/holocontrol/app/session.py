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

from holocontrol import config
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.types import CursorSnapshot
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import Action, CalibrationProfile, GestureReading
from holocontrol.platform import (
    ButtonController,
    ButtonDecision,
    ButtonEmergency,
    ButtonEvent,
    ClickSequenceTracker,
    DoubleClickReason,
    RealCursorFrame,
)
from holocontrol.vision.landmarks import Hand, mirror_x


@dataclass(frozen=True)
class SessionFrame:
    """Everything one processed frame produced."""

    seq: int
    t: float
    dt: float
    readings: dict[str, GestureReading]
    cursor: CursorSnapshot
    action: Action
    real_frame: RealCursorFrame | None = None
    button_event: str = "NONE"
    button_state: str = "UP"
    click_state: int = 1
    double_click_reason: str = "FIRST_CLICK"
    double_click_age_ms: float = 0.0
    double_click_distance: float = 0.0
    snapped: bool = False
    emergency: str = ""
    drag_suppressed: bool = False
    snap_to: tuple[float, float] | None = None
    """Where a promoted second click should be warped before the press."""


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
        *,
        cursor_position: tuple[float, float] | None = None,
        output_disabled: bool = False,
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

        # --- Button and click decisions (moved from loop.py / replay.py) ---
        button_event = "NONE"
        button_state = "UP"
        click_state = 1
        double_click_reason = "FIRST_CLICK"
        double_click_age_ms = 0.0
        double_click_distance = 0.0
        snapped = False
        emergency = ""
        drag_suppressed = False
        snap_to: tuple[float, float] | None = None

        if self._button is not None and self._clicks is not None:
            # Ask the button controller for its decision based on the action.
            # cursor_position is in logical points (real cursor space).
            button_frame: ButtonDecision = self._button.on_action(
                action=action, now=t, position=cursor_position
            )
            button_event = button_frame.event.value
            button_state = button_frame.state.value

            # Emergency-UP precedence: safety must never leave the button
            # stuck. Hand-loss / genuine ownership switch / mapping or
            # output disable all release immediately.
            emergency_info = RealOutput.emergency_reason_static(
                cursor, output_disabled
            )
            emergency_triggered = (
                self._button.is_down and emergency_info.triggered
            )

            if emergency_triggered:
                # Best-effort UP exactly once, then force the controller UP.
                self._button.force_up()
                self._clicks.invalidate(DoubleClickReason.CLEARED_ABORT)
                emergency = emergency_info.reason
            else:
                clean = (
                    button_frame.drag_dist_points
                    <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS
                )
                if button_frame.event is ButtonEvent.LEFT_DOWN:
                    # Determine clickState for this down/up pair now.
                    decision = self._clicks.begin_down(t, cursor_position)
                    click_state = decision.click_state
                    double_click_reason = decision.reason.value
                    double_click_age_ms = decision.age_ms
                    double_click_distance = decision.distance_points
                    # Snap the promoted second click back to the first
                    # click's exact position so macOS sees two clicks at one
                    # point. Order matters: the warp happens BEFORE left_down,
                    # which reads the current position at emission time.
                    if (
                        config.CURSOR_DOUBLE_CLICK_SNAP_ENABLED
                        and click_state == 2
                        and decision.first_position is not None
                    ):
                        snap_to = decision.first_position
                        snapped = True
                elif button_frame.event is ButtonEvent.LEFT_UP:
                    # Complete the interaction: clean click seeds future
                    # double-click; a drag or failed interaction clears it.
                    if click_state == 2:
                        self._clicks.invalidate(
                            DoubleClickReason.CLEARED_AFTER_DOUBLE
                        )
                    elif clean:
                        self._clicks.complete_clean_click(t, cursor_position)
                    else:
                        self._clicks.invalidate(DoubleClickReason.CLEARED_DRAG)

        return SessionFrame(
            seq=seq,
            t=t,
            dt=dt,
            readings=readings,
            cursor=cursor,
            action=action,
            button_event=button_event,
            button_state=button_state,
            click_state=click_state,
            double_click_reason=double_click_reason,
            double_click_age_ms=double_click_age_ms,
            double_click_distance=double_click_distance,
            snapped=snapped,
            emergency=emergency,
            drag_suppressed=drag_suppressed,
            snap_to=snap_to,
        )


# Static version of emergency_reason for use inside Session.step (no self).
# This is a pure function that decides whether an emergency release should
# be triggered based on the cursor snapshot and output state.
class RealOutput:
    @staticmethod
    def emergency_reason_static(
        snapshot, driver_disabled: bool
    ) -> ButtonEmergency:

        triggered = bool(snapshot.active) is False
        if not triggered and snapshot.movement_state == "HAND_SWITCH":
            triggered = snapshot.last_switch_reason == "OWNERSHIP_SWITCH"
        if not triggered and snapshot.movement_state == "MAPPING_GUARD":
            triggered = True
        if not triggered and driver_disabled:
            triggered = True
        reason = ""
        if triggered:
            if not snapshot.active:
                reason = "hand lost"
            elif snapshot.movement_state == "HAND_SWITCH":
                reason = "ownership switch"
            elif snapshot.movement_state == "MAPPING_GUARD":
                reason = "mapping guard"
            else:
                reason = "real driver disabled"
        return ButtonEmergency(triggered=triggered, reason=reason)
