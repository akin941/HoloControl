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
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.control_gate import ControlGate
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.types import CursorSnapshot
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import Action, CalibrationProfile, GestureReading, Pose
from holocontrol.platform import (
    ButtonController,
    ButtonDecision,
    ButtonEvent,
    ClickSequenceTracker,
    DoubleClickReason,
    RealCursorFrame,
    compute_emergency,
)
from holocontrol.platform.scroll import ScrollController
from holocontrol.vision.face_tracker import FaceReading
from holocontrol.vision.landmarks import Hand, mirror_x


def _force_release(button: ButtonController, clicks: ClickSequenceTracker | None) -> None:
    """Release one button channel and drop any pending double-click history.

    Shared by every emergency/disable path for both the left and right
    button (T19) so the release sequence exists exactly once instead of
    being pasted per channel. ``clicks`` is None for the right channel: it
    has no double-click tracking to invalidate.
    """
    button.force_up()
    if clicks is not None:
        clicks.invalidate(DoubleClickReason.CLEARED_ABORT)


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
    drag_distance_points: float = 0.0
    """Cumulative travel since the button went down, in logical points.

    Populated on every frame the button state machine runs (0.0 when it is
    up), so a consumer -- the metrics accumulator, an overlay -- can read the
    total travel of an interaction directly off the frame that carries its
    LEFT_UP, rather than re-deriving it.
    """
    down_age_ms: float = 0.0
    """Milliseconds since the button went down; 0.0 while up."""
    control_state: str = "ACTIVE"
    """ControlState value: DISARMED / ARMING / ARMED / ACTIVE ("ACTIVE" when
    there is no gate at all, e.g. virtual mode)."""
    output_allowed: bool = True
    """Whether the control gate currently permits real OS output."""
    gate_progress: float = 0.0
    """0..1 while an engage/disengage hold is in progress."""
    gate_hint: str = ""
    """Short text for the overlay/HUD describing what to do next."""

    # T19: right button (thumb-to-middle pinch). Always clickState=1 -- there
    # is no double right-click and no drag, so none of the left button's
    # click-state/double-click/snap fields apply here.
    right_button_event: str = "NONE"
    right_button_state: str = "UP"
    right_down_age_ms: float = 0.0

    # T20: scroll (ring-pinch gesture). Never non-zero while a button is
    # down or the gate is disengaged -- see the assertion in Session.step.
    scroll_lines_y: float = 0.0
    scroll_lines_x: float = 0.0
    scroll_state: str = "IDLE"
    scroll_capped: bool = False

    # T29: optional face perception reading, for display only. Session
    # stores it here and reads it NOWHERE else -- no gesture, cursor, or
    # button code may consult it. test_session.py asserts that a Session
    # given a face reading produces byte-identical decisions to one given
    # None, which is the structural proof this rule holds.
    face: FaceReading | None = None

    # Drag reliability (docs/analysis/DRAG_RELIABILITY.md).
    dropout_bridged: tuple[str, ...] = ()
    """Hand labels whose landmarks were re-used this frame because MediaPipe
    briefly lost a hand that was holding a pinch (bounded by
    config.HAND_DROPOUT_GRACE_SECONDS)."""
    label_flips: int = 0
    """Running count of LEFT/RIGHT label flips whose pinch state was kept."""
    pinch_hold_rescued_3d: bool = False
    """The control hand's index hold survived this frame only via 3D."""
    pinch_end_reason: str = ""
    """Why the control hand's index pinch last ended ("opened"/"fist"/"interrupted")."""

    # Activation gate diagnostics (docs/analysis/ACTIVATION.md).
    confirm_remaining: float = 0.0
    """Seconds left to confirm with a pinch while ARMED."""
    hand_lost_for: float = 0.0
    """Seconds the control hand has been absent while ACTIVE."""
    disarm_reason: str = ""
    """Set on the frame the gate disarmed (fist / hand_lost / confirm_timeout / ...)."""
    gate_activated: bool = False
    """True on the frame the gate became ACTIVE."""
    consumed_pinches: tuple[str, ...] = ()
    """Pinch channels held (or closing) when the gate activated -- the
    confirmation pinch above all: kept from the button until each ends."""


_HELD_PINCH_STATES = ("PINCHED", "HOLD", "RELEASING")
# A pinch already CLOSING at an activation (e.g. a keyboard toggle) would
# emit its PINCH_START a few frames later -- a click from a pinch that began
# before control was granted -- so it is consumed too, until it either ends
# or falls back to FAR_ARMED/UNARMED.
_CONSUMABLE_PINCH_STATES = ("CLOSING", *_HELD_PINCH_STATES)


def _gate_off_reason(disarm_reason: str) -> str:
    """Emergency label for a button released because the gate closed."""
    return f"disarmed ({disarm_reason})" if disarm_reason else "disarmed"


def _wrist_dist(a: Hand, b: Hand) -> float:
    pa, pb = a.points[0], b.points[0]
    return float(((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2) ** 0.5)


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
        right_button_enabled: bool = False,
        scroll_enabled: bool = False,
        gate_enabled: bool = False,
        gate: ControlGate | None = None,
        capabilities: CapabilitySet | None = None,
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
        # T19: right button has no double-click promotion, so it needs no
        # ClickSequenceTracker -- just a second, independent ButtonController
        # fed by the middle-pinch channel.
        self._right_button: ButtonController | None = (
            ButtonController() if right_button_enabled else None
        )
        # T20: scroll has no OS "held" state to protect (a scroll wheel
        # event is fire-and-forget, nothing can get stuck open), so it needs
        # neither a ButtonController nor a ClickSequenceTracker -- only the
        # pure ScrollController that turns hand movement into notches.
        self._scroll: ScrollController | None = (
            ScrollController(
                units_per_notch=config.SCROLL_UNITS_PER_NOTCH,
                max_per_frame=config.SCROLL_MAX_LINES_PER_FRAME,
                confirm_frames=config.SCROLL_CONFIRM_FRAMES,
                horizontal=config.SCROLL_HORIZONTAL_ENABLED,
            )
            if scroll_enabled
            else None
        )
        # A caller may pass an already-constructed gate (e.g. the loop, so it
        # can toggle it from a key press); otherwise one is built only when
        # asked for, so sessions that never touch real output (most tests,
        # calibration) pay nothing and are never gated.
        self._gate: ControlGate | None = (
            gate if gate is not None else (ControlGate() if gate_enabled else None)
        )
        self._capabilities = capabilities
        self._last_display_hands: list[Hand] = []
        # The clickState decided at the most recent LEFT_DOWN.  Persistent
        # instance state, not a per-call local: the LEFT_UP that completes
        # this interaction happens on a LATER call to step(), and it must
        # carry the SAME clickState so macOS receives a matched DOWN/UP pair
        # (a promoted double-click posted as clickState=2 then clickState=1
        # is a mismatched pair the OS may not honor as a double-click), and
        # so the "a completed clickState=2 pair resets the history" rule on
        # LEFT_UP can actually see that this pair was the promoted one.
        self._current_click_state = 1
        # Dropout bridge state: the last real landmarks of every hand label,
        # which labels were holding a pinch on the previous frame, and how
        # long each bridged label has been missing.
        self._last_hand_by_label: dict[str, Hand] = {}
        self._held_labels: set[str] = set()
        self._last_seen_t: dict[str, float] = {}
        # Pinch channels ("index" / "middle" / "ring") held at the moment the
        # gate activated -- the confirmation pinch above all. Their actions are
        # masked from the button and scroll logic until each is released, so
        # the pinch that activates control is never also a click or a drag.
        self._consumed: set[str] = set()

    def _clear_bridge(self) -> None:
        self._last_hand_by_label.clear()
        self._held_labels.clear()
        self._last_seen_t.clear()

    def _bridge_dropouts(
        self, hands: list[Hand], t: float, dt: float
    ) -> tuple[list[Hand], tuple[str, ...]]:
        """Re-use the last landmarks of a pinch-holding hand MediaPipe just lost.

        Only a hand that was holding a pinch (or whose button was down) is
        bridged, only while no current hand sits where it was (that is a label
        flip, which the gesture engine carries over itself), and only for
        config.HAND_DROPOUT_GRACE_SECONDS. The stale landmarks keep the gesture
        state (the pinch stays held); the cursor is told to hold exactly still
        (``dropout_hold``) rather than fed them, and re-baselines on the first
        real frame, so it neither drifts during the gap nor jumps after it.
        Once the grace expires the hand is reported lost and the normal
        emergency release runs, so the bound on how long a button can outlive
        its hand is the grace period itself.
        """
        present = {h.handedness for h in hands}
        bridged: list[str] = []
        out = list(hands)
        for label, last in list(self._last_hand_by_label.items()):
            if label in present:
                continue
            # Measured against the caller's clock, not by summing dt, so a
            # zero or missing dt can never stretch the bridge; a
            # non-advancing clock ends it instead.
            missing = t - self._last_seen_t.get(label, t)
            relabelled = any(_wrist_dist(h, last) <= config.GESTURE_LABEL_FLIP_MAX_DIST for h in hands)
            if (
                label in self._held_labels
                and not relabelled
                and dt > 0.0
                and 0.0 < missing <= config.HAND_DROPOUT_GRACE_SECONDS
            ):
                out.append(last)
                bridged.append(label)
            else:
                self._last_hand_by_label.pop(label, None)
                self._last_seen_t.pop(label, None)
        for hand in hands:
            self._last_hand_by_label[hand.handedness] = hand
            self._last_seen_t[hand.handedness] = t
        return out, tuple(bridged)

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
    def right_button(self) -> ButtonController | None:
        return self._right_button

    @property
    def scroll(self) -> ScrollController | None:
        return self._scroll

    @property
    def clicks(self) -> ClickSequenceTracker | None:
        return self._clicks

    @property
    def gate(self) -> ControlGate | None:
        return self._gate

    @property
    def capabilities(self) -> CapabilitySet | None:
        return self._capabilities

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
        face: FaceReading | None = None,
    ) -> SessionFrame:
        if self._capabilities is not None and not self._capabilities.is_enabled(
            Capability.HAND_TRACKING
        ):
            # The gesture engine and cursor controller do not run at all --
            # not "run and report nothing", genuinely skipped, so turning
            # tracking off is also a real CPU saving.  The one thing that
            # still happens is safety: a button already held when tracking
            # is turned off must be released, exactly like the control gate
            # disengaging while a button is down.
            emergency = ""
            if self._button is not None and self._button.is_down:
                _force_release(self._button, self._clicks)
                emergency = "hand_tracking disabled"
                self._current_click_state = 1
            if self._right_button is not None and self._right_button.is_down:
                _force_release(self._right_button, None)
                emergency = emergency or "hand_tracking disabled"
            self._clear_bridge()
            # Forget the engine's per-label state too, so re-enabling tracking
            # can never hand an old HOLD to whatever hand appears next.
            self._engine.clear()
            return SessionFrame(
                seq=seq,
                t=t,
                dt=dt,
                readings={},
                cursor=CursorSnapshot(active=False, movement_state="TRACKING_OFF"),
                action=Action.NONE,
                button_state=self._button.state.value if self._button is not None else "UP",
                right_button_state=(
                    self._right_button.state.value if self._right_button is not None else "UP"
                ),
                emergency=emergency,
                control_state="TRACKING_OFF",
                output_allowed=False,
                face=face,
            )

        # Priming: when a clean click is pending and still inside the
        # window, shorten the arming confirmation.  The clock comes from the
        # caller (the loop uses time.monotonic(); replay uses the trace's own
        # t).  This is the one place where the refactor removes a clock call
        # from the gesture pipeline, and it is what lets replay share the
        # code.
        if self._clicks is not None:
            self._engine.set_primed(self._clicks.pending_within_window(t))

        hands, dropout_bridged = self._bridge_dropouts(list(hands), t, dt)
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

        control_bridged = self._controller.control_label in dropout_bridged
        cursor = self._controller.update(
            display_hands, readings, dt, dropout_hold=control_bridged
        )

        # Control-hand selection, action and pose.
        control = cursor.control_hand or "RIGHT"
        reading = readings.get(control)
        if reading is not None:
            action: Action = reading.action
            middle_action: Action = reading.middle_action
            scroll_pose_active: bool = reading.scroll_pose_active
            pose: Pose = reading.pose
        else:
            action = Action.NONE
            middle_action = Action.NONE
            scroll_pose_active = False
            pose = Pose.NONE

        # --- Control gate: DISARMED -> ARMED -> ACTIVE for real output ------
        # The virtual cursor above keeps updating regardless of this: only
        # whether OS output is permitted depends on it.
        control_state = "ACTIVE"
        output_allowed = True
        gate_progress = 0.0
        gate_hint = ""
        confirm_remaining = 0.0
        hand_lost_for = 0.0
        disarm_reason = ""
        gate_activated = False
        if self._gate is not None:
            # Curled middle/ring/pinky fingers during a pinch can make the pose
            # classifier read FIST, and a long drag would then count as the
            # disengage gesture and drop the button mid-drag. When the world
            # landmarks confirm a genuine held pinch the hand is provably not
            # a fist, so that FIST reading does not count. A real fist fails
            # the 3D check (the index curls in), so disengaging still works.
            gate_pose = pose
            if pose is Pose.FIST and reading is not None and reading.pinch_genuine_3d:
                gate_pose = Pose.UNKNOWN
            gate_status = self._gate.update(
                gate_pose,
                cursor.velocity,
                t,
                hand_present=cursor.active,
                index_action=action,
                hand_changed=(
                    cursor.movement_state == "HAND_SWITCH"
                    and cursor.last_switch_reason == "OWNERSHIP_SWITCH"
                ),
            )
            control_state = gate_status.state.value
            output_allowed = gate_status.output_allowed
            gate_progress = gate_status.progress
            gate_hint = gate_status.hint
            confirm_remaining = gate_status.confirm_remaining
            hand_lost_for = gate_status.hand_lost_for
            disarm_reason = gate_status.disarm_reason
            gate_activated = gate_status.activated
            if gate_activated:
                self._consumed = {
                    name
                    for name, state in (
                        ("index", reading.pinch_state if reading is not None else ""),
                        ("middle", reading.middle_pinch_state if reading is not None else ""),
                        ("ring", reading.ring_pinch_state if reading is not None else ""),
                    )
                    if state in _CONSUMABLE_PINCH_STATES
                }
            if not output_allowed:
                self._consumed.clear()

        # A consumed pinch never reaches the button or scroll logic; it is
        # forgotten on the frame it ends, so the NEXT pinch behaves normally.
        # frame.action keeps the true gesture event for traces and scenarios.
        button_action = action
        right_button_action = middle_action
        scroll_active_input = scroll_pose_active
        consumed_pinches = tuple(sorted(self._consumed))
        if self._consumed:
            states = {
                "index": reading.pinch_state if reading is not None else "",
                "middle": reading.middle_pinch_state if reading is not None else "",
                "ring": reading.ring_pinch_state if reading is not None else "",
            }
            if "index" in self._consumed:
                button_action = Action.NONE
            if "middle" in self._consumed:
                right_button_action = Action.NONE
            if "ring" in self._consumed:
                scroll_active_input = False
            self._consumed = {n for n in self._consumed if states[n] in _CONSUMABLE_PINCH_STATES}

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
        drag_distance_points = 0.0
        down_age_ms = 0.0

        right_button_event = "NONE"
        right_button_state = "UP"
        right_down_age_ms = 0.0

        # Computed once and shared by both button channels: hand loss, a
        # genuine ownership switch, a mapping guard or a disabled driver
        # release whichever button is down, left or right alike.
        emergency_info = compute_emergency(cursor, output_disabled)

        # The gate governs all real output; mouse_buttons (T26) governs only
        # the button.  Kept separate from `output_allowed` (returned on the
        # frame, and what RealOutput uses to gate movement) so disabling
        # mouse_buttons alone never also stops cursor movement.
        button_capability_allowed = (
            self._capabilities is None
            or self._capabilities.is_enabled(Capability.MOUSE_BUTTONS)
        )
        button_active = output_allowed and button_capability_allowed

        if self._button is not None and not button_active:
            # The gate has closed, or mouse_buttons is off.  Run no button
            # logic at all -- a pinch made while output is not allowed must
            # not perturb the button state machine or the double-click
            # history, so a later
            # re-engage starts clean.  The one exception is safety: a button
            # already held when the gate closes is released immediately,
            # exactly like any other emergency, so a disengage gesture (or a
            # capability being revoked) can never leave a click or a drag
            # stuck.  This also covers the ordinary case where the button was
            # already up and stays up.
            if self._button.is_down:
                _force_release(self._button, self._clicks)
                emergency = _gate_off_reason(disarm_reason) if not output_allowed else "mouse_buttons disabled"
                self._current_click_state = 1
            button_state = self._button.state.value

        elif self._button is not None and self._clicks is not None:
            # Ask the button controller for its decision based on the action.
            # cursor_position is in logical points (real cursor space).
            button_frame: ButtonDecision = self._button.on_action(
                action=button_action, now=t, position=cursor_position
            )
            button_event = button_frame.event.value
            button_state = button_frame.state.value
            drag_distance_points = button_frame.drag_dist_points
            down_age_ms = button_frame.down_age_ms

            # Emergency-UP precedence: safety must never leave the button
            # stuck. Hand-loss / genuine ownership switch / mapping or
            # output disable all release immediately.
            emergency_triggered = (
                self._button.is_down and emergency_info.triggered
            )

            if emergency_triggered:
                # Best-effort UP exactly once, then force the controller UP.
                _force_release(self._button, self._clicks)
                emergency = emergency_info.reason
                self._current_click_state = 1
            else:
                clean = (
                    button_frame.drag_dist_points
                    <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS
                )
                if button_frame.event is ButtonEvent.LEFT_DOWN:
                    # Determine clickState for this down/up pair now, and
                    # remember it so the LEFT_UP that completes this same
                    # interaction (a later call to step()) reports the same
                    # value instead of the per-call default.
                    decision = self._clicks.begin_down(t, cursor_position)
                    click_state = decision.click_state
                    self._current_click_state = click_state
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
                    # click_state for THIS interaction was decided at its
                    # LEFT_DOWN, on an earlier call; read it back rather than
                    # using the per-call default of 1.
                    click_state = self._current_click_state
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
                    self._current_click_state = 1

        # --- Right button (T19): thumb-to-middle pinch, no double-click,
        # no drag, no snap -- every down/up pair is clickState=1.
        if self._right_button is not None and not button_active:
            if self._right_button.is_down:
                _force_release(self._right_button, None)
                emergency = emergency or (
                    _gate_off_reason(disarm_reason) if not output_allowed else "mouse_buttons disabled"
                )
            right_button_state = self._right_button.state.value

        elif self._right_button is not None:
            right_frame: ButtonDecision = self._right_button.on_action(
                action=right_button_action, now=t, position=cursor_position
            )
            right_button_event = right_frame.event.value
            right_button_state = right_frame.state.value
            right_down_age_ms = right_frame.down_age_ms

            if self._right_button.is_down and emergency_info.triggered:
                _force_release(self._right_button, None)
                emergency = emergency or emergency_info.reason

        # --- Scroll (T20): ring-pinch gesture drives ScrollController with
        # the cursor's own (frozen-on-screen but still tracked) hand delta.
        scroll_lines_y = 0.0
        scroll_lines_x = 0.0
        scroll_state = "IDLE"
        scroll_capped = False
        if self._scroll is not None:
            scroll_capability_allowed = (
                self._capabilities is None
                or self._capabilities.is_enabled(Capability.SCROLL)
            )
            button_held = (
                (self._button is not None and self._button.is_down)
                or (self._right_button is not None and self._right_button.is_down)
            )
            # Defense in depth: the pinch-owner arbitration upstream already
            # keeps the ring channel from arming while a button owns the
            # interaction, but scrolling must never fire while a button is
            # down no matter why -- so it is re-checked here independently.
            # No scrolling from a bridged (stale) hand: nothing is in view.
            effective_active = (
                scroll_active_input
                and output_allowed
                and scroll_capability_allowed
                and not button_held
                and not control_bridged
            )
            scroll_decision = self._scroll.update(effective_active, cursor.hand_dx, cursor.hand_dy, dt)
            scroll_lines_y = scroll_decision.lines_y
            scroll_lines_x = scroll_decision.lines_x
            scroll_state = scroll_decision.state
            scroll_capped = scroll_decision.capped
            assert not (button_held and (scroll_lines_y != 0.0 or scroll_lines_x != 0.0)), (
                "scroll must never fire while a button is held"
            )

        # Which labels to bridge if MediaPipe loses them on the next frame.
        self._held_labels = {label for label, r in readings.items() if r.any_pinch_held}
        if (self._button is not None and self._button.is_down) or (
            self._right_button is not None and self._right_button.is_down
        ):
            self._held_labels.add(control)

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
            drag_distance_points=drag_distance_points,
            down_age_ms=down_age_ms,
            control_state=control_state,
            output_allowed=output_allowed,
            gate_progress=gate_progress,
            gate_hint=gate_hint,
            right_button_event=right_button_event,
            right_button_state=right_button_state,
            right_down_age_ms=right_down_age_ms,
            scroll_lines_y=scroll_lines_y,
            scroll_lines_x=scroll_lines_x,
            scroll_state=scroll_state,
            scroll_capped=scroll_capped,
            face=face,
            dropout_bridged=dropout_bridged,
            label_flips=self._engine.label_flips,
            pinch_hold_rescued_3d=reading.pinch_hold_rescued_3d if reading is not None else False,
            pinch_end_reason=reading.pinch_end_reason if reading is not None else "",
            confirm_remaining=confirm_remaining,
            hand_lost_for=hand_lost_for,
            disarm_reason=disarm_reason,
            gate_activated=gate_activated,
            consumed_pinches=consumed_pinches,
        )
