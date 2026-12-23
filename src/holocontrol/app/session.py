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

from dataclasses import dataclass, field, replace

from holocontrol import config
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.cursor.controller import CursorController
from holocontrol.cursor.types import CursorSnapshot, VirtualScreenPoint
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.two_hands import GripFrame, HandNames, TwoHands
from holocontrol.gestures.types import Action, CalibrationProfile, GestureReading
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
    interaction: str = "NO_HAND"
    """What the hand is doing to the pointer this frame, derived fresh every
    frame (docs/analysis/INTERACTION_MODEL.md) -- there is no activation
    state: NO_HAND, TRACKING (moves the cursor), CLUTCH (fist: cursor
    frozen), PRESSED (index pinch held: the left button's DOWN), GRIP (two
    hands hold a window), or
    TRACKING_OFF (the hand_tracking capability is off)."""
    index_dragging: bool = False
    """The held index pinch has moved further than a clean click may, so it
    is a drag and keeps the drag-grade release confirmation."""
    pinch_travel_points: float = 0.0
    """Cursor travel since the held index pinch started, in logical points."""

    # T19: right button (thumb-to-middle pinch). Always clickState=1 -- there
    # is no double right-click and no drag, so none of the left button's
    # click-state/double-click/snap fields apply here.
    right_button_event: str = "NONE"
    right_button_state: str = "UP"
    right_down_age_ms: float = 0.0

    # T20: scroll (ring-pinch gesture). Never non-zero while a button is
    # down -- see the assertion in Session.step.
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
    grip: GripFrame = field(default_factory=GripFrame)
    """What both hands do together (off unless two hands are enabled)."""
    fist_now: bool = False
    """The control hand reads FIST this frame (smoothed or instantaneous)."""
    must_open: bool = False
    """No pinch counts before the control hand was seen open once: there was a gap without
    pictures."""


_HELD_PINCH_STATES = ("PINCHED", "HOLD", "RELEASING")


def _is_orphaned(pinch_state: str, action: Action) -> bool:
    return pinch_state not in _HELD_PINCH_STATES and action not in (
        Action.PINCH_START, Action.PINCH_RELEASE
    )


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
        capabilities: CapabilitySet | None = None,
        two_hands: bool = False,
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
        self._capabilities = capabilities
        self._two_hands: TwoHands | None = TwoHands() if two_hands else None
        self._names = HandNames()
        self._both_at = float("-inf")
        """When two hands were last really in view."""
        self._last_t = 0.0
        self._stepped_at: float | None = None
        self._released_unseen = ""
        self._must_open = False
        """After a gap no pinch presses before the control hand was seen open once: nobody
        knows when the fingers closed, or whose they are."""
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
        # Drag-aware release (config.PINCH_INDEX_*): where the virtual cursor
        # was when the control hand's index pinch took hold, and whether it
        # has since travelled further than a clean click may. Fed back to the
        # gesture engine before the next frame's update.
        self._pinch_origin: VirtualScreenPoint | None = None
        self._pinch_since = 0.0
        self._pinch_label: str | None = None
        self._index_dragging = False

    def camera_silent(self) -> bool:
        """No picture has come for ``config.CAMERA_SILENT_SECONDS``. Lets go of every
        button; True if one was down, and the caller then has to release the real one.

        ``step`` does the same by itself after such a gap, and reports it as an
        emergency, so that a replay, which knows only the frames, decides alike."""
        return self.let_go_of_buttons("camera silent")

    def let_go_of_buttons(self, why: str) -> bool:
        """Between two frames. The next one reports it as an emergency."""
        released = False
        if self._button is not None and self._button.is_down:
            _force_release(self._button, self._clicks)
            self._current_click_state = 1
            released = True
        if self._right_button is not None and self._right_button.is_down:
            _force_release(self._right_button, None)
            released = True
        if released:
            self._released_unseen = why
        return released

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
            # is turned off must be released, exactly like a hand loss while a
            # button is down.
            emergency = ""
            if self._button is not None and self._button.is_down:
                _force_release(self._button, self._clicks)
                emergency = "hand_tracking disabled"
                self._current_click_state = 1
            if self._right_button is not None and self._right_button.is_down:
                _force_release(self._right_button, None)
                emergency = emergency or "hand_tracking disabled"
            self._clear_bridge()
            self._clear_pinch_travel()
            self._stepped_at, self._released_unseen = None, ""
            if self._two_hands is not None:
                self._names = HandNames()
                self._two_hands.reset()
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
                interaction="TRACKING_OFF",
                grip=GripFrame(allowed=self._two_hands is None),
                face=face,
            )

        # Nobody was watching the hand for a while: what it held is not held any more.
        unseen = ""
        if self._stepped_at is not None and t - self._stepped_at > config.CAMERA_SILENT_SECONDS:
            self.camera_silent()
            self._must_open = True
            if self._two_hands is not None:
                self._two_hands.forget_press()
                self._two_hands.let_go()  # and what they carried
        if self._released_unseen:
            unseen, self._released_unseen = self._released_unseen, ""
        self._stepped_at = t

        # The index pinch the previous frame judged a drag keeps drag-grade
        # release; every other held pinch releases on the fast click count.
        self._engine.set_dragging(self._pinch_label if self._index_dragging else None)

        hands = list(hands)
        if self._two_hands is not None:
            pressed = any(b is not None and b.is_down for b in (self._button, self._right_button))
            if self._last_t - self._both_at == 0.0 and t - self._last_t > config.TWO_HANDS_MEMORY_SECONDS:
                # After such a gap nobody knows which hand is which: begin from here.
                self._controller.rebaseline()
            self._last_t = t
            hands, swapped = self._names.update(
                hands, t, may_swap=not pressed and not self._two_hands.holding
            )
            if swapped:
                self._swap_hands()
            if len(hands) == 2:
                self._both_at = t
        hands, dropout_bridged = self._bridge_dropouts(hands, t, dt)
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

        # Control-hand selection and its actions.
        control = cursor.control_hand or "RIGHT"
        reading = readings.get(control)
        if reading is not None:
            action: Action = reading.action
            middle_action: Action = reading.middle_action
            scroll_pose_active: bool = reading.scroll_pose_active
        else:
            action = Action.NONE
            middle_action = Action.NONE
            scroll_pose_active = False

        # --- Two hands: may keep the lead's pinch from the button ---
        grip = GripFrame()
        if self._two_hands is not None:
            allowed = self._capabilities is None or self._capabilities.is_enabled(
                Capability.WINDOW_CONTROL
            )
            grip = self._two_hands.update(
                display_hands if allowed else [h for h in display_hands if h.handedness == control],
                readings, control, t, dt,
                cursor_delta=(cursor.cursor_dx, cursor.cursor_dy),
                lead_active=cursor.active and not output_disabled,
                button_down=any(
                    b is not None and b.is_down for b in (self._button, self._right_button)
                ),
                bridged=dropout_bridged,
                disputed=self._names.disputed,
                lead_frozen=cursor.movement_state == "FIST_CLUTCH",
            )
            if not allowed or output_disabled:
                grip = replace(grip, allowed=False, thrown="")
            action = grip.lead_action
            if grip.holding:
                middle_action, scroll_pose_active = Action.NONE, False

        if self._must_open:
            if action is Action.PINCH_START:
                action = Action.NONE
            if middle_action is Action.PINCH_START:
                middle_action = Action.NONE
            if (
                reading is not None and not control_bridged
                and reading.pinch_state not in (*_HELD_PINCH_STATES, "CLOSING")
                and reading.middle_pinch_state not in (*_HELD_PINCH_STATES, "CLOSING")
            ):
                self._must_open = False

        # --- Drag-aware release bookkeeping for the control hand's index
        # pinch (read by the engine on the NEXT frame, see above) ---
        index_held = (
            reading is not None
            and reading.pinch_state in _HELD_PINCH_STATES
            and (self._two_hands is None or grip.lead_pressing)
        )
        pinch_travel_points = self._update_pinch_travel(index_held, control, cursor, t)

        # --- Button and click decisions (moved from loop.py / replay.py) ---
        button_event = "NONE"
        button_state = "UP"
        click_state = 1
        double_click_reason = "FIRST_CLICK"
        double_click_age_ms = 0.0
        double_click_distance = 0.0
        snapped = False
        emergency = unseen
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
        # A frame that forces a release can never also press: a PINCH_START
        # on an emergency frame (e.g. the new control hand's pinch starting
        # on the very frame ownership switches, or any pinch while the real
        # driver is disabled) is dropped, not turned into UP-then-DOWN --
        # which would leave the OS button held while this Session believed
        # it was up. The pinch itself stays held; its next frames are HOLD,
        # which never presses, so it has to be released and made again.
        button_action = action
        right_button_action = middle_action
        if emergency_info.triggered or unseen:
            if button_action is Action.PINCH_START:
                button_action = Action.NONE
            if right_button_action is Action.PINCH_START:
                right_button_action = Action.NONE

        # A pinch that starts on landmarks that are only remembered presses nothing:
        # the index waits in TwoHands, the others are dropped here.
        if control_bridged and right_button_action is Action.PINCH_START:
            right_button_action = Action.NONE

        # A button that is down belongs to a pinch. If the control hand holds none and
        # none is ending on this frame, the pinch went with a hand that is no longer
        # the control hand (a new name the gesture engine did not follow), and nobody
        # would ever release it.
        left_orphaned = _is_orphaned(reading.pinch_state if reading else "", action)
        right_orphaned = _is_orphaned(
            reading.middle_pinch_state if reading else "", right_button_action
        )

        # mouse_buttons (T26) governs the buttons only, never cursor movement.
        button_active = (
            self._capabilities is None
            or self._capabilities.is_enabled(Capability.MOUSE_BUTTONS)
        )

        if self._button is not None and not button_active:
            # mouse_buttons is off.  Run no button logic at all -- a pinch
            # made while buttons are off must not perturb the button state
            # machine or the double-click history, so re-enabling starts
            # clean.  The one exception is safety: a button already held when
            # the capability is revoked is released immediately, exactly like
            # any other emergency, so it can never leave a click or a drag
            # stuck.
            if self._button.is_down:
                _force_release(self._button, self._clicks)
                emergency = "mouse_buttons disabled"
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
                self._button.is_down and (emergency_info.triggered or left_orphaned)
            )

            if emergency_triggered:
                # Best-effort UP exactly once, then force the controller UP.
                _force_release(self._button, self._clicks)
                emergency = emergency_info.reason or "pinch lost"
                self._current_click_state = 1
                # Report the state the release left, not the pre-release DOWN.
                button_state = self._button.state.value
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
                emergency = emergency or "mouse_buttons disabled"
            right_button_state = self._right_button.state.value

        elif self._right_button is not None:
            right_frame: ButtonDecision = self._right_button.on_action(
                action=right_button_action, now=t, position=cursor_position
            )
            right_button_event = right_frame.event.value
            right_button_state = right_frame.state.value
            right_down_age_ms = right_frame.down_age_ms

            if self._right_button.is_down and (emergency_info.triggered or right_orphaned):
                _force_release(self._right_button, None)
                emergency = emergency or emergency_info.reason or "pinch lost"
                right_button_state = self._right_button.state.value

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
                scroll_pose_active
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
        if (
            self._two_hands is not None
            and len(hands) == 2
            and 0.0 <= t - self._both_at <= config.HAND_DROPOUT_GRACE_SECONDS
        ):
            # Losing one of two for a moment must not change what the other one means.
            self._held_labels.update(h.handedness for h in hands)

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
            interaction="GRIP" if grip.holding else self._interaction(cursor, index_held),
            grip=grip,
            must_open=self._must_open,
            index_dragging=self._index_dragging,
            pinch_travel_points=pinch_travel_points,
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
            fist_now=reading.fist_now if reading is not None else False,
        )

    def _swap_hands(self) -> None:
        """The names of the two hands were wrong until now."""
        other = {"LEFT": "RIGHT", "RIGHT": "LEFT"}
        self._engine.swap_hands()
        self._controller.rebaseline()
        self._last_hand_by_label = {other[k]: v for k, v in self._last_hand_by_label.items()}
        self._last_seen_t = {other[k]: v for k, v in self._last_seen_t.items()}
        self._held_labels = {other[k] for k in self._held_labels}

    def _clear_pinch_travel(self) -> None:
        self._pinch_origin = None
        self._pinch_label = None
        self._index_dragging = False

    def _update_pinch_travel(
        self, index_held: bool, control: str, cursor: CursorSnapshot, t: float
    ) -> float:
        """Decide whether the held index pinch is a click or a drag.

        It is a drag, until it ends, once the cursor has moved further than
        CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS since the pinch took hold --
        the line the double-click logic already draws between a click and a
        drag -- or once it has been held PINCH_INDEX_CLICK_MAX_HOLD_SECONDS.
        Measured on the virtual cursor and the caller's clock, so virtual
        and real mode decide identically.
        """
        ownership_switch = (
            cursor.movement_state == "HAND_SWITCH"
            and cursor.last_switch_reason == "OWNERSHIP_SWITCH"
        )
        if not index_held or not cursor.active or ownership_switch:
            # A genuinely different hand taking over had its button released;
            # its own pinch starts fresh bookkeeping on the next frame.
            self._clear_pinch_travel()
            return 0.0
        if self._pinch_origin is None:
            self._pinch_origin = cursor.position
            self._pinch_since = t
            self._pinch_label = control
            self._index_dragging = False
        elif self._pinch_label != control:
            # Still held under a new label with no ownership switch: a
            # LEFT/RIGHT flip of the same hand, whose pinch the gesture
            # engine carried over. The drag status goes with it.
            self._pinch_label = control
        if t - self._pinch_since >= config.PINCH_INDEX_CLICK_MAX_HOLD_SECONDS:
            self._index_dragging = True
        origin, here = self._pinch_origin, cursor.position
        if origin is None or here is None:
            return 0.0
        travel = (
            ((here.x - origin.x) ** 2 + (here.y - origin.y) ** 2) ** 0.5
            * config.CURSOR_REAL_POINTS_PER_UNIT
        )
        if travel > config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS:
            self._index_dragging = True
        return travel

    def _interaction(self, cursor: CursorSnapshot, index_held: bool) -> str:
        if not cursor.active:
            return "NO_HAND"
        if index_held or (self._button is not None and self._button.is_down):
            return "PRESSED"
        if self._controller.clutch_active:
            return "CLUTCH"
        return "TRACKING"
