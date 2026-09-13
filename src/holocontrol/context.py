"""Slow context signals derived from face expression coefficients (T30).

Attention, fatigue and expression change over seconds and minutes, not
frames, so every signal here is a smoothed estimate over a window with an
explicit confidence.  A momentary blink is not fatigue and a single frame of
a raised brow is not surprise.

Advisory only.  Nothing in this module may influence an OS event; expression
inference is far less reliable than pinch detection, and acting on it would
produce behaviour the user cannot predict.  The gesture, cursor and platform
packages must not import this module (enforced by
tests/test_context.py::test_no_gesture_cursor_or_platform_module_imports_context).

Pure: it takes readings and elapsed time as arguments and holds no clock.

Fatigue here is a coarse heuristic from blink rate and eye-openness trend,
nothing more -- it is not a medical or safety signal, and this module never
calls it "drowsiness".
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from holocontrol import config
from holocontrol.vision.face_tracker import FaceReading

ATTENTION_PRESENT = "PRESENT"
ATTENTION_AWAY = "AWAY"
ATTENTION_UNKNOWN = "UNKNOWN"

FATIGUE_LOW = "LOW"
FATIGUE_ELEVATED = "ELEVATED"
FATIGUE_UNKNOWN = "UNKNOWN"

EXPRESSION_NEUTRAL = "NEUTRAL"
EXPRESSION_SMILE = "SMILE"
EXPRESSION_FROWN = "FROWN"
EXPRESSION_SURPRISE = "SURPRISE"
EXPRESSION_SQUINT = "SQUINT"

_EXPRESSION_GROUPS: dict[str, tuple[str, ...]] = {
    EXPRESSION_SMILE: ("mouthSmileLeft", "mouthSmileRight"),
    EXPRESSION_FROWN: ("browDownLeft", "browDownRight", "mouthFrownLeft", "mouthFrownRight"),
    EXPRESSION_SURPRISE: ("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "jawOpen"),
    EXPRESSION_SQUINT: ("eyeSquintLeft", "eyeSquintRight"),
}


@dataclass(frozen=True)
class ContextSnapshot:
    attention: str
    attention_seconds: float
    fatigue: str
    blink_rate_per_minute: float
    eye_openness_trend: float
    expression: str
    expression_score: float
    confidence: float
    """0..1, low until the windows have filled."""


@dataclass(frozen=True)
class ContextEvent:
    kind: str
    """"attention_lost" / "attention_regained" / "fatigue_elevated" /
    "fatigue_low" / "expression_changed"."""
    detail: str
    t: float


@dataclass
class _BlinkState:
    left_closed: bool = False
    right_closed: bool = False


class ContextTracker:
    """Pure, stateful accumulator: feed it readings, get snapshots + events.

    One instance per session (or per face, if that is ever needed); it
    holds no clock -- every method takes ``t``/``dt`` from the caller.
    """

    def __init__(self) -> None:
        self._attention_state = ATTENTION_UNKNOWN
        self._attention_state_since = 0.0
        self._away_elapsed = 0.0

        self._blink_times: deque[float] = deque()
        self._openness_samples: deque[tuple[float, float]] = deque()
        self._blink_state = _BlinkState()
        self._window_start_t: float | None = None
        self._fatigue_committed = FATIGUE_UNKNOWN
        self._fatigue_pending: str | None = None
        self._fatigue_pending_since = 0.0
        self._has_ever_had_face = False

        self._expression_smoothed: dict[str, float] = dict.fromkeys(_EXPRESSION_GROUPS, 0.0)
        self._expression_has_history = False
        self._expression_committed = EXPRESSION_NEUTRAL
        self._expression_committed_score = 0.0
        self._expression_pending: str | None = None
        self._expression_pending_since = 0.0

    def update(
        self, face: FaceReading | None, t: float, dt: float
    ) -> tuple[ContextSnapshot, list[ContextEvent]]:
        events: list[ContextEvent] = []
        present = face is not None and face.present

        events.extend(self._update_attention(face, present, t, dt))
        if present and face is not None:
            self._has_ever_had_face = True
            self._update_fatigue_samples(face, t)
        events.extend(self._update_fatigue_commit(t))
        expression, expression_score = self._update_expression(face, present)
        events.extend(self._commit_expression(expression, expression_score, t))

        blink_rate, openness_trend, fatigue_confidence = self._fatigue_metrics(t)

        confidence = fatigue_confidence if present else (fatigue_confidence * 0.5)

        snapshot = ContextSnapshot(
            attention=self._attention_state,
            attention_seconds=self._attention_state_since,
            fatigue=self._fatigue_committed,
            blink_rate_per_minute=blink_rate,
            eye_openness_trend=openness_trend,
            expression=self._expression_committed,
            expression_score=self._expression_committed_score,
            confidence=confidence,
        )
        return snapshot, events

    # -- attention --------------------------------------------------------

    def _update_attention(
        self, face: FaceReading | None, present: bool, t: float, dt: float
    ) -> list[ContextEvent]:
        events: list[ContextEvent] = []
        if not present:
            if self._attention_state != ATTENTION_UNKNOWN:
                self._attention_state = ATTENTION_UNKNOWN
                self._attention_state_since = 0.0
            else:
                self._attention_state_since += dt
            self._away_elapsed = 0.0
            return events

        assert face is not None
        looking = (
            abs(face.head_yaw) <= config.CONTEXT_ATTENTION_MAX_YAW_DEGREES
            and abs(face.head_pitch) <= config.CONTEXT_ATTENTION_MAX_PITCH_DEGREES
            and (face.eye_openness_left + face.eye_openness_right) / 2.0
            >= config.CONTEXT_ATTENTION_MIN_EYE_OPENNESS
        )

        if self._attention_state == ATTENTION_UNKNOWN:
            # First real frame after no face: absence of a face is not
            # evidence of inattention, so start PRESENT rather than
            # inheriting any prior AWAY history, and let the normal
            # away-debounce take over from here if they are not looking.
            self._attention_state = ATTENTION_PRESENT
            self._attention_state_since = 0.0
            self._away_elapsed = 0.0 if looking else dt
            return events

        if self._attention_state == ATTENTION_PRESENT:
            if looking:
                self._away_elapsed = 0.0
                self._attention_state_since += dt
            else:
                self._away_elapsed += dt
                if self._away_elapsed >= config.CONTEXT_ATTENTION_AWAY_SECONDS:
                    self._attention_state = ATTENTION_AWAY
                    self._attention_state_since = 0.0
                    self._away_elapsed = 0.0
                    events.append(ContextEvent("attention_lost", "looked away", t))
                else:
                    self._attention_state_since += dt
        else:  # AWAY
            if looking:
                self._attention_state = ATTENTION_PRESENT
                self._attention_state_since = 0.0
                self._away_elapsed = 0.0
                events.append(ContextEvent("attention_regained", "looking at screen", t))
            else:
                self._attention_state_since += dt
        return events

    # -- fatigue ------------------------------------------------------------

    def _update_fatigue_samples(self, face: FaceReading, t: float) -> None:
        if self._window_start_t is None:
            self._window_start_t = t

        left_closed = face.blendshapes.get("eyeBlinkLeft", 0.0) > config.CONTEXT_BLINK_THRESHOLD
        right_closed = face.blendshapes.get("eyeBlinkRight", 0.0) > config.CONTEXT_BLINK_THRESHOLD
        # A blink is a rising edge (was open, now closed) on either eye, not
        # every frame the eye stays closed -- a blink held for many frames
        # must still count as exactly one.
        if (left_closed and not self._blink_state.left_closed) or (
            right_closed and not self._blink_state.right_closed
        ):
            self._blink_times.append(t)
        self._blink_state.left_closed = left_closed
        self._blink_state.right_closed = right_closed

        mean_openness = (face.eye_openness_left + face.eye_openness_right) / 2.0
        self._openness_samples.append((t, mean_openness))

        window = config.CONTEXT_FATIGUE_WINDOW_SECONDS
        while self._blink_times and t - self._blink_times[0] > window:
            self._blink_times.popleft()
        while self._openness_samples and t - self._openness_samples[0][0] > window:
            self._openness_samples.popleft()

    def _fatigue_metrics(self, t: float) -> tuple[float, float, float]:
        window = config.CONTEXT_FATIGUE_WINDOW_SECONDS
        if self._window_start_t is None:
            return 0.0, 0.0, 0.0

        elapsed = min(window, t - self._window_start_t)
        confidence = max(0.0, min(1.0, elapsed / window))

        blink_rate = (len(self._blink_times) / window) * 60.0 if window > 0 else 0.0

        trend = 0.0
        if len(self._openness_samples) >= 2:
            (t0, v0), (t1, v1) = self._openness_samples[0], self._openness_samples[-1]
            span = t1 - t0
            if span > 1e-6:
                trend = (v1 - v0) / span

        return blink_rate, trend, confidence

    def _update_fatigue_commit(self, t: float) -> list[ContextEvent]:
        events: list[ContextEvent] = []
        if not self._has_ever_had_face:
            return events

        blink_rate, _trend, _confidence = self._fatigue_metrics(t)
        proposed = FATIGUE_ELEVATED if blink_rate > config.CONTEXT_BLINK_RATE_ELEVATED else FATIGUE_LOW

        if proposed == self._fatigue_committed:
            self._fatigue_pending = None
            return events

        if self._fatigue_pending != proposed:
            self._fatigue_pending = proposed
            self._fatigue_pending_since = t
            return events

        if t - self._fatigue_pending_since >= config.CONTEXT_EVENT_DEBOUNCE_SECONDS:
            self._fatigue_committed = proposed
            self._fatigue_pending = None
            kind = "fatigue_elevated" if proposed == FATIGUE_ELEVATED else "fatigue_low"
            events.append(ContextEvent(kind, f"blink rate {blink_rate:.1f}/min", t))
        return events

    # -- expression -----------------------------------------------------

    def _update_expression(
        self, face: FaceReading | None, present: bool
    ) -> tuple[str, float]:
        if not present:
            assert face is None or not face.present
            return EXPRESSION_NEUTRAL, 0.0
        assert face is not None

        alpha = config.EMA_ALPHA
        for name, members in _EXPRESSION_GROUPS.items():
            raw = sum(face.blendshapes.get(m, 0.0) for m in members) / len(members)
            if not self._expression_has_history:
                self._expression_smoothed[name] = raw
            else:
                self._expression_smoothed[name] = (
                    alpha * raw + (1 - alpha) * self._expression_smoothed[name]
                )
        self._expression_has_history = True

        ranked = sorted(self._expression_smoothed.items(), key=lambda kv: kv[1], reverse=True)
        winner, winner_score = ranked[0]
        runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = winner_score - runner_up_score

        if winner_score < config.CONTEXT_EXPRESSION_MIN_SCORE or margin < config.CONTEXT_EXPRESSION_MIN_MARGIN:
            return EXPRESSION_NEUTRAL, 0.0
        return winner, winner_score

    def _commit_expression(self, proposed: str, score: float, t: float) -> list[ContextEvent]:
        events: list[ContextEvent] = []
        if proposed == self._expression_committed:
            self._expression_pending = None
            self._expression_committed_score = score
            return events

        if self._expression_pending != proposed:
            self._expression_pending = proposed
            self._expression_pending_since = t
            return events

        if t - self._expression_pending_since >= config.CONTEXT_EVENT_DEBOUNCE_SECONDS:
            self._expression_committed = proposed
            self._expression_committed_score = score
            self._expression_pending = None
            events.append(ContextEvent("expression_changed", proposed, t))
        return events
