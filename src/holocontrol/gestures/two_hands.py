"""Two hands: the helper takes a window, the lead carries or throws it, both stretch it.

What the gestures mean and why: docs/superpowers/specs/2026-12-23-two-hands-design.md.

Pure: hands, readings and times in, motion out. It knows of no window; whoever
shows or moves one adds up the motion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

from holocontrol import config
from holocontrol.cursor.anchor import get_anchor
from holocontrol.cursor.filters import OneEuroFilter
from holocontrol.cursor.motion import MotionShaper
from holocontrol.gestures.types import Action, GestureReading
from holocontrol.vision.landmarks import MIDDLE_FINGER_MCP, WRIST, Hand

IDLE = "IDLE"
MOVE = "MOVE"
"""The helper holds it, the lead's cursor carries it."""
STRETCH = "STRETCH"
"""Both hold it."""

LEFT, RIGHT, UP, DOWN = "LEFT", "RIGHT", "UP", "DOWN"
"""Where a window is thrown."""

_HELD = ("PINCHED", "HOLD", "RELEASING")
_OTHER = {"LEFT": "RIGHT", "RIGHT": "LEFT"}


@dataclass(frozen=True)
class Swing:
    """How the lead moved when the helper let go."""

    speed: float = 0.0
    """Hand sizes per second (see ``config.TWO_HANDS_THROW_SPEED``)."""
    where: str = ""
    """The direction it was mostly in, if it moved at all."""
    straight: float = math.inf
    """So many times further along than across."""
    steady: float = 0.0
    """The slower of its two best neighbouring steps, in the same unit as ``speed``."""

    @property
    def thrown(self) -> str:
        if (
            self.speed < config.TWO_HANDS_THROW_SPEED
            or self.steady < config.TWO_HANDS_THROW_STEP_SHARE * config.TWO_HANDS_THROW_SPEED
            or self.straight < config.TWO_HANDS_THROW_STRAIGHT
        ):
            return ""
        return self.where


@dataclass(frozen=True)
class GripFrame:
    """What the two hands did in one frame."""

    state: str = IDLE
    number: int = 0
    """Counts the grips. A new number: take what is under the cursor now."""
    dx: float = 0.0
    dy: float = 0.0
    """Motion since the last frame, in the cursor's units."""
    scale: float = 1.0
    """Growth since the last frame."""
    turn: float = 0.0
    """Radians since the last frame, clockwise as seen: both hands turn it like a wheel."""
    lead_action: Action = Action.NONE
    """The lead's index pinch as the button may see it."""
    lead_pressing: bool = False
    """The button has been told of the pinch the lead holds."""
    note: str = ""
    """Why a pinch of the helper took nothing."""
    thrown: str = ""
    """Only on the frame in which the grip ends: the lead was swinging that way."""
    ended: str = ""
    """Only on that frame too: why it ended."""
    swing: Swing | None = None
    """And how the lead moved, if the helper was seen to let go."""
    allowed: bool = True
    """False: windows may not be touched at all. What is still under way has to stop."""

    @property
    def holding(self) -> bool:
        return self.state != IDLE

    @property
    def outcome(self) -> str:
        """For the preview, on the frame in which the grip ends: what became of it."""
        if self.thrown and self.swing is not None:
            return f"THROWN {self.thrown}, speed {self.swing.speed:.1f}"
        if self.swing is not None:
            why = ", slanting" if self.swing.straight < config.TWO_HANDS_THROW_STRAIGHT else ""
            return f"LET GO, speed {self.swing.speed:.1f} (thrown from {config.TWO_HANDS_THROW_SPEED:g}){why}"
        return f"GRIP ENDED: {self.ended}" if self.ended else ""


class HandNames:
    """Which hand is which, frame after frame.

    The detector takes a hand for the other one now and then, for a frame or for
    long. With one hand that hardly matters; with two it would turn the helper's grip
    into a click. So hands keep the name of the place they were last seen at, and only
    when the detector keeps saying otherwise is it believed.

    With one hand in view and no second one just before, the detector's name is passed
    on as it is.
    """

    def __init__(self) -> None:
        self._places: dict[str, tuple[float, float]] = {}
        self._seen_at: dict[str, float] = {}
        self._both_at = -math.inf
        self._against = 0
        """Frames in a row in which the detector named them the other way round."""

    @property
    def disputed(self) -> bool:
        return self._against > 0

    def update(self, hands: list[Hand], t: float, may_swap: bool) -> tuple[list[Hand], bool]:
        """The hands with their names, and whether the names have just been exchanged:
        whatever is remembered by name then belongs to the other one."""
        if t < self._both_at or any(t < at for at in self._seen_at.values()):
            self.__init__()  # type: ignore[misc]  # the clock was set back
        if len(hands) == 2 and _is_one_hand(*hands):
            known = [h for h in hands if h.handedness in self._places] or hands
            hands = [max(known, key=lambda h: h.score)]
        swapped = False
        if len(hands) == 2:
            named = self._name_two(hands, t)
            said = {h.handedness for h in hands}
            # Two hands by the same name say nothing, so they end a row as well.
            against = len(said) == 2 and named[0].handedness != hands[0].handedness
            self._against = self._against + 1 if against else 0
            if self._against >= config.TWO_HANDS_BELIEVE_FRAMES and may_swap:
                named, swapped, self._against = list(hands), True, 0
            hands, self._both_at = named, t
        elif len(hands) == 1 and t - self._both_at <= config.TWO_HANDS_MEMORY_SECONDS:
            hands = [self._name_one(hands[0])]
        elif t - self._both_at > config.TWO_HANDS_MEMORY_SECONDS:
            self._against = 0
        for hand in hands:
            wrist = hand.points[WRIST]
            self._places[hand.handedness], self._seen_at[hand.handedness] = (wrist.x, wrist.y), t
        return hands, swapped

    def _name_two(self, hands: list[Hand], t: float) -> list[Hand]:
        a, b = hands
        at = [(h.points[WRIST].x, h.points[WRIST].y) for h in hands]
        before = {
            name: place for name, place in self._places.items()
            if t - self._seen_at[name] <= config.TWO_HANDS_MEMORY_SECONDS
        }
        both_known = len(before) == 2 and t - self._both_at <= config.TWO_HANDS_MEMORY_SECONDS
        if both_known:
            left, right = before["LEFT"], before["RIGHT"]
            as_left_right = math.dist(at[0], left) + math.dist(at[1], right)
            as_right_left = math.dist(at[0], right) + math.dist(at[1], left)
            # Hands that cross are close to both places: then the names decide, if they can.
            if abs(as_left_right - as_right_left) > config.TWO_HANDS_LABEL_MARGIN:
                names = ("LEFT", "RIGHT") if as_left_right < as_right_left else ("RIGHT", "LEFT")
                return [_named(a, names[0]), _named(b, names[1])]
        elif before:
            # One was here already and keeps its name; the other one is new.
            known = max(before, key=lambda name: self._seen_at[name])
            nearer = math.dist(at[1], before[known]) - math.dist(at[0], before[known])
            if a.handedness == b.handedness or abs(nearer) > config.TWO_HANDS_LABEL_MARGIN:
                names = (known, _OTHER[known]) if nearer >= 0.0 else (_OTHER[known], known)
                return [_named(a, names[0]), _named(b, names[1])]
        if a.handedness != b.handedness:
            return hands
        # Both called the same out of nowhere: the surer one keeps the name.
        if a.score >= b.score:
            return [a, _named(b, _OTHER[a.handedness])]
        return [_named(a, _OTHER[b.handedness]), b]

    def _name_one(self, hand: Hand) -> Hand:
        """One of two is left: the one that was here."""
        if len(self._places) < 2:
            return hand
        at = (hand.points[WRIST].x, hand.points[WRIST].y)
        nearer = math.dist(at, self._places["RIGHT"]) - math.dist(at, self._places["LEFT"])
        if abs(nearer) <= config.TWO_HANDS_LABEL_MARGIN:
            return hand
        return _named(hand, "LEFT" if nearer > 0.0 else "RIGHT")


def _is_one_hand(a: Hand, b: Hand) -> bool:
    """Two hands may touch, but not lie in the same place finger for finger."""
    apart = sum(math.hypot(p.x - q.x, p.y - q.y) for p, q in zip(a.points, b.points, strict=True))
    return apart / len(a.points) < config.TWO_HANDS_ONE_HAND * max(_size(a), _size(b))


def _named(hand: Hand, name: str) -> Hand:
    return hand if hand.handedness == name else replace(hand, handedness=name)


class _Press:
    """Holds the lead's pinch back while it could still become a grip."""

    def __init__(self) -> None:
        self.waiting_since: float | None = None
        self.passed = False
        """The button has been told of the present pinch."""
        self._swallowed = False
        self.owes_release = False

    @property
    def is_free(self) -> bool:
        """Whether the lead's fingers may still take part in a grip."""
        return not self.passed and not self.owes_release

    def swallow(self) -> None:
        self.waiting_since, self._swallowed = None, True

    def update(
        self, action: Action, held: bool, may_wait: bool, t: float,
        *, sure: bool = True, seen: bool = True,
    ) -> Action:
        """``sure``: that this is the lead's hand at all. ``seen``: that it is in view,
        and not only remembered for a moment. Nothing is let through without both."""
        if self.owes_release:
            # The click was over before it was let through: now the second half.
            self.owes_release = False
            if action is Action.PINCH_START:
                self.waiting_since = t
            return Action.PINCH_RELEASE
        if action is Action.PINCH_START:
            self._swallowed = False
            if may_wait or not (sure and seen):
                self.waiting_since = t
                return Action.NONE
            self.passed = True
            return action
        if not held and action is not Action.PINCH_RELEASE:
            # Open, lost, or ended without a release.
            self.waiting_since, self._swallowed, self.passed = None, False, False
            return action
        if self._swallowed:
            self._swallowed = held
            return Action.NONE
        if self.waiting_since is not None:
            if not (sure and seen):
                if action is Action.PINCH_RELEASE:
                    self.waiting_since = None
                return Action.NONE
            if action is Action.PINCH_RELEASE:
                self.waiting_since, self.owes_release = None, True
                return Action.PINCH_START
            if t - self.waiting_since < config.TWO_HANDS_WAIT_SECONDS:
                return Action.NONE
            self.waiting_since, self.passed = None, True
            return Action.PINCH_START
        if action is Action.PINCH_RELEASE:
            self.passed = False
        return action


class _Track:
    """One hand's place, smoothed as the cursor's is."""

    def __init__(self) -> None:
        self._x = OneEuroFilter(config.CURSOR_MIN_CUTOFF, config.CURSOR_BETA, config.CURSOR_D_CUTOFF)
        self._y = OneEuroFilter(config.CURSOR_MIN_CUTOFF, config.CURSOR_BETA, config.CURSOR_D_CUTOFF)
        self.at: tuple[float, float] | None = None
        self.leapt = False
        self._raw: tuple[float, float] | None = None
        self._waited = 0.0
        """Seconds since it was last seen, before the present frame."""

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()
        self.at = self._raw = None
        self._waited = 0.0

    def missed(self, dt: float) -> None:
        """One of the hands is not in view. It is waited for, not started again."""
        self._waited += dt

    def update(self, hand: Hand, dt: float) -> tuple[float, float]:
        """Motion since the last frame; none on the first, after a leap, and when it has
        just come back: what is carried does not jump after it."""
        came_back, dt, self._waited = self._waited > 0.0, dt + self._waited, 0.0
        anchor = get_anchor(hand.points, config.CURSOR_ANCHOR_MODE)
        self.leapt = anchor is None
        if anchor is None:
            self.reset()
            return 0.0, 0.0
        raw = (anchor.x, anchor.y)
        far = min(config.CURSOR_OUTLIER_MAX_JUMP, config.TWO_HANDS_MAX_SPEED * max(dt, 1e-3))
        if self._raw is not None and math.dist(raw, self._raw) > far:
            self.reset()
            self.leapt = True
        self._raw = raw
        if came_back:
            self._x.reset()  # or it would glide after the hand
            self._y.reset()
        before, self.at = self.at, (self._x.update(raw[0], dt), self._y.update(raw[1], dt))
        if before is None or came_back:
            return 0.0, 0.0
        dx, dy = self.at[0] - before[0], self.at[1] - before[1]
        return (0.0, 0.0) if math.hypot(dx, dy) < config.CURSOR_DEAD_ZONE else (dx, dy)


class _Swing:
    """How fast the lead swings, and where to. By the hand itself: the cursor stops at the
    edge of the screen. In hand sizes, so that it does not matter how far away one sits."""

    def __init__(self) -> None:
        self._trail: list[tuple[float, float, float]] = []
        self._raw: tuple[float, float] | None = None
        self._raw_at = 0.0
        self._opening_since: float | None = None

    def reset(self) -> None:
        self._trail.clear()
        self._raw = self._opening_since = None

    def update(self, lead: Hand | None, frozen: bool, opening: bool, t: float) -> None:
        """``lead``: ``None`` while it is not in view. A fast hand is missed now and then;
        when it is back, the way it went meanwhile counts. ``frozen``: a fist takes the
        hand back, that is no swing. ``opening``: the helper's fingers have begun to let
        go."""
        if not opening:
            self._opening_since = None
        elif self._opening_since is None:
            self._opening_since = t
        if self._trail and t <= self._trail[-1][0]:
            self._trail.clear()  # the clock was set back
            self._raw = None
        if lead is None:
            return
        anchor, size = get_anchor(lead.points, config.CURSOR_ANCHOR_MODE), _size(lead)
        if anchor is None or size <= 0.0:
            self._trail.clear()
            return
        raw, before, dt = (anchor.x, anchor.y), self._raw, t - self._raw_at
        self._raw, self._raw_at = raw, t
        if before is None:
            return
        far = min(config.CURSOR_OUTLIER_MAX_JUMP, config.TWO_HANDS_MAX_SPEED * max(dt, 1e-3))
        if frozen or math.dist(raw, before) > far or dt > config.HAND_DROPOUT_GRACE_SECONDS + 0.05:
            self._trail.clear()  # found in another place, or too long ago
            return
        x, y = (raw[0] - before[0]) / size, (raw[1] - before[1]) / size
        if not self._trail:
            self._trail.append((t - dt, 0.0, 0.0))
        _, sum_x, sum_y = self._trail[-1]
        self._trail.append((t, sum_x + x, sum_y + y * config.TWO_HANDS_UPRIGHT_SHARE))
        self._trail = [p for p in self._trail if t - p[0] <= 1.0]

    def judge(self, t: float) -> Swing:
        opened = self._opening_since if self._opening_since is not None else t
        since = opened - config.TWO_HANDS_THROW_LOOK_BACK
        # And the one before those: the way into the first of them counts too.
        first = max((i for i, p in enumerate(self._trail) if p[0] < since), default=0)
        recent = self._trail[first:]
        best, dx, dy = 0.0, 0.0, 0.0
        for i, (t0, x0, y0) in enumerate(recent):
            for t1, x1, y1 in recent[i + 1 :]:
                if t1 - t0 < config.TWO_HANDS_THROW_SECONDS - 1e-6:
                    continue
                speed = math.hypot(x1 - x0, y1 - y0) / (t1 - t0)
                if speed > best:
                    best, dx, dy = speed, x1 - x0, y1 - y0
                break
        if best <= 0.0:
            return Swing()
        # A single hand found in the wrong place looks fast as well, once there or once
        # back. A swing is fast twice running, the same way.
        steps = [
            ((b[1] - a[1]) * dx + (b[2] - a[2]) * dy) / math.hypot(dx, dy) / (b[0] - a[0])
            for a, b in pairwise(recent)
        ]
        steady = max((min(a, b) for a, b in pairwise(steps)), default=0.0)
        # Whoever stopped just then has put it down there, however fast they came.
        at_opening = [v for v, (_, b) in zip(steps, pairwise(recent), strict=True) if b[0] <= opened + 1e-6]
        if at_opening and at_opening[-1] < config.TWO_HANDS_THROW_GOING_SHARE * best:
            steady = 0.0
        if abs(dx) > abs(dy):
            where = LEFT if dx < 0.0 else RIGHT
        else:
            where = UP if dy < 0.0 else DOWN
        along, across = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        return Swing(best, where, along / across if across > 0.0 else math.inf, max(0.0, steady))


class TwoHands:
    """Call ``update`` once per frame, after the cursor's own update."""

    def __init__(self) -> None:
        self._press = _Press()
        self._shaper = MotionShaper()
        self._lead_track, self._helper_track = _Track(), _Track()
        self._state, self._number = IDLE, 0
        self._lead: str | None = None
        self._helper_held = False
        self._both_at = -math.inf
        """When both hands were last in view."""
        self._apart: float | None = None
        """Distance between the hands on the last frame, in hand sizes."""
        self._apart_first: float | None = None
        self._stretching = False
        self._angle: float | None = None
        """Of the line between the hands on the last frame."""
        self._turned = 0.0
        self._turning = False
        self._swing = _Swing()

    @property
    def holding(self) -> bool:
        return self._state != IDLE

    def reset(self) -> None:
        """Forget the hands. The grips are counted on, so that none has a number twice."""
        number = self._number
        self.__init__()  # type: ignore[misc]
        self._number = number

    def forget_press(self) -> None:
        """A pinch held back, or a click not yet handed on whole, is not made up for: too
        much time has passed since it was seen."""
        self._press = _Press()

    def let_go(self) -> None:
        """Drop everything, at once. A pinch still held takes part in nothing more."""
        self._state = IDLE
        self._still()

    def update(
        self,
        hands: list[Hand],
        readings: Mapping[str, GestureReading],
        lead: str,
        t: float,
        dt: float,
        *,
        cursor_delta: tuple[float, float],
        lead_active: bool,
        button_down: bool,
        lead_frozen: bool = False,
        bridged: tuple[str, ...] = (),
        disputed: bool = False,
    ) -> GripFrame:
        """``bridged``: hands not in view at the moment, only remembered. ``disputed``:
        the names of the hands are in doubt. ``lead_frozen``: a fist holds the cursor."""
        by_name = {h.handedness: h for h in hands}
        lead_hand, helper_hand = by_name.get(lead), by_name.get(_OTHER[lead])
        lead_reading, helper_reading = readings.get(lead), readings.get(_OTHER[lead])
        lead_held = lead_hand is not None and _is_held(lead_reading)
        helper_held = helper_hand is not None and _is_held(helper_reading)
        taken = helper_held and not self._helper_held
        self._helper_held = helper_held
        note = ""

        both = helper_hand is not None and lead_hand is not None
        if both and not bridged:
            self._both_at = t
        # One hand under a new name, with the old one still remembered, is not two.
        both = both and 0.0 <= t - self._both_at <= config.HAND_DROPOUT_GRACE_SECONDS
        if (
            lead != config.CURSOR_PREFERRED_HAND
            and lead_reading is not None and lead_reading.action is Action.PINCH_START
            and 0.0 <= t - self._both_at < config.TWO_HANDS_MEMORY_SECONDS
        ):
            # The helper has the cursor only because the other hand was lost for a
            # moment. Its pinch was meant to take a window, not to click.
            self._press.swallow()
            lead_reading = replace(lead_reading, action=Action.PINCH_HOLD)
        thrown, ended, swing = "", "", None
        if self.holding and (
            not helper_held or lead_hand is None or not lead_active or lead != self._lead
        ):
            ended = (
                "helper lost" if helper_hand is None else "lead lost" if lead_hand is None
                else "the other hand leads now" if lead != self._lead
                else "output is off" if not lead_active else "let go"
            )
            if (
                self._state == MOVE and not helper_held and both and lead_active
                and lead == self._lead and _OTHER[lead] not in bridged and not disputed
                and helper_reading is not None and helper_reading.action is Action.PINCH_RELEASE
                and not helper_reading.fist_now
            ):
                # Really let go, by a hand in view. Losing sight of it throws nothing; the
                # lead may be missed just then, as fast as it is.
                assert lead_hand is not None
                self._swing.update(None if lead in bridged else lead_hand, lead_frozen, True, t)
                swing = self._swing.judge(t)
                thrown = swing.thrown
            self.let_go()
        if taken and not self.holding:
            if lead_hand is None or not lead_active:
                note = "show the other hand too"
            elif button_down or not self._press.is_free:
                note = "let go of the button first"
            else:
                self._state, self._lead = MOVE, lead
                self._number += 1
                self._still()

        if self.holding and (lead_held or self._press.waiting_since is not None):
            # Also a quick click that ends in the very frame the helper takes hold.
            self._press.swallow()
        action = lead_reading.action if lead_reading is not None else Action.NONE
        if self.holding and action is Action.PINCH_START:
            action = Action.NONE
        lead_action = self._press.update(
            action, lead_held, both, t,
            sure=not disputed, seen=lead not in bridged,
        )
        if not self.holding:
            return GripFrame(
                number=self._number, lead_action=lead_action,
                lead_pressing=self._press.passed or self._press.owes_release, note=note,
                thrown=thrown, ended=ended, swing=swing,
            )

        state = STRETCH if lead_held else MOVE
        if state != self._state:
            self._state = state
            self._still()
        dx, dy, scale, turn = 0.0, 0.0, 1.0, 0.0
        assert lead_hand is not None and helper_hand is not None
        if bridged:
            # One of them is not really in view: the window waits, and goes on from there.
            self._lead_track.missed(dt)
            self._helper_track.missed(dt)
            self._apart = self._angle = None
        elif state == MOVE:
            dx, dy = cursor_delta
        else:
            dx, dy, scale = self._both(lead_hand, helper_hand, cursor_delta, dt)
            turn = self._turn()
        if state == MOVE:
            self._swing.update(
                None if lead in bridged else lead_hand, lead_frozen,
                helper_reading is not None and helper_reading.pinch_state == "RELEASING", t,
            )
        return GripFrame(state, self._number, dx, dy, scale, turn, lead_action, note=note)

    def _still(self) -> None:
        """Begin from here: the next frame moves nothing."""
        self._lead_track.reset()
        self._helper_track.reset()
        self._apart = self._apart_first = None
        self._stretching = False
        self._angle, self._turned, self._turning = None, 0.0, False
        self._swing.reset()

    def _turn(self) -> float:
        a, b = self._lead_track.at, self._helper_track.at
        if a is None or b is None or self._apart is None or self._apart < config.TWO_HANDS_TURN_APART:
            self._angle = None  # too near each other to tell
            return 0.0
        now = math.atan2((b[1] - a[1]) * config.TWO_HANDS_UPRIGHT_SHARE, b[0] - a[0])
        before, self._angle = self._angle, now
        if before is None:
            return 0.0
        step = math.remainder(now - before, 2.0 * math.pi)
        if not self._turning:
            self._turned += step
            self._turning = abs(self._turned) >= config.TWO_HANDS_TURN_START
            return 0.0  # from here on, without the part until now
        return step

    def _both(
        self, lead: Hand, helper: Hand, cursor_delta: tuple[float, float], dt: float
    ) -> tuple[float, float, float]:
        self._lead_track.update(lead, dt)
        hx, hy = self._helper_track.update(helper, dt)
        if self._lead_track.leapt or self._helper_track.leapt:
            # Where it went is not known: begin again from here.
            self._still()
            return 0.0, 0.0, 1.0
        hx, hy = self._shaper.relative_delta(hx, hy, math.hypot(hx, hy) / max(dt, 1e-3))
        # The middle between the hands carries it.
        dx, dy = (cursor_delta[0] + hx) / 2.0, (cursor_delta[1] + hy) / 2.0

        a, b, size = self._lead_track.at, self._helper_track.at, (_size(lead) + _size(helper)) / 2.0
        if a is None or b is None or size <= 0.0:
            self._apart = None
            return dx, dy, 1.0
        # In hand sizes, so that leaning towards the camera does not enlarge anything.
        apart = max(config.TWO_HANDS_MIN_APART, math.dist(a, b) / size)
        before, self._apart = self._apart, apart
        if self._apart_first is None:
            self._apart_first = apart
        if before is None:
            return dx, dy, 1.0  # the first frame, or the first after a missed one
        if not self._stretching:
            assert self._apart_first is not None
            if abs(apart / self._apart_first - 1.0) < config.TWO_HANDS_STRETCH_START:
                return dx, dy, 1.0
            self._stretching = True  # from here on, without the part until now
            return dx, dy, 1.0
        most = config.TWO_HANDS_MAX_STEP
        return dx, dy, min(most, max(1.0 / most, apart / before))


def _is_held(reading: GestureReading | None) -> bool:
    return reading is not None and reading.pinch_state in _HELD


def _size(hand: Hand) -> float:
    wrist, middle = hand.points[WRIST], hand.points[MIDDLE_FINGER_MCP]
    return math.hypot(wrist.x - middle.x, wrist.y - middle.y)
