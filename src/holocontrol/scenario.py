"""Scripted landmark scenarios: camera-free regression tests for gesture feel.

A scenario is a short JSON description of an interaction ("hold an open
palm, then pinch twice close together").  ``generate_frames`` turns it into
the exact synthetic landmark stream that description implies,
``run_scenario`` feeds that stream through the *real* ``Session`` (gesture
engine, cursor controller, button state machine, double-click tracker) with
a fake cursor standing in for the OS, and compares the resulting event
timeline against the scenario's ``expect`` list.

Only perception (MediaPipe) is absent.  Everything below the landmark
boundary is the genuine pipeline, so this reaches exactly the timing and
threshold interactions where real bugs have lived -- deterministically,
with no camera and no hands.  See ``docs/analysis/DIGITAL_TESTING.md``.

Position semantics: ``at`` / ``to`` in a step are an (x, y) OFFSET in
normalized image units added to the synthetic hand's default built-in
layout, not an absolute screen position.  ``[0.0, 0.0]`` means "the
default, centered pose"; ``[0.1, 0.0]`` shifts the whole hand 0.1 units in
x.  This keeps the underlying pinch-contact geometry (which is exact and
depends only on ``thumb_gap``) completely independent of where the hand
sits on screen, while still producing real, measurable cursor deltas for
"move" and "drag" scenarios.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.app.session import Session
from holocontrol.gestures.types import Action
from holocontrol.synthetic import FingerStates, make_hand
from holocontrol.vision.landmarks import Hand, Point3D

# Thumb-index gap (normalized by hand scale) used for the "far" and "touch"
# ends of a pinch.  Matches the values already used throughout the test
# suite (tests/test_replay.py, tests/test_session.py) for consistency.
_FAR_GAP = 0.6
_TOUCH_GAP = 0.03


class ScenarioError(RuntimeError):
    """Raised for a malformed scenario file."""


@dataclass(frozen=True)
class ScenarioStep:
    op: str
    fields: dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    name: str
    fps: float
    hand: str
    steps: list[ScenarioStep]
    expect: list[dict[str, Any]]
    allow_extra: bool = False
    gate: bool = False
    """Run behind the activation gate (DISARMED -> ARMED -> ACTIVE). The
    timeline then also records ARMED / ACTIVATED / DISARMED events."""

    @classmethod
    def from_json(cls, text: str) -> Scenario:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScenarioError(f"invalid JSON: {exc}") from exc
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        try:
            name = data["name"]
            steps_raw = data["steps"]
            expect = data.get("expect", [])
        except KeyError as exc:
            raise ScenarioError(f"scenario is missing required key: {exc}") from exc
        steps = [ScenarioStep(op=s["op"], fields={k: v for k, v in s.items() if k != "op"})
                 for s in steps_raw]
        return cls(
            name=name,
            fps=float(data.get("fps", 30.0)),
            hand=data.get("hand", "RIGHT"),
            steps=steps,
            expect=expect,
            allow_extra=bool(data.get("allow_extra", False)),
            gate=bool(data.get("gate", False)),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> Scenario:
        return cls.from_json(Path(path).read_text())


def _translate_hand(hand: Hand, dx: float, dy: float) -> Hand:
    if dx == 0.0 and dy == 0.0:
        return hand
    points = tuple(Point3D(p.x + dx, p.y + dy, p.z) for p in hand.points)
    return Hand(points=points, handedness=hand.handedness, score=hand.score,
                world_landmarks=hand.world_landmarks)


def _pose_fingers(pose: str) -> FingerStates:
    if pose == "open_palm":
        return FingerStates(True, True, True, True)
    if pose == "fist":
        return FingerStates(False, False, False, False)
    raise ScenarioError(f"unknown pose: {pose!r} (expected 'open_palm' or 'fist')")


class _Generator:
    """Turns a Scenario's steps into a flat list of per-frame hand lists.

    Holds the running position (an (x, y) offset, see the module docstring)
    and a seeded RNG so jitter is reproducible for a given scenario name.
    """

    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self._pos = (0.0, 0.0)
        self._rng = random.Random(scenario.name)
        self._default_hand = scenario.hand

    def _jitter(self, amount: float | None) -> tuple[float, float]:
        if not amount:
            return (0.0, 0.0)
        return (self._rng.gauss(0.0, amount), self._rng.gauss(0.0, amount))

    def _hand_at(
        self,
        fingers: FingerStates,
        thumb_gap: float,
        pos: tuple[float, float],
        jitter: float | None = None,
        handedness: str | None = None,
    ) -> Hand:
        hand = make_hand(fingers, thumb_gap=thumb_gap, handedness=handedness or self._default_hand)
        jx, jy = self._jitter(jitter)
        return _translate_hand(hand, pos[0] + jx, pos[1] + jy)

    def frames(self) -> list[list[Hand]]:
        out: list[list[Hand]] = []
        for step in self._scenario.steps:
            out.extend(self._generate_step(step))
        return out

    def _generate_step(self, step: ScenarioStep) -> list[list[Hand]]:
        op = step.op
        f = step.fields
        if op == "hold":
            return self._gen_hold(f)
        if op == "move":
            return self._gen_move(f)
        if op == "pinch":
            return self._gen_pinch(f)
        if op == "wait":
            return self._gen_wait(f)
        if op == "lose_hand":
            return [[] for _ in range(int(f.get("frames", 1)))]
        if op == "switch_hand":
            return self._gen_switch_hand(f)
        raise ScenarioError(f"unknown step op: {op!r}")

    def _gen_hold(self, f: dict[str, Any]) -> list[list[Hand]]:
        pose = f.get("pose", "open_palm")
        n = int(f.get("frames", 1))
        jitter = f.get("jitter")
        at = f.get("at")
        if at is not None:
            self._pos = (float(at[0]), float(at[1]))
        fingers = _pose_fingers(pose)
        return [[self._hand_at(fingers, _FAR_GAP, self._pos, jitter)] for _ in range(n)]

    def _gen_move(self, f: dict[str, Any]) -> list[list[Hand]]:
        n = int(f.get("frames", 1))
        to = f.get("to")
        if to is None:
            raise ScenarioError("'move' step requires 'to'")
        pose = f.get("pose", "open_palm")
        jitter = f.get("jitter")
        fingers = _pose_fingers(pose)
        start = self._pos
        target = (float(to[0]), float(to[1]))
        out = []
        for i in range(n):
            t = (i + 1) / n
            pos = (start[0] + (target[0] - start[0]) * t, start[1] + (target[1] - start[1]) * t)
            out.append([self._hand_at(fingers, _FAR_GAP, pos, jitter)])
        self._pos = target
        return out

    def _gen_wait(self, f: dict[str, Any]) -> list[list[Hand]]:
        n = int(f.get("frames", 1))
        # A neutral hold at the current position.  wait does not resume an
        # in-progress pinch; use another 'pinch' step for that.
        fingers = _pose_fingers("open_palm")
        return [[self._hand_at(fingers, _FAR_GAP, self._pos)] for _ in range(n)]

    def _gen_switch_hand(self, f: dict[str, Any]) -> list[list[Hand]]:
        n = int(f.get("frames", 1))
        to = f.get("to")
        if to not in ("LEFT", "RIGHT"):
            raise ScenarioError("'switch_hand' requires 'to': 'LEFT' or 'RIGHT'")
        fingers = _pose_fingers("open_palm")
        return [
            [self._hand_at(fingers, _FAR_GAP, self._pos, handedness=to)]
            for _ in range(n)
        ]

    def _gen_pinch(self, f: dict[str, Any]) -> list[list[Hand]]:
        n_close = int(f.get("close_frames", 4))
        n_hold = int(f.get("hold_frames", 6))
        # 8, not 4: RELEASING needs PINCH_HOLD_EXIT_CONFIRM_FRAMES (2) frames
        # above EXIT plus PINCH_ACTION_CONFIRM_FRAMES (3, or 2 primed) more
        # non-contact frames before PINCH_RELEASE fires -- fewer than ~5-6
        # "open" frames can silently leave a scenario's pinch stuck HOLD.
        n_open = int(f.get("open_frames", 8))
        at = f.get("at")
        jitter = f.get("jitter")
        pos = (float(at[0]), float(at[1])) if at is not None else self._pos
        self._pos = pos

        flip_at = f.get("label_flip_at")
        flip_frames = int(f.get("label_flip_frames", 1))
        # Optional: MediaPipe loses the hand for a few frames mid-hold.
        dropout_at = f.get("dropout_at")
        dropout_frames = int(f.get("dropout_frames", 1))
        other_hand = "LEFT" if self._default_hand == "RIGHT" else "RIGHT"

        # Optional: move while holding the pinch, for drag scenarios.  The
        # hand stays closed (touch gap) throughout; only the position moves,
        # linearly from `at`/the current position to `hold_move_to`.
        hold_move_to = f.get("hold_move_to")
        hold_target = (
            (float(hold_move_to[0]), float(hold_move_to[1]))
            if hold_move_to is not None
            else pos
        )

        closing_fingers = FingerStates(True, False, False, False)
        out: list[list[Hand]] = []
        for i in range(n_close):
            t = i / max(1, n_close - 1)
            gap = _FAR_GAP + t * (_TOUCH_GAP - _FAR_GAP)
            out.append([self._hand_at(closing_fingers, gap, pos, jitter)])
        for i in range(n_hold):
            hd = None
            if flip_at is not None and flip_at <= i < flip_at + flip_frames:
                hd = other_hand
            ht = (i + 1) / n_hold
            hold_pos = (
                pos[0] + (hold_target[0] - pos[0]) * ht,
                pos[1] + (hold_target[1] - pos[1]) * ht,
            )
            if dropout_at is not None and dropout_at <= i < dropout_at + dropout_frames:
                out.append([])
                continue
            out.append(
                [self._hand_at(closing_fingers, _TOUCH_GAP, hold_pos, jitter, handedness=hd)]
            )
        self._pos = hold_target
        open_fingers = _pose_fingers("open_palm")
        for _ in range(n_open):
            out.append([self._hand_at(open_fingers, _FAR_GAP, hold_target, jitter)])
        return out


def generate_frames(scenario: Scenario):
    """Yield (hands, t, dt, seq) for every frame the scenario describes."""
    gen = _Generator(scenario)
    dt = 1.0 / scenario.fps
    for seq, hands in enumerate(gen.frames()):
        yield hands, seq * dt, dt, seq


class _FakeCursor:
    def __init__(self, start: tuple[float, float] = (500.0, 500.0)) -> None:
        self.x, self.y = start

    def move_by(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def warp_to(self, x: float, y: float) -> None:
        self.x, self.y = x, y

    def position(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    events: list[dict[str, Any]] = field(default_factory=list)
    diff: list[str] = field(default_factory=list)


def _event_matches(event: dict[str, Any], expected: dict[str, Any]) -> bool:
    if event.get("event") != expected.get("event"):
        return False
    for key, value in expected.items():
        if key == "event":
            continue
        if event.get(key) != value:
            return False
    return True


def _format_event(e: dict[str, Any]) -> str:
    extra = " ".join(f"{k}={v}" for k, v in e.items() if k not in ("seq", "t", "event"))
    return f"[{e['seq']:5d}] {e['t']:8.3f}  {e['event']}" + (f"  {extra}" if extra else "")


def run_scenario(scenario: Scenario, *, profile=None) -> ScenarioResult:
    gate = None
    if scenario.gate:
        from holocontrol.control_gate import ControlGate

        gate = ControlGate()
    session = Session(profile=profile, mirror=False, button_enabled=True, gate=gate)
    last_state = ""
    cursor = _FakeCursor()
    events: list[dict[str, Any]] = []

    for hands, t, dt, seq in generate_frames(scenario):
        sf = session.step(hands, t, dt, seq, cursor_position=cursor.position())

        if sf.cursor.movement_state == "MOVING":
            points_per_unit = config.CURSOR_REAL_POINTS_PER_UNIT
            cursor.move_by(
                sf.cursor.cursor_dx * points_per_unit, sf.cursor.cursor_dy * points_per_unit
            )
        if sf.snapped and sf.snap_to is not None:
            cursor.warp_to(*sf.snap_to)

        if gate is not None:
            if sf.control_state == "ARMED" and last_state != "ARMED":
                events.append({"seq": seq, "t": t, "event": "ARMED"})
            if sf.gate_activated:
                events.append({"seq": seq, "t": t, "event": "ACTIVATED",
                               "consumed": list(sf.consumed_pinches)})
            if sf.disarm_reason:
                events.append({"seq": seq, "t": t, "event": "DISARMED", "reason": sf.disarm_reason})
            last_state = sf.control_state

        if sf.emergency:
            events.append({"seq": seq, "t": t, "event": "EMERGENCY_UP", "reason": sf.emergency})
            continue

        if sf.button_event == "LEFT_DOWN":
            events.append({
                "seq": seq, "t": t, "event": "LEFT_DOWN",
                "click_state": sf.click_state, "reason": sf.double_click_reason,
            })
        elif sf.button_event == "LEFT_UP":
            events.append({
                "seq": seq, "t": t, "event": "LEFT_UP",
                "click_state": sf.click_state,
                "drag_distance_points": round(sf.drag_distance_points, 1),
            })

        if sf.action is Action.PINCH_START:
            events.append({"seq": seq, "t": t, "event": "PINCH_START"})
        elif sf.action is Action.PINCH_RELEASE:
            events.append({"seq": seq, "t": t, "event": "PINCH_RELEASE"})

    diff: list[str] = []
    expect = scenario.expect
    if scenario.allow_extra:
        # Every expected event must appear, in order, among the actual
        # events; extra actual events are permitted.
        idx = 0
        for exp in expect:
            found = False
            while idx < len(events):
                if _event_matches(events[idx], exp):
                    found = True
                    idx += 1
                    break
                idx += 1
            if not found:
                diff.append(f"expected {exp} not found (in order) after position {idx}")
    else:
        if len(events) != len(expect):
            diff.append(
                f"expected {len(expect)} events, got {len(events)}"
            )
        for i, exp in enumerate(expect):
            if i >= len(events):
                diff.append(f"step {i}: expected {exp}, got nothing")
                continue
            if not _event_matches(events[i], exp):
                diff.append(f"step {i}: expected {exp}, got {events[i]}")

    if diff:
        diff.append("timeline:")
        diff.extend("  " + _format_event(e) for e in events)

    return ScenarioResult(name=scenario.name, passed=not diff, events=events, diff=diff)
