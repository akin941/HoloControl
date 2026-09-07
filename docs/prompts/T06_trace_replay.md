# TASK T06 — Offline trace replay

## Goal

Replay a recorded `.jsonl` trace through the exact same gesture, cursor and
button logic, with no camera and no MediaPipe, and print what happened. This
turns "the double-click sometimes fails" into a reproducible test.

Depends on T05.

## Why this works

`GestureEngine`, `CursorController`, `ButtonController` and
`ClickSequenceTracker` are pure: they take landmarks and numbers, not frames.
A trace stores exactly those inputs. So replaying them offline reproduces the
session deterministically.

## Step 1 — Create `src/holocontrol/replay.py`

```python
"""Offline replay of a recorded session trace.

Feeds the recorded landmarks back through the real GestureEngine,
CursorController, ButtonController and ClickSequenceTracker, with a fake
cursor standing in for the OS.  No camera, no MediaPipe, no OS input: a
replay can run in a test.

Use it to reproduce a gesture bug the user hit, to check a fix against the
recording that showed the bug, and to verify that the pipeline is
deterministic (``--verify`` compares the recomputed pose/action against what
was recorded live).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import Action, CalibrationProfile
from holocontrol.platform.button import ButtonController, ButtonEvent, ClickSequenceTracker
from holocontrol.vision.landmarks import Hand, Point3D, mirror_x


@dataclass(frozen=True)
class ReplayEvent:
    """One notable thing that happened during replay."""

    seq: int
    t: float
    kind: str
    detail: str = ""


@dataclass
class ReplayResult:
    frames: int = 0
    events: list[ReplayEvent] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    mismatches: list[str] = field(default_factory=list)

    def count(self, key: str) -> None:
        self.counters[key] = self.counters.get(key, 0) + 1


class FakeCursor:
    """Stands in for the real OS cursor during replay."""

    def __init__(self, start: tuple[float, float] = (960.0, 540.0)) -> None:
        self.x, self.y = start

    def move_by(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def position(self) -> tuple[float, float]:
        return (self.x, self.y)


def load_trace(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (header, frames).  Raises ValueError on a malformed trace."""
    header: dict[str, Any] = {}
    frames: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if record.get("type") == "header":
                header = record
            elif record.get("type") == "frame":
                frames.append(record)
    if not frames:
        raise ValueError(f"{path}: no frame records found")
    return header, frames


def hands_from_record(record: dict[str, Any]) -> list[Hand]:
    """Rebuild Hand objects from a trace frame."""
    hands = []
    for entry in record.get("hands", []):
        points = tuple(Point3D(*p) for p in entry["points"])
        world = entry.get("world")
        world_points = tuple(Point3D(*p) for p in world) if world else None
        hands.append(
            Hand(
                points=points,
                handedness=entry["handedness"],
                score=float(entry["score"]),
                world_landmarks=world_points,
            )
        )
    return hands


def replay(
    header: dict[str, Any],
    frames: list[dict[str, Any]],
    *,
    verify: bool = False,
) -> ReplayResult:
    """Run the recorded frames through the live pipeline."""
    profile_data = header.get("profile")
    profile = (
        CalibrationProfile(
            contact_enter_2d=profile_data["contact_enter_2d"],
            contact_exit_2d=profile_data["contact_exit_2d"],
            local_gap_enter=profile_data["local_gap_enter"],
        )
        if profile_data
        else None
    )
    mirror = bool(header.get("mirror", True))

    engine = GestureEngine(profile=profile)
    controller = CursorController()
    button = ButtonController()
    clicks = ClickSequenceTracker(
        window_seconds=config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS,
        max_distance_points=config.CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS,
    )
    cursor = FakeCursor()
    points_per_unit = float(
        header.get("config", {}).get(
            "CURSOR_REAL_POINTS_PER_UNIT", config.CURSOR_REAL_POINTS_PER_UNIT
        )
    )

    result = ReplayResult()
    click_state = 1

    for record in frames:
        result.frames += 1
        seq = int(record.get("seq", result.frames))
        t = float(record.get("t", 0.0))
        dt = float(record.get("dt", 1.0 / 30.0))

        hands = hands_from_record(record)
        readings = engine.update(hands)

        if verify:
            for label, recorded in record.get("gestures", {}).items():
                live = readings.get(label)
                if live is None:
                    continue
                if live.action.value != recorded["action"]:
                    result.mismatches.append(
                        f"seq {seq} {label}: action live={live.action.value} "
                        f"recorded={recorded['action']}"
                    )
                if live.pose.value != recorded["pose"]:
                    result.mismatches.append(
                        f"seq {seq} {label}: pose live={live.pose.value} "
                        f"recorded={recorded['pose']}"
                    )

        display_hands = [
            Hand(mirror_x(h.points), h.handedness, h.score, h.world_landmarks)
            if mirror
            else h
            for h in hands
        ]
        snapshot = controller.update(display_hands, readings, dt)

        control = snapshot.control_hand
        reading = readings.get(control) if control else None
        action = reading.action if reading is not None else Action.NONE

        if action is Action.PINCH_START:
            result.events.append(ReplayEvent(seq, t, "PINCH_START"))
        elif action is Action.PINCH_RELEASE:
            result.events.append(ReplayEvent(seq, t, "PINCH_RELEASE"))

        if snapshot.movement_state == "MOVING" and not button.is_down:
            cursor.move_by(
                snapshot.cursor_dx * points_per_unit,
                snapshot.cursor_dy * points_per_unit,
            )
        elif snapshot.movement_state == "MOVING":
            cursor.move_by(
                snapshot.cursor_dx * points_per_unit,
                snapshot.cursor_dy * points_per_unit,
            )
            result.count("drag_move")

        position = cursor.position()
        decision = button.on_action(action=action, now=t, position=position)

        if button.is_down and not snapshot.active:
            button.force_up()
            clicks.invalidate()
            result.events.append(ReplayEvent(seq, t, "EMERGENCY_UP", "hand lost"))
            result.count("emergency_up")
            continue

        if decision.event is ButtonEvent.LEFT_DOWN:
            click_state = clicks.begin_down(t, position)
            result.events.append(
                ReplayEvent(seq, t, "LEFT_DOWN", f"clickState={click_state}")
            )
            result.count("left_down")
            if click_state == 2:
                result.count("double_click")
        elif decision.event is ButtonEvent.LEFT_UP:
            clean = (
                decision.drag_dist_points
                <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS
            )
            if click_state == 2 or not clean:
                clicks.invalidate()
            else:
                clicks.complete_clean_click(t, position)
            result.events.append(
                ReplayEvent(
                    seq,
                    t,
                    "LEFT_UP",
                    f"clickState={click_state} drag={decision.drag_dist_points:.1f}pt "
                    f"{'clean' if clean else 'not clean'}",
                )
            )
            result.count("left_up")

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay a HoloControl session trace offline"
    )
    parser.add_argument("trace", help="path to a .jsonl trace recorded with --trace")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare recomputed pose/action against what was recorded live",
    )
    parser.add_argument(
        "--events-only",
        action="store_true",
        help="print only the event timeline, not the summary",
    )
    args = parser.parse_args(argv)

    try:
        header, frames = load_trace(args.trace)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    result = replay(header, frames, verify=args.verify)

    for event in result.events:
        detail = f"  {event.detail}" if event.detail else ""
        print(f"[{event.seq:6d}] {event.t:10.3f}  {event.kind}{detail}")

    if args.events_only:
        return 0

    print()
    print(f"frames        {result.frames}")
    for key in sorted(result.counters):
        print(f"{key:14s}{result.counters[key]}")
    if args.verify:
        if result.mismatches:
            print(f"\nDETERMINISM MISMATCHES: {len(result.mismatches)}")
            for line in result.mismatches[:20]:
                print(f"  {line}")
            return 2
        print("\ndeterminism: recomputed pose/action match the recording")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

## Step 2 — Register the console script

In `pyproject.toml`:

```toml
[project.scripts]
holocontrol = "holocontrol.main:main"
holocontrol-replay = "holocontrol.replay:main"
```

Then `uv sync --extra dev` so the entry point is installed.

## Step 3 — Check the API names before running

Open `src/holocontrol/platform/button.py` and confirm:

- `ButtonController.on_action(action, now, position)` returns an object with
  `.event` and `.drag_dist_points`
- `ClickSequenceTracker.begin_down(now, position)` returns an `int`
- `ClickSequenceTracker.complete_clean_click(now, position)` and
  `.invalidate()` exist

Quote the real signatures. If they differ, adapt the replay code and say so.

## Step 4 — Tests

Create `tests/test_replay.py`. Do not commit a binary fixture; generate the
trace inside the test.

1. `test_replay_reproduces_recorded_actions` — build a sequence of synthetic
   hands with `tests/hand_factory.py` that performs one full pinch (far,
   then closed for several frames, then far again). Run them through
   `GestureEngine` + `CursorController`, write each frame with `TraceWriter`
   and `build_frame_record` into `tmp_path`, then `load_trace` and
   `replay(..., verify=True)`. Assert `result.mismatches == []`.
2. `test_replay_emits_button_events` — using the same trace, assert the
   event kinds include `PINCH_START`, `LEFT_DOWN`, `LEFT_UP` in that order.
3. `test_load_trace_rejects_a_file_with_no_frames` — write only a header,
   assert `ValueError`.
4. `test_load_trace_reports_the_bad_line_number` — write a header plus a
   line of garbage, assert the `ValueError` message contains `:2:`.
5. `test_replay_is_deterministic` — replay the same trace twice and assert
   both results have identical event lists and counters.

To build the pinch sequence, look at how `tests/test_phase4_2.py` or
`tests/test_state_machine.py` drives a pinch and reuse that pattern. Remember
the state machine needs to see a FAR frame first (it starts UNARMED), then
`PINCH_ACTION_CONFIRM_FRAMES` contact frames twice over, so give it at least
10 closed frames and 8 open frames.

If you cannot get the synthetic sequence to produce a `PINCH_START`, print
the per-frame `pinch_state` to see where it stalls — do not weaken the
assertions.

## Verify

```bash
uv run pytest tests/test_replay.py -q
uv run pytest -q
uv run ruff check src tests
uv run mypy
```

If the user recorded `~/holo_dbl_before.jsonl` in T05, also run:

```bash
uv run holocontrol-replay ~/holo_dbl_before.jsonl --verify
```

and paste the output. That output is the evidence for T07.

## DONE WHEN

- [ ] `holocontrol-replay TRACE.jsonl` prints an event timeline and a summary
- [ ] `--verify` reports zero mismatches on a trace recorded by the same build
- [ ] Five tests pass, and the full suite passes
- [ ] Replay imports no camera, no MediaPipe, no Quartz — check with
      `grep -n "import" src/holocontrol/replay.py` and confirm

## FORBIDDEN

- Do not import `cv2`, `mediapipe` or `Quartz` in `replay.py`.
- Do not change any pipeline module in this task. If replay reveals a bug,
  report it and stop.

## Commit

```bash
git add -A
git commit -m "feat: offline trace replay (holocontrol-replay)

Feeds a recorded trace back through the real gesture, cursor and button
logic with a fake cursor, so a session can be reproduced without a camera.
--verify recomputes pose and action and compares them against what was
recorded live, which proves the pipeline is deterministic and makes replay
trustworthy as a regression harness."
```
