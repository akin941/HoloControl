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
    # Per-DOWN decision samples (from ClickSequenceTracker.begin_down) and per-UP
    # drag distance; the double-click report aggregates these.
    down_ages_ms: list[float] = field(default_factory=list)
    down_distances: list[float] = field(default_factory=list)
    up_drag_pts: list[float] = field(default_factory=list)

    def count(self, key: str) -> None:
        self.counters[key] = self.counters.get(key, 0) + 1


class FakeCursor:
    """Stands in for the real OS cursor during replay."""

    def __init__(self, start: tuple[float, float] = (960.0, 540.0)) -> None:
        self.x, self.y = start
        self.snaps: list[tuple[float, float]] = []

    def move_by(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def warp_to(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self.snaps.append((x, y))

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
        engine.set_primed(clicks.pending_within_window(t))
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

        if snapshot.movement_state == "MOVING":
            cursor.move_by(
                snapshot.cursor_dx * points_per_unit,
                snapshot.cursor_dy * points_per_unit,
            )
            if button.is_down:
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
            click_decision = clicks.begin_down(t, position)
            click_state = click_decision.click_state
            result.down_ages_ms.append(click_decision.age_ms)
            result.down_distances.append(click_decision.distance_points)
            if (
                config.CURSOR_DOUBLE_CLICK_SNAP_ENABLED
                and click_state == 2
                and click_decision.first_position is not None
            ):
                cursor.warp_to(*click_decision.first_position)
                result.count("snap")
            result.events.append(
                ReplayEvent(
                    seq,
                    t,
                    "LEFT_DOWN",
                    f"clickState={click_state} reason={click_decision.reason.value} "
                    f"gap={click_decision.age_ms:.0f}ms/"
                    f"{click_decision.distance_points:.0f}pt",
                )
            )
            result.count("left_down")
            result.count(f"reason_{click_decision.reason.value}")
        elif decision.event is ButtonEvent.LEFT_UP:
            result.up_drag_pts.append(decision.drag_dist_points)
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
    parser.add_argument(
        "--double-click-report",
        action="store_true",
        help="print a summary of why DOWN events were or were not promoted to double-click",
    )
    args = parser.parse_args(argv)

    try:
        header, frames = load_trace(args.trace)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    result = replay(header, frames, verify=args.verify)

    if args.double_click_report:
        _print_double_click_report(result)
        return 0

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


def _print_double_click_report(result: ReplayResult) -> None:
    from holocontrol.cursor.types import percentile

    total_downs = len(result.down_ages_ms)
    promoted = sum(
        1 for kind in result.counters if kind == "reason_PROMOTED"
    )
    rejected_time = result.counters.get("reason_REJECTED_TIME", 0)
    rejected_distance = result.counters.get("reason_REJECTED_DISTANCE", 0)
    cleared_drag = result.counters.get("cleared_drag", 0)
    cleared_abort = result.counters.get("cleared_abort", 0)
    first_click = result.counters.get("reason_FIRST_CLICK", 0)

    # Gap and distance samples are the ones used to decide double-click promotion.
    gap_samples = [
        a
        for a, d in zip(result.down_ages_ms, result.down_distances, strict=True)
        if a > 0.0
    ]
    dist_samples = [
        d
        for a, d in zip(result.down_ages_ms, result.down_distances, strict=True)
        if d > 0.0
    ]

    def _p(values: list[float], pct: float) -> float:
        return percentile(values, pct) if values else 0.0

    def _max(values: list[float]) -> float:
        return max(values) if values else 0.0

    print("DOUBLE-CLICK REPORT")
    print(f"  clicks               {total_downs}")
    print(f"  promoted to double   {promoted}")
    print(f"  rejected: time       {rejected_time}   median gap {_p(gap_samples, 0.5):.0f}ms")
    print(f"  rejected: distance   {rejected_distance}   median distance {_p(dist_samples, 0.5):.0f}pt")
    print(f"  cleared: drag        {cleared_drag}")
    print(f"  cleared: abort       {cleared_abort}")
    print(f"  first click          {first_click}")
    print()
    print("  pinch cycle timing (LEFT_UP -> next LEFT_DOWN), ms:")
    print(f"    p50 {_p(gap_samples, 0.5):.0f}   p90 {_p(gap_samples, 0.9):.0f}   max {_max(gap_samples):.0f}")
    print("  cursor travel while button down, points:")
    print(f"    p50 {_p(result.up_drag_pts, 0.5):.1f}   "
          f"p90 {_p(result.up_drag_pts, 0.9):.1f}   "
          f"max {_max(result.up_drag_pts):.1f}")


if __name__ == "__main__":
    raise SystemExit(main())
