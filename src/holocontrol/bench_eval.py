"""Score a gesture-bench trace against the current code (holocontrol-bench-eval).

The trace's frames are replayed through the same Session the live loop uses
(left button on, a fake cursor fed the virtual deltas, exactly like
``holocontrol-replay``), and every resulting event is attributed to the
bench stage its frame was recorded in. Each stage is then judged against
what its instruction asked for. Because the decisions are recomputed, a
code change is scored on the owner's own recorded hand, offline.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.bench import STAGES
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.replay import FakeCursor, hands_from_record, load_trace

SPLIT_SECONDS = 0.25
"""An UP followed by a DOWN this soon is one physical pinch split in two:
no deliberate re-pinch is that fast (the fastest real cycle measured was
~0.47 s, holo_real.jsonl)."""

HOLD_SECONDS = 1.5
"""The hold stage asks for 2 s; a press released before this was cut short."""


@dataclass
class StageScore:
    name: str
    target: int
    frames: int = 0
    hand_frames: int = 0
    downs: int = 0
    doubles: int = 0
    clean_clicks: int = 0
    drags: int = 0
    splits: int = 0
    short_holds: int = 0
    long_holds: int = 0
    clutches: int = 0
    fist_drops: int = 0
    """Drags that ended because the hand closed into a fist (PINCH_RELEASE
    with end reason "fist")."""
    emergencies: int = 0
    rejections: dict[str, int] = field(default_factory=dict)

    def verdict(self) -> tuple[bool, str]:
        """(passed, the reason in words)."""
        n = self.name
        if self.hand_frames < self.frames * 0.5:
            return False, "hand mostly out of view -- stage not usable"
        if n in ("rest", "move", "rest_end"):
            bad = self.downs + self.clutches
            return bad == 0, f"{self.downs} unwanted clicks, {self.clutches} unwanted clutches"
        if n == "click":
            ok = (
                abs(self.downs - self.target) <= 1
                and self.doubles == 0
                and self.splits == 0
                and self.clutches == 0
            )
            return ok, (
                f"{self.downs}/{self.target} clicks ({self.clean_clicks} clean), "
                f"{self.doubles} unwanted doubles, {self.splits} split, {self.clutches} clutches"
            )
        if n == "double":
            ok = self.doubles >= self.target - 1 and self.splits == 0 and self.clutches == 0
            why = ", ".join(f"{k} {v}" for k, v in sorted(self.rejections.items())) or "none"
            return ok, (
                f"{self.doubles}/{self.target} doubles; missed because: {why}; "
                f"{self.splits} split, {self.clutches} clutches"
            )
        if n == "drag":
            ok = abs(self.drags - self.target) <= 1 and self.splits == 0 and self.emergencies == 0
            return ok, (
                f"{self.drags}/{self.target} drags, {self.splits} dropped mid-drag "
                f"(split), {self.emergencies} emergency releases"
            )
        if n == "clutch":
            ok = abs(self.clutches - self.target) <= 1 and self.downs == 0
            return ok, f"{self.clutches}/{self.target} clutches, {self.downs} unwanted clicks"
        if n == "drag_fist":
            ok = self.fist_drops >= self.target - 1 and self.emergencies == 0
            return ok, (
                f"{self.fist_drops}/{self.target} drags ended by the fist "
                f"({self.drags} drags in total)"
            )
        if n == "hold":
            ok = self.long_holds >= self.target - 1 and self.short_holds == 0 and self.splits == 0
            return ok, (
                f"{self.long_holds}/{self.target} held >= {HOLD_SECONDS:.1f} s, "
                f"{self.short_holds} cut short, {self.splits} split"
            )
        return True, ""


def _profile(header: dict[str, Any]) -> CalibrationProfile | None:
    data = header.get("profile")
    if not data:
        return None
    return CalibrationProfile(
        contact_enter_2d=data["contact_enter_2d"],
        contact_exit_2d=data["contact_exit_2d"],
        local_gap_enter=data["local_gap_enter"],
        min_pose_score=data.get("min_pose_score"),
        pose_min_margin=data.get("pose_min_margin"),
    )


def evaluate(header: dict[str, Any], frames: list[dict[str, Any]]) -> list[StageScore]:
    from holocontrol.app.session import Session

    session = Session(profile=_profile(header), mirror=bool(header.get("mirror", True)),
                      button_enabled=True)
    cursor = FakeCursor()
    ppu = float(header.get("config", {}).get("CURSOR_REAL_POINTS_PER_UNIT",
                                              config.CURSOR_REAL_POINTS_PER_UNIT))
    scores = {s.name: StageScore(s.name, s.target) for s in STAGES}
    last_up_t: float | None = None
    last_interaction = ""
    open_down: tuple[str, float] | None = None  # (stage, t) of the held DOWN

    for record in frames:
        stage = record.get("bench_stage", "")
        t = float(record.get("t", 0.0))
        sf = session.step(hands_from_record(record), t, float(record.get("dt", 1 / 30)),
                          int(record.get("seq", 0)), cursor_position=cursor.position(),
                          camera_silent=bool(record.get("camera_silent", False)))
        if sf.cursor.movement_state == "MOVING":
            cursor.move_by(sf.cursor.cursor_dx * ppu, sf.cursor.cursor_dy * ppu)
        if sf.snapped and sf.snap_to is not None:
            cursor.warp_to(*sf.snap_to)

        score = scores.get(stage)
        clutch_started = sf.interaction == "CLUTCH" and last_interaction != "CLUTCH"
        last_interaction = sf.interaction
        if score is None:  # prep / done / not a bench trace
            if sf.button_event == "LEFT_UP":
                last_up_t, open_down = t, None
            continue
        score.frames += 1
        score.hand_frames += sf.cursor.active
        score.clutches += clutch_started
        if sf.emergency:
            score.emergencies += 1
            open_down = None
        if sf.button_event == "LEFT_DOWN":
            score.downs += 1
            if sf.click_state == 2:
                score.doubles += 1
            elif sf.double_click_reason not in ("FIRST_CLICK", "PROMOTED", "CLEARED_AFTER_DOUBLE"):
                reason = sf.double_click_reason.lower()
                score.rejections[reason] = score.rejections.get(reason, 0) + 1
            # In the double stage a fast second DOWN is the point, not a split.
            if stage != "double" and last_up_t is not None and t - last_up_t < SPLIT_SECONDS:
                score.splits += 1
            open_down = (stage, t)
        elif sf.button_event == "LEFT_UP":
            if sf.pinch_end_reason == "fist":
                score.fist_drops += 1
            travel = sf.drag_distance_points
            if travel <= config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS:
                score.clean_clicks += 1
            else:
                score.drags += 1
            if open_down is not None:
                held = t - open_down[1]
                if held >= HOLD_SECONDS:
                    score.long_holds += 1
                elif stage == "hold":
                    score.short_holds += 1
            last_up_t, open_down = t, None
    return [scores[s.name] for s in STAGES]


def format_scorecard(scores: list[StageScore]) -> list[str]:
    lines = ["=== GESTURE BENCH SCORECARD ==="]
    passed = 0
    for s in scores:
        ok, why = s.verdict()
        passed += ok
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {s.name:<9} {why}")
    lines.append(f"  {passed}/{len(scores)} stages passed")
    return lines


def _parse_assignment(text: str) -> tuple[str, list[Any]]:
    """NAME=VALUE or NAME=V1,V2,... -> (NAME, [values]) using Python literals."""
    name, _, raw = text.partition("=")
    if not hasattr(config, name):
        raise SystemExit(f"unknown config constant: {name}")
    try:
        values = [ast.literal_eval(v) for v in raw.split(",")]
    except (ValueError, SyntaxError) as exc:
        raise SystemExit(f"bad value in {text!r}: {exc}") from exc
    return name, values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="holocontrol-bench-eval",
        description="Score a --gesture-bench trace against the current code.",
    )
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE",
        help="override a config constant for this run (repeatable). Only "
        "constants the pipeline reads at run time take effect, e.g. "
        "CURSOR_PRESS_LOCK_SLOP, PINCH_TIP_MIN_REACH_3D, "
        "CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS, CURSOR_DOUBLE_CLICK_WINDOW_SECONDS.",
    )
    parser.add_argument(
        "--sweep", metavar="NAME=V1,V2,...",
        help="score once per value of one constant and print a comparison",
    )
    args = parser.parse_args(argv)
    header, frames = load_trace(args.trace)
    if not any("bench_stage" in f for f in frames):
        print("not a gesture-bench trace (no bench_stage labels)")
        return 2
    for item in args.set:
        name, values = _parse_assignment(item)
        setattr(config, name, values[0])

    if args.sweep:
        name, values = _parse_assignment(args.sweep)
        original = getattr(config, name)
        print(f"=== SWEEP {name} ===")
        try:
            for value in values:
                setattr(config, name, value)
                scores = evaluate(header, frames)
                passed = sum(s.verdict()[0] for s in scores)
                fails = [s.name for s in scores if not s.verdict()[0]]
                print(f"  {name}={value!r:<8} {passed}/{len(scores)} passed"
                      + (f"   failing: {', '.join(fails)}" if fails else ""))
        finally:
            setattr(config, name, original)
        return 0

    scores = evaluate(header, frames)
    for line in format_scorecard(scores):
        print(line)
    return 0 if all(s.verdict()[0] for s in scores) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
