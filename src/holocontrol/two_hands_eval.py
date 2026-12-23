"""What a recording with two hands says about the gestures (numbers only).

``--two-hands --trace FILE`` records the landmarks. This plays them through the same
``Session`` as the live program and lists every grip: how long, why it ended, and how the
other hand moved when it was let go. Told how many of the first grips were careful
carries and that the rest were throws, it says how well the two can be told apart, and
from which speed on. So one recording is enough to set the thresholds.

A recording made with ``--gesture-bench`` knows itself what was asked for, and is scored
task by task (``holocontrol.bench.TWO_HANDS_STAGES``).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.bench import TWO_HANDS_STAGES
from holocontrol.gestures.two_hands import Swing
from holocontrol.replay import hands_from_record, load_trace, session_from_header


@dataclass
class Grip:
    number: int
    began: float
    ended_at: float = 0.0
    ended: str = "still held at the end"
    thrown: str = ""
    swing: Swing | None = None
    stretched: bool = False
    missed: int = 0
    """Frames without one of the hands in the last 0.3 seconds."""
    task: str = ""
    """What the guided trial asked for when it began."""

    @property
    def let_go(self) -> bool:
        return self.ended == "let go" and self.swing is not None


@dataclass
class Report:
    frames: int = 0
    seconds: float = 0.0
    both: int = 0
    """Frames with both hands in view."""
    gaps: Counter[int] = field(default_factory=Counter)
    """How many frames one of two hands was missed for, up to half a second."""
    same_name: int = 0
    """Frames in which both hands were called the same."""
    notes: Counter[str] = field(default_factory=Counter)
    grips: list[Grip] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    """Those of a guided trial, in order; empty for any other recording."""
    presses: Counter[str] = field(default_factory=Counter)
    """How often the button went down during each task."""


def evaluate(header: dict[str, Any], frames: list[dict[str, Any]]) -> Report:
    session = session_from_header({**header, "two_hands": True})
    out, open_grip, note = Report(frames=len(frames)), None, ""
    recent: list[tuple[float, int]] = []
    since_both: int | None = None
    both_at = 0.0
    first = float(frames[0].get("t", 0.0))
    for i, record in enumerate(frames):
        t, hands = float(record.get("t", i / 30.0)), hands_from_record(record)
        recent = [(at, n) for at, n in recent if t - at <= 0.3] + [(t, len(hands))]
        if len(hands) == 2:
            out.both += 1
            out.same_name += hands[0].handedness == hands[1].handedness
            if since_both and t - both_at <= 0.5:
                out.gaps[since_both] += 1
            since_both, both_at = 0, t
        elif since_both is not None:
            since_both += 1
        task = str(record.get("bench_stage", ""))
        if task and task not in out.tasks:
            out.tasks.append(task)
        frame = session.step(hands, t, float(record.get("dt", 1.0 / 30.0)), i, cursor_position=(0.0, 0.0))
        out.presses[task] += frame.button_event == "LEFT_DOWN"
        grip = frame.grip
        if grip.note and grip.note != note:
            out.notes[grip.note] += 1
        note = grip.note
        if grip.holding and (open_grip is None or open_grip.number != grip.number):
            open_grip = Grip(grip.number, t - first, task=task)
            out.grips.append(open_grip)
        if open_grip is not None:
            open_grip.ended_at = t - first
            open_grip.stretched = open_grip.stretched or grip.state == "STRETCH"
            if grip.ended:
                open_grip.ended, open_grip.thrown = grip.ended, grip.thrown
                open_grip.swing = grip.swing
                open_grip.missed = sum(n < 2 for _, n in recent)
                open_grip = None
    out.seconds = float(frames[-1].get("t", 0.0)) - first
    return out


def thrown_from(swing: Swing, speed: float) -> bool:
    """Whether it would be a throw if ``config.TWO_HANDS_THROW_SPEED`` were ``speed``."""
    return (
        swing.speed >= speed
        and swing.steady >= config.TWO_HANDS_THROW_STEP_SHARE * speed
        and swing.straight >= config.TWO_HANDS_THROW_STRAIGHT
    )


def best_speed(carries: list[Swing], throws: list[Swing]) -> tuple[float, int]:
    """The threshold with the fewest mistakes, and how many are left. Of equally good
    ones the middle: as far from the carries as from the throws."""
    tried = [
        (sum(thrown_from(s, v) for s in carries) + sum(not thrown_from(s, v) for s in throws), v)
        for v in (0.5 + 0.1 * i for i in range(150))
    ]
    fewest = min(wrong for wrong, _ in tried)
    good = [v for wrong, v in tried if wrong == fewest]
    # The longest run of neighbours, in case there are several.
    runs: list[list[float]] = [[good[0]]]
    for v in good[1:]:
        if v - runs[-1][-1] < 0.15:
            runs[-1].append(v)
        else:
            runs.append([v])
    run = max(runs, key=len)
    return round((run[0] + run[-1]) / 2.0, 1), fewest


def score_tasks(report: Report) -> list[str]:
    """What came of every task of the guided trial."""
    lines = ["", "task           asked  right   what else happened"]
    for stage in TWO_HANDS_STAGES:
        if stage.name not in report.tasks:
            continue
        grips = [g for g in report.grips if g.task == stage.name]
        presses = report.presses[stage.name]
        way = stage.name.removeprefix("throw_").upper() if stage.name.startswith("throw_") else ""
        right, other = 0, Counter[str]()
        if stage.name == "beside":
            right = presses
            other["windows taken"] = len(grips)
        else:
            other["clicks"] = presses
            for g in grips:
                what = f"thrown {g.thrown}" if g.thrown else "stretched" if g.stretched else g.ended
                wanted = f"thrown {way}" if way else "stretched" if stage.name == "stretch" else "let go"
                if stage.target and what == wanted:
                    right += 1
                else:
                    other[f"grip {what}" if not g.thrown else what] += 1
        rest = ", ".join(f"{n} {what}" for what, n in other.items() if n) or "-"
        asked = f"{stage.target:5d}  {right:5d}" if stage.target else "    -      -"
        lines.append(f"{stage.name:13s}  {asked}   {rest}")
    slow = [g.swing for g in report.grips if g.task == "carry" and g.let_go and g.swing is not None]
    fast = [
        g.swing for g in report.grips
        if g.task.startswith("throw_") and g.let_go and g.swing is not None
    ]
    if slow and fast:
        speed, wrong = best_speed(slow, fast)
        lines.append(
            f"best: TWO_HANDS_THROW_SPEED = {speed:g} ({config.TWO_HANDS_THROW_SPEED:g} now), "
            f"{wrong} of {len(slow) + len(fast)} wrong"
        )
    return lines


def render(report: Report, carries: int | None) -> str:
    r, lines = report, []
    rate = (r.frames - 1) / r.seconds if r.seconds > 0.0 else 0.0
    lines.append(f"{r.seconds:.0f} s, {r.frames} pictures, {rate:.0f} a second")
    share = 100.0 * r.both / max(1, r.frames)
    lines.append(f"both hands in view: {share:.0f} % of the pictures")
    missed = sum(n * k for n, k in r.gaps.items())
    lines.append(
        f"one of two missed for a moment: {sum(r.gaps.values())} times, {missed} pictures"
        + (f" ({100.0 * missed / max(1, r.both + missed):.1f} %), longest {max(r.gaps)}" if r.gaps else "")
    )
    lines.append(f"both called the same: {r.same_name} pictures")
    for note, times in r.notes.most_common():
        lines.append(f"no grip, {times} times: {note}")
    lines += ["", f"{len(r.grips)} grips", "  no.  from s  long s  ended                     speed  steady  straight  missed"]
    for g in r.grips:
        how = g.ended if not g.thrown else f"thrown {g.thrown}"
        text = f"  {g.number:3d}  {g.began:6.1f}  {g.ended_at - g.began:6.1f}  {how:24.24s}"
        if g.swing is not None:
            straight = min(99.0, g.swing.straight)
            text += f"  {g.swing.speed:5.1f}  {g.swing.steady:6.1f}  {straight:8.1f}"
        else:
            text += " " * 25
        lines.append(f"{text}  {g.missed:6d}" + ("  stretched" if g.stretched else ""))
    lines += ["", "why grips ended: " + ", ".join(
        f"{why} {n}" for why, n in Counter(g.ended for g in r.grips).most_common()
    )]
    if set(r.tasks) & {s.name for s in TWO_HANDS_STAGES}:
        return "\n".join([*lines, *score_tasks(r)])
    usable = [g for g in r.grips if g.let_go]
    now = config.TWO_HANDS_THROW_SPEED
    if carries is None:
        lines.append(
            f"a throw starts at speed {now:g}. With --carries N (the first N grips were carries, "
            "the rest throws) this says how well that fits."
        )
        return "\n".join(lines)
    first = {g.number for g in r.grips[:carries]}
    slow = [g.swing for g in usable if g.number in first and g.swing is not None]
    fast = [g.swing for g in usable if g.number not in first and g.swing is not None]
    lost = len([g for g in r.grips[carries:] if not g.let_go])
    lines.append("")
    if not slow or not fast:
        lines.append("Not enough grips of both kinds that were seen to be let go.")
        return "\n".join(lines)
    for name, some in (("carries", slow), ("throws", fast)):
        speeds = sorted(s.speed for s in some)
        lines.append(
            f"{name}: {len(some)}, speed {speeds[0]:.1f} to {speeds[-1]:.1f}, half below {statistics.median(speeds):.1f}"
        )
    lines.append(
        f"at {now:g} now: {sum(thrown_from(s, now) for s in slow)} of {len(slow)} carries fly off, "
        f"{sum(not thrown_from(s, now) for s in fast)} of {len(fast)} throws do not"
    )
    speed, wrong = best_speed(slow, fast)
    lines.append(f"best: TWO_HANDS_THROW_SPEED = {speed:g}, {wrong} of {len(slow) + len(fast)} wrong")
    slanting = sum(s.straight < config.TWO_HANDS_THROW_STRAIGHT for s in fast)
    if slanting:
        lines.append(f"{slanting} throws were too slanting to tell where to")
    if lost:
        lines.append(f"{lost} more throws had no chance: a hand was not seen while letting go")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="holocontrol-hands-eval",
        description="Lists the grips and throws in a recording with two hands "
        "(uv run holocontrol --cursor-debug --two-hands --trace FILE.jsonl).",
    )
    parser.add_argument("trace", help="recording (JSONL)")
    parser.add_argument(
        "--carries", type=int, default=None, metavar="N",
        help="the first N grips were careful carries, all others throws; not needed for a "
        "guided trial (--gesture-bench)",
    )
    args = parser.parse_args(argv)
    path = Path(args.trace).expanduser()
    try:
        header, frames = load_trace(path)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    print(render(evaluate(header, frames), args.carries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
