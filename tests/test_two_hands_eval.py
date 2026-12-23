"""The report on a recording with two hands."""

from __future__ import annotations

import json

import numpy as np
import pytest

from holocontrol.gestures.two_hands import Swing
from holocontrol.two_hands_eval import best_speed, evaluate, main, render
from tests.test_two_hands import DT, OPEN, SHUT, _hand


def _recording(moves, *, miss=0.0, seed=0):
    """One grip for each of ``moves``: how far the lead goes per frame while letting go."""
    pick, frames = np.random.default_rng(seed), []

    def add(right, left):
        hands = [_hand("RIGHT", OPEN, right), _hand("LEFT", left, 0.8)]
        kept = [h for h in hands if pick.random() >= miss]
        frames.append({
            "type": "frame", "t": 5.0 + len(frames) * DT, "dt": DT, "seq": len(frames),
            "hands": [{"handedness": h.handedness, "score": h.score,
                       "points": [[p.x, p.y, p.z] for p in h.points]} for h in kept],
        })

    for move in moves:
        x = 0.15 if move > 0.0 else 0.5
        for _ in range(12):
            add(x, OPEN)
        for _ in range(10):
            add(x, SHUT)
        for i in range(9):
            x += move
            add(x, SHUT if i < 5 else OPEN)
        for _ in range(8):
            add(x, OPEN)
    return frames


HEADER = {"type": "header", "mirror": False}
CARRIES, THROWS = [0.004, 0.008, 0.0, 0.012], [0.04, 0.045, 0.038]


def test_every_grip_is_listed_with_how_it_ended():
    report = evaluate(HEADER, _recording([*CARRIES, *THROWS]))
    assert len(report.grips) == 7 and all(g.let_go for g in report.grips)
    assert [bool(g.thrown) for g in report.grips] == [False] * 4 + [True] * 3
    speeds = [g.swing.speed for g in report.grips]
    assert max(speeds[:4]) < 2.5 < 4.5 < min(speeds[4:])
    text = render(report, None)
    assert "thrown RIGHT" in text and "both hands in view: 100 %" in text and "--carries" in text


def test_told_which_were_carries_it_finds_the_speed_between():
    text = render(evaluate(HEADER, _recording([*CARRIES, *THROWS])), 4)
    assert "0 of 4 carries fly off, 0 of 3 throws do not" in text
    best = float(text.split("TWO_HANDS_THROW_SPEED = ")[1].split(",")[0])
    assert 2.0 < best < 5.0 and "0 of 7 wrong" in text


def test_missed_hands_are_counted():
    report = evaluate(HEADER, _recording(CARRIES, miss=0.08))
    assert sum(report.gaps.values()) > 5 and max(report.gaps) <= 15
    assert "one of two missed for a moment" in render(report, None)


def test_the_best_speed_keeps_its_distance_from_both():
    slow = [Swing(s, "LEFT", 9.0, s) for s in (0.5, 1.0, 2.0)]
    fast = [Swing(s, "LEFT", 9.0, s) for s in (6.0, 7.0)]
    speed, wrong = best_speed(slow, fast)
    assert wrong == 0 and speed == pytest.approx(4.0, abs=0.2)
    assert best_speed(slow, [*fast, Swing(9.0, "LEFT", 1.0, 9.0)])[1] == 1  # slanting: never


def test_the_command(tmp_path, capsys):
    file = tmp_path / "t.jsonl"
    file.write_text("\n".join(json.dumps(r) for r in [HEADER, *_recording([0.0, 0.04])]))
    assert main([str(file), "--carries", "1"]) == 0
    assert "2 grips" in capsys.readouterr().out
    assert main([str(tmp_path / "none")]) == 1
    file.write_text("\n".join(json.dumps(r) for r in [HEADER, *_recording([])[:0], {
        "type": "frame", "t": 0.0, "dt": DT, "seq": 0, "hands": []}]))
    assert main([str(file), "--carries", "3"]) == 0
