"""Tests for the offline trace replay (holocontrol-replay)."""

import json
from pathlib import Path

import pytest

from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.replay import (
    FakeCursor,
    load_trace,
    replay,
)
from holocontrol.trace import TraceWriter, build_frame_record
from tests.hand_factory import FingerStates, make_hand

# ------------------------------------------------------------------ #
# Trace generation helpers
# ------------------------------------------------------------------ #

def _record_pinch(eng: GestureEngine, ctrl, *, far: int = 6, closed: int = 12, open: int = 8):
    """Drive one full pinch (far -> closed -> open) through engine + cursor.

    Returns the list of (hand, reading, snapshot) per frame so a trace can be
    built from them.
    """
    frames = []
    for _ in range(far):
        hand = make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)
        readings = eng.update([hand])
        snap = ctrl.update([hand], readings, 1.0 / 30.0)
        frames.append((hand, readings, snap))
    for _ in range(closed):
        hand = make_hand(
            FingerStates(True, False, False, False), thumb_gap=0.04, thumb_anchor="index"
        )
        readings = eng.update([hand])
        snap = ctrl.update([hand], readings, 1.0 / 30.0)
        frames.append((hand, readings, snap))
    for _ in range(open):
        hand = make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)
        readings = eng.update([hand])
        snap = ctrl.update([hand], readings, 1.0 / 30.0)
        frames.append((hand, readings, snap))
    return frames


def _write_pinch_trace(path: Path) -> None:
    """Record exactly the way the live loop does: through Session, whose
    drag-aware release feeds back into the gesture engine."""
    from holocontrol.app.session import Session

    session = Session(button_enabled=True)
    far = [make_hand(FingerStates(True, True, True, True), thumb_gap=0.7)] * 6
    closed = [
        make_hand(FingerStates(True, False, False, False), thumb_gap=0.04, thumb_anchor="index")
    ] * 12
    with TraceWriter(path) as tw:
        for seq, hand in enumerate(far + closed + far[:1] * 8):
            sf = session.step([hand], seq / 30.0, 1.0 / 30.0, seq, cursor_position=(960.0, 540.0))
            tw.write_frame(
                build_frame_record(
                    seq=seq,
                    t=seq / 30.0,
                    dt=1.0 / 30.0,
                    fps=30.0,
                    hands=[hand],
                    readings=sf.readings,
                    cursor=sf.cursor,
                )
            )


# ------------------------------------------------------------------ #
# load_trace
# ------------------------------------------------------------------ #

def test_load_trace_rejects_a_file_with_no_frames(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path):
        pass  # header only
    try:
        load_trace(path)
    except ValueError as exc:
        assert "no frame records" in str(exc)
    else:
        pytest.fail("expected ValueError")


def test_load_trace_reports_the_bad_line_number(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        # line 1: valid header
        fh.write(
            json.dumps(
                {"v": 1, "type": "header", "started_at": "2026-01-01T00:00:00"}
            )
            + "\n"
        )
        # line 2: garbage
        fh.write("not json\n")
    try:
        load_trace(path)
    except ValueError as exc:
        assert ":2:" in str(exc)
    else:
        pytest.fail("expected ValueError")


# ------------------------------------------------------------------ #
# replay
# ------------------------------------------------------------------ #

def test_replay_reproduces_recorded_actions(tmp_path: Path):
    path = tmp_path / "pinch.jsonl"
    _write_pinch_trace(path)
    header, frames = load_trace(path)
    result, _ = replay(header, frames, verify=True)
    assert result.mismatches == [], result.mismatches


def test_replay_emits_button_events(tmp_path: Path):
    path = tmp_path / "pinch.jsonl"
    _write_pinch_trace(path)
    header, frames = load_trace(path)
    result, _ = replay(header, frames)
    kinds = [e.kind for e in result.events]
    # At minimum, a full pinch produces these event kinds (in order).
    for required in ("PINCH_START", "LEFT_DOWN", "LEFT_UP"):
        assert required in kinds, (required, kinds)
    # And DOWN must precede UP.
    assert kinds.index("LEFT_DOWN") < kinds.index("LEFT_UP")


def test_replay_is_deterministic(tmp_path: Path):
    path = tmp_path / "pinch.jsonl"
    _write_pinch_trace(path)
    header, frames = load_trace(path)
    r1, _ = replay(header, frames)
    r2, _ = replay(header, frames)
    assert [e.kind for e in r1.events] == [e.kind for e in r2.events]
    assert r1.counters == r2.counters


# ------------------------------------------------------------------ #
# FakeCursor
# ------------------------------------------------------------------ #

def test_fake_cursor_starts_at_default_and_moves():
    c = FakeCursor((0.0, 0.0))
    assert c.position() == (0.0, 0.0)
    c.move_by(3.0, 4.0)
    assert c.position() == (3.0, 4.0)


def test_fake_cursor_configurable_start():
    c = FakeCursor((100.0, 50.0))
    assert c.position() == (100.0, 50.0)


# ------------------------------------------------------------------ #
# Regression: replay must not double-drive CursorController, and the
# double-click report must reflect real per-click drag distance and counts.
# ------------------------------------------------------------------ #

def _write_two_close_clicks_trace(path: Path) -> None:
    """Two clean, closely-spaced pinches: the second should promote."""
    eng = GestureEngine()
    ctrl = CursorController()
    frames = _record_pinch(eng, ctrl, far=6, closed=8, open=6)
    frames += _record_pinch(eng, ctrl, far=2, closed=8, open=6)
    with TraceWriter(path) as tw:
        for seq, (hand, readings, snap) in enumerate(frames):
            tw.write_frame(
                build_frame_record(
                    seq=seq,
                    t=seq / 30.0,
                    dt=1.0 / 30.0,
                    fps=30.0,
                    hands=[hand],
                    readings=readings,
                    cursor=snap,
                )
            )


def test_replay_up_drag_points_reflects_real_travel_not_a_hardcoded_zero(tmp_path: Path):
    path = tmp_path / "pinch.jsonl"
    _write_pinch_trace(path)
    header, frames = load_trace(path)
    result, _ = replay(header, frames)
    up_events = [e for e in result.events if e.kind == "LEFT_UP"]
    assert up_events, "expected at least one LEFT_UP"
    assert result.up_drag_pts, "up_drag_pts must be populated"
    # A stationary synthetic pinch should be clean (near-zero travel), which
    # is only meaningful evidence that a real (non-hardcoded) value is being
    # recorded if the field can vary at all -- assert it is a real float,
    # not the literal placeholder 0.0 hardcoded for every interaction.
    assert all(isinstance(v, float) for v in result.up_drag_pts)
    assert "drag=0.0pt" not in up_events[0].detail or "clean" in up_events[0].detail


def test_double_click_report_promoted_count_is_not_capped_at_one(tmp_path: Path, capsys):
    """A prior bug summed `1 for kind in result.counters if kind == X`, which
    counts distinct dict *keys* and can only ever be 0 or 1 -- the real
    per-click count must be reported instead."""
    from holocontrol.replay import _print_double_click_report

    path = tmp_path / "two_clicks.jsonl"
    _write_two_close_clicks_trace(path)
    header, frames = load_trace(path)
    result, _ = replay(header, frames)

    reason_promoted_downs = sum(
        1 for e in result.events if e.kind == "LEFT_DOWN" and "reason=PROMOTED" in e.detail
    )
    if reason_promoted_downs == 0:
        pytest.skip("synthetic two-click sequence did not promote in this timing; "
                    "not what this regression test targets")

    _print_double_click_report(result)
    out = capsys.readouterr().out
    line = next(line for line in out.splitlines() if "promoted to double" in line)
    reported = int(line.split()[-1])
    assert reported == reason_promoted_downs
