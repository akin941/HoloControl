"""Tests for the JSONL session trace recorder (--trace)."""

import json
from pathlib import Path

import numpy as np
import pytest

from holocontrol.cursor.controller import CursorController
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.trace import (
    DEFAULT_MAX_MB,
    TraceError,
    TraceWriter,
    _assert_json_safe,
    build_frame_record,
)
from tests.hand_factory import make_hand

# ------------------------------------------------------------------ #
# TraceWriter
# ------------------------------------------------------------------ #

def test_header_is_first_line(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path):
        pass
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    first = json.loads(lines[0])
    assert first["type"] == "header"
    assert first["v"] == 1


def test_write_frame_appends_one_line_per_frame(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path) as tw:
        tw.write_frame({"seq": 1, "hello": "world"})
        tw.write_frame({"seq": 2})
        tw.write_frame({"seq": 3, "v": 999})  # v should be overwritten
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4  # header + 3 frames
    for line, expected_seq in zip(lines[1:], [1, 2, 3], strict=True):
        d = json.loads(line)
        assert d["type"] == "frame"
        assert d["seq"] == expected_seq
        assert d["v"] == 1  # canonical, not the 999 we tried


def test_rejects_numpy_array():
    record = {"hand": np.zeros((2, 2))}
    with pytest.raises(TraceError):
        _assert_json_safe(record)


def test_rejects_bytes():
    record = {"blob": b"\x00\x01"}
    with pytest.raises(TraceError):
        _assert_json_safe(record)


def test_floats_are_rounded(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    with TraceWriter(path) as tw:
        tw.write_frame({"seq": 1, "x": 0.123456789})
    text = path.read_text(encoding="utf-8")
    assert "0.12346" in text
    assert "0.123456789" not in text


def test_size_cap_stops_writing(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    tw = TraceWriter(path, max_mb=0.001)
    for i in range(1000):
        tw.write_frame({"seq": i, "filler": "x" * 200})
    tw.close()
    assert tw.stopped_reason == "size cap reached"
    # File is well under any real MB but still has a header.
    assert path.stat().st_size < 5 * 1024 * 1024
    assert path.read_text(encoding="utf-8").splitlines()  # at least the header


def test_default_max_mb_is_reasonable():
    assert DEFAULT_MAX_MB >= 50.0


# ------------------------------------------------------------------ #
# build_frame_record
# ------------------------------------------------------------------ #

def test_build_frame_record_shape():
    eng = GestureEngine()
    ctrl = CursorController()

    hand = make_hand()
    hand_records_input = [hand]
    readings = eng.update(hand_records_input)
    snap = ctrl.update(hand_records_input, readings, 0.033)

    record = build_frame_record(
        seq=42,
        t=1.23,
        dt=0.033,
        fps=30.0,
        hands=hand_records_input,
        readings=readings,
        cursor=snap,
    )
    assert set(record.keys()) >= {"seq", "t", "dt", "fps", "hands", "gestures", "cursor"}
    assert record["seq"] == 42
    assert record["t"] == pytest.approx(1.23)
    assert record["fps"] == 30.0
    # 21 image-space landmarks, each with 3 coordinates.
    assert len(record["hands"][0]["points"]) == 21
    assert all(len(p) == 3 for p in record["hands"][0]["points"])
    # Privacy guard must accept the produced record.
    _assert_json_safe(record)
