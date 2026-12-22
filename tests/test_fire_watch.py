"""The fire classifier, its runtime, and the watch on every surface."""

from __future__ import annotations

import io
import logging
import time

import cv2
import numpy as np
import pytest

from holocontrol import config, server
from holocontrol.app import fire_runtime, loop, paths
from holocontrol.app.cli import main
from holocontrol.app.fire_runtime import (
    FireRuntime,
    FireView,
    describe_fire_event,
    describe_fire_state,
    fire_telemetry,
)
from holocontrol.app.headless import format_status_line
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.environment import Box
from holocontrol.fire import FireEvent, FireLook, FireState
from holocontrol.server.page import PAGE_HTML
from holocontrol.vision import fire_classifier, model_store, sources
from holocontrol.vision.debug_view import DebugView
from holocontrol.vision.fire_classifier import TILES, FireHead, judge, parts

HERE = Box(0.0, 0.25, 0.5, 0.75)
FLAME = FireLook({"fire": 0.97, "smoke": 0.2}, frozenset({"fire"}), {"fire": HERE})
FRAME = np.zeros((48, 64, 3), dtype=np.uint8)


# -- the classifier ----------------------------------------------------------


def test_the_shipped_head_is_the_measured_one(monkeypatch):
    head = FireHead()
    assert head.scores(np.zeros((10, 1280), dtype=np.float32)).shape == (10, 2)
    assert all(0.5 < v < 1.0 for v in head.thresholds.values())
    monkeypatch.setattr(fire_classifier, "HEAD_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="damaged"):
        FireHead()


def _head(thresholds=(0.5, 0.5)):
    """Two features in, passed straight on: fire is the first, smoke the second."""
    buffer = io.BytesIO()
    np.savez(
        buffer, mean=np.zeros(2, np.float32), scale=np.ones(2, np.float32),
        w1=np.eye(2, dtype=np.float32), b1=np.zeros(2, np.float32),
        w2=np.eye(2, dtype=np.float32), b2=np.full(2, -5.0, np.float32),
        thresholds=np.array(thresholds, np.float32),
    )
    return FireHead(buffer.getvalue())


def test_the_most_suspicious_part_decides_and_says_where():
    embeddings = np.zeros((10, 2), dtype=np.float32)
    embeddings[4, 0] = 8.0
    look = judge(_head(), embeddings)
    assert look.signs == {"fire"} and look.where == {"fire": TILES[4]}
    assert look.scores["fire"] == pytest.approx(0.9526, abs=1e-3)
    assert look.scores["smoke"] < 0.01
    assert judge(_head((0.99, 0.5)), embeddings).signs == frozenset()


def test_invalid_numbers_are_a_failure_not_an_all_clear():
    embeddings = np.zeros((10, 2), dtype=np.float32)
    embeddings[7, 1] = np.nan
    with pytest.raises(ValueError, match="no valid scores"):
        judge(_head(), embeddings)


def test_the_parts_are_rgb_and_cover_the_picture():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:240, :, 2] = 255  # the upper half is red, in OpenCV's BGR order
    pictures = parts(frame)
    assert len(pictures) == len(TILES) == 10
    assert {p.shape for p in pictures} == {(224, 224, 3)}
    assert pictures[1][100, 100].tolist() == [255, 0, 0]  # top left
    assert pictures[9][100, 100].tolist() == [0, 0, 0]  # bottom right
    assert len(parts(np.zeros((1, 1, 3), dtype=np.uint8))) == 10


def test_the_embedder_is_pinned():
    spec = model_store.MODELS["image_embedder"]
    assert "/latest/" not in spec.url and len(spec.sha256) == 64


# -- the runtime ----------------------------------------------------------------


class _Sees:
    def __init__(self, look=FLAME):
        self.seen, self.closed = look, False

    def look(self, frame):
        if isinstance(self.seen, Exception):
            raise self.seen
        return self.seen

    def close(self):
        self.closed = True


def test_a_lasting_flame_reaches_the_loop_as_one_event():
    classifier = _Sees()
    rt = FireRuntime(lambda: classifier, synchronous=True)
    rt.set_enabled(True)
    events = []
    for i in range(300):
        rt.submit(FRAME, i / 30.0)
        view = rt.poll(i / 30.0)
        events += view.events
    assert [(e.kind, e.warning) for e in events] == [("fire", True)]
    assert view.warnings == ("fire",)
    rt.set_enabled(False)
    assert rt.poll(10.0) == FireView("off") and classifier.closed


def test_a_failure_is_reported():
    rt = FireRuntime(lambda: _Sees(ValueError("boom")), synchronous=True)
    rt.set_enabled(True)
    rt.submit(FRAME, 0.0)
    view = rt.poll(0.0)
    assert view.status == "failed" and "boom" in view.error and view.states == ()


# -- the surfaces --------------------------------------------------------------------


def test_it_is_off_by_default_and_needs_confirmation(capsys):
    caps = CapabilitySet()
    assert caps.is_enabled(Capability.FIRE_WATCH) is False
    assert caps.request({Capability.FIRE_WATCH: True}).rejected
    assert "fire_watch: true" in PAGE_HTML.split("CONFIRM_NEEDED = {")[1].split("}")[0]
    assert "renderFire(t);" in PAGE_HTML
    assert "Never a replacement for a smoke detector" in PAGE_HTML
    assert main(["--fire-watch", "--capabilities"]) == 0
    assert any(line.split()[:2] == ["fire_watch", "on"] for line in capsys.readouterr().out.splitlines())


def test_wording_and_telemetry():
    assert describe_fire_event(FireEvent("fire", True, 0.0)) == "POSSIBLE FIRE"
    assert describe_fire_event(FireEvent("smoke", False, 0.0)) == "no more signs of smoke"
    burning = FireState("fire", "warning", 0.971, HERE, 7.2)
    assert describe_fire_state(burning) == "fire warning for 7 s"
    view = FireView("running", (burning,), look_ms=51.04)
    assert fire_telemetry(view, [FireEvent("fire", True, 1.0)], 3.0) == {
        "status": "running", "error": "", "look_ms": 51.0,
        "states": [{"kind": "fire", "state": "warning", "score": 0.97, "seconds": 7.2}],
        "events": [{"text": "POSSIBLE FIRE", "seconds_ago": 2.0}],
    }
    common = dict(state="NO_HAND", fps=30.0, hand=None, clicks=0, scroll_state="off")
    assert "fire off" in format_status_line(**common)
    assert "fire WARNING" in format_status_line(**common, fire_label="WARNING")


def test_the_overlay_shows_it_and_where():
    def draw(**kwargs):
        frame = np.zeros((900, 1200, 3), dtype=np.uint8)
        return DebugView().draw(frame, [], {}, 30.0, 1.0, 1.0, **kwargs)

    on = draw(fire_active=True)
    assert (on != draw()).any()
    marked = draw(fire_active=True, fire_boxes=(("fire", HERE),))
    assert (marked[225:675, 599] != on[225:675, 599]).any()
    assert (draw(fire_error="no model") != draw()).any()


class _NoHands:
    def detect(self, frame, t_ms):
        return []

    def close(self):
        pass


def _run(monkeypatch, tmp_path, factory, frames=300, **kwargs):
    for i in range(frames):
        cv2.imwrite(str(tmp_path / f"f_{i}.png"), FRAME)
    monkeypatch.setattr(loop, "HandTracker", _NoHands)
    monkeypatch.setattr(fire_runtime, "_fetch_default_model", lambda: None)
    monkeypatch.setattr(fire_runtime, "_load_default_classifier", factory)
    return loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        source_kind="frames", source_path=str(tmp_path), **kwargs,
    )


def test_a_whole_run_warns_once(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, _Sees, fire_watch=True) == 0
    found = [(r.message, r.levelname) for r in caplog.records if r.name == "holocontrol.fire"]
    assert found == [("POSSIBLE FIRE", "WARNING")]


def test_a_broken_model_switches_it_off_and_the_run_goes_on(monkeypatch, tmp_path, capsys):
    tries = []

    def broken():
        tries.append(1)
        raise RuntimeError("no network")

    assert _run(monkeypatch, tmp_path, broken, frames=20, fire_watch=True) == 0
    assert len(tries) == 1 and "no network" in capsys.readouterr().err


@pytest.mark.parametrize("switch_off", [False, True])
def test_a_frozen_camera_does_not_leave_clear_on_the_page(monkeypatch, tmp_path, switch_off):
    began, bridges = time.monotonic(), []

    class Freezes:
        """Pictures for a second, then the last one again and again."""

        def __init__(self, *args, **kwargs):
            pass

        def latest(self):
            i = int(min(time.monotonic() - began, 1.0) * 30)
            return FRAME, began + i / 30, i

        @property
        def exhausted(self):
            gone = time.monotonic() - began
            if gone > 1.7 and switch_off and bridges[0].state()["fire_watch"]:
                bridges[0].request_capabilities({"fire_watch": False}, by="ui", confirmed=False)
            return gone > 3.2

        def close(self):
            pass

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class Bridge(server.ControlBridge):
        def __init__(self):
            super().__init__()
            bridges.append(self)

    monkeypatch.setattr(config, "FIRE_STALE_SECONDS", 0.8)
    monkeypatch.setattr(config, "FIRE_LOOK_INTERVAL_SECONDS", 0.1)
    monkeypatch.setattr(sources, "CameraSource", Freezes)
    monkeypatch.setattr(loop, "Camera", lambda **kwargs: None)
    monkeypatch.setattr(loop, "HandTracker", _NoHands)
    monkeypatch.setattr(server, "ControlBridge", Bridge)
    monkeypatch.setattr(paths, "support_dir", lambda: tmp_path)
    monkeypatch.setattr(paths, "control_token_path", lambda: tmp_path / "token")
    monkeypatch.setattr(fire_runtime, "_fetch_default_model", lambda: None)
    nothing = FireLook({"fire": 0.1, "smoke": 0.1})
    monkeypatch.setattr(fire_runtime, "_load_default_classifier", lambda: _Sees(nothing))
    loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        fire_watch=True, control_server=True, control_port=0,
    )
    told = bridges[0].telemetry()
    assert told["environment"]["error"] == "main camera silent"
    if switch_off:
        assert told["fire"]["status"] == "off" and told["fire"]["states"] == []
    else:
        assert [s["state"] for s in told["fire"]["states"]] == ["unknown", "unknown"]


def test_without_the_flag_nothing_is_loaded(monkeypatch, tmp_path):
    def forbidden():
        raise AssertionError("must not load")

    assert _run(monkeypatch, tmp_path, forbidden, frames=3) == 0
