"""Environment perception on every surface: switch, CLI, loop, overlay, page."""

from __future__ import annotations

import logging

import cv2
import numpy as np
import pytest

from holocontrol.app import environment_runtime, loop
from holocontrol.app.background import run_inline
from holocontrol.app.cli import main
from holocontrol.app.environment_runtime import (
    EnvironmentView,
    describe_event,
    environment_telemetry,
)
from holocontrol.app.headless import format_status_line
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.environment import (
    Box,
    Detection,
    EnvironmentEvent,
    EnvironmentObject,
    EnvironmentSnapshot,
)
from holocontrol.server.page import PAGE_HTML
from holocontrol.vision.debug_view import DebugView
from holocontrol.zones import Zone

DOG = EnvironmentObject(2, "dog", "animal", 0.81, Box(0.05, 0.3, 0.25, 0.7), 4.2)
SNAPSHOT = EnvironmentSnapshot((DOG,))


def test_it_is_off_by_default_and_needs_confirmation():
    caps = CapabilitySet()
    assert caps.is_enabled(Capability.ENVIRONMENT) is False
    report = caps.request({Capability.ENVIRONMENT: True})
    assert report.rejected == [(Capability.ENVIRONMENT, "needs confirmation to enable")]
    caps.request({Capability.ENVIRONMENT: True}, confirmed=True)
    assert caps.is_enabled(Capability.ENVIRONMENT) is True
    # Turning it off is always allowed, and hand tracking is unrelated to it.
    caps.request({Capability.HAND_TRACKING: False})
    assert caps.is_enabled(Capability.ENVIRONMENT) is True
    caps.request({Capability.ENVIRONMENT: False})
    assert caps.is_enabled(Capability.ENVIRONMENT) is False


def test_the_cli_flag_turns_it_on(capsys):
    def state(argv):
        assert main([*argv, "--capabilities"]) == 0
        line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("  env"))
        return line.split()[1]

    assert state([]) == "off"
    assert state(["--environment"]) == "on"


def test_event_text_names_no_one():
    entered = EnvironmentEvent("entered", 1, "person", "person", 3.0, 0.4)
    left = EnvironmentEvent("left", 2, "dog", "animal", 9.0, 12.34)
    assert describe_event(entered) == "person #1 entered"
    assert describe_event(left) == "dog #2 left after 12 s"


def test_telemetry_is_plain_json_values():
    view = EnvironmentView("running", SNAPSHOT, detect_ms=37.04)
    events = [EnvironmentEvent("entered", 2, "dog", "animal", 3.0, 0.4)]
    assert environment_telemetry(view, events, 5.0) == {
        "status": "running",
        "error": "",
        "detect_ms": 37.0,
        "counts": {"animal": 1},
        "zones": {},
        "objects": [{"id": 2, "label": "dog", "group": "animal", "score": 0.81, "seconds": 4.2, "distance": None}],
        "events": [{"text": "dog #2 entered", "seconds_ago": 2.0}],
    }


def test_the_page_shows_it_and_asks_before_enabling():
    assert "environment: true" in PAGE_HTML.split("CONFIRM_NEEDED = {")[1].split("}")[0]
    assert 'id="environmentTable"' in PAGE_HTML
    assert "renderEnvironment(t)" in PAGE_HTML


def test_the_reason_for_a_failure_reaches_the_page_and_the_overlay():
    data = environment_telemetry(EnvironmentView(), [], 0.0, error="no network")
    assert (data["status"], data["error"]) == ("off", "no network")
    assert "e.error" in PAGE_HTML
    assert (_draw() != _draw(environment_error="no network")).any()


@pytest.mark.parametrize(
    ("source", "real_output", "inline"),
    [("camera", False, False), ("video", False, True), ("video", True, False), ("camera", True, False)],
)
def test_detection_is_never_inline_while_a_real_button_could_be_held(source, real_output, inline):
    assert run_inline(source, real_output=real_output) is inline


def test_the_status_line_shows_whether_it_runs():
    common = dict(state="NO_HAND", fps=30.0, hand=None, clicks=0, scroll_state="off")
    assert "env off" in format_status_line(**common)
    assert "env 3" in format_status_line(**common, environment_active=True, environment_count=3)


def _draw(**kwargs):
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    return DebugView().draw(frame, [], {}, 30.0, 1.0, 1.0, **kwargs)


def test_the_overlay_draws_the_box_where_the_object_is():
    plain = _draw()
    boxed = _draw(environment_objects=SNAPSHOT.mirrored().objects, environment_active=True)
    changed = np.argwhere((plain != boxed).any(axis=2))
    height, width = plain.shape[:2]  # the canvas is upscaled for display
    # The mirrored dog spans 0.75-0.95 of the width, 0.3-0.7 of the height.
    band = changed[(changed[:, 0] > 0.35 * height) & (changed[:, 0] < 0.65 * height)]
    assert band[:, 1].min() == pytest.approx(0.75 * width, abs=4)
    assert band[:, 1].max() == pytest.approx(0.95 * width, abs=4)


def test_the_overlay_says_when_it_runs_even_with_nothing_in_view():
    assert (_draw() != _draw(environment_active=True)).any()


class _NoHands:
    def detect(self, frame, t_ms):
        return []

    def close(self):
        pass


class _SeesADog:
    def detect(self, frame):
        return [Detection("dog", 0.8, DOG.box)]

    def close(self):
        pass


def _run(monkeypatch, tmp_path, factory, **kwargs):
    for i in range(30):
        cv2.imwrite(str(tmp_path / f"frame_{i}.png"), np.zeros((48, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(loop, "HandTracker", _NoHands)
    monkeypatch.setattr(environment_runtime, "_fetch_default_model", lambda: None)
    monkeypatch.setattr(environment_runtime, "_load_default_detector", factory)
    return loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        source_kind="frames", source_path=str(tmp_path), **kwargs,
    )


def test_a_run_on_an_image_folder_reports_what_entered(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, _SeesADog, environment=True) == 0
    assert [r.message for r in caplog.records if r.name == "holocontrol.environment"] == [
        "dog #1 entered"
    ]


def test_without_the_flag_no_detector_is_loaded(monkeypatch, tmp_path):
    def forbidden():
        raise AssertionError("must not load")

    assert _run(monkeypatch, tmp_path, forbidden) == 0


def test_a_failure_switches_it_off_and_the_run_continues(monkeypatch, tmp_path, caplog, capsys):
    attempts = []

    def broken():
        attempts.append(1)
        raise RuntimeError("no network")

    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, broken, environment=True) == 0
    assert len(attempts) == 1  # not retried on every frame
    assert "no network" in capsys.readouterr().err


# -- watched places -----------------------------------------------------------------------

LEFT_HALF = Zone("çöp köşesi", ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)))


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_place_is_meant_as_the_preview_shows_it(monkeypatch, tmp_path, caplog, side):
    box = Box(0.1, 0.2, 0.4, 0.9) if side == "left" else Box(0.6, 0.2, 0.9, 0.9)

    class SeesSomeone(_SeesADog):
        def detect(self, frame):
            return [Detection("person", 0.8, box)]

    with caplog.at_level(logging.INFO):
        _run(monkeypatch, tmp_path, SeesSomeone, environment=True, zones=(LEFT_HALF,))
    # In a mirrored preview the left half is the camera's right one.
    assert ("çöp köşesi: person #1 came in" in caplog.text) == (side == "right")


def test_the_overlay_draws_the_place_and_the_page_counts():
    empty, taken = (
        _draw(environment_active=True, environment_zones=((LEFT_HALF, n),)) for n in (0, 1)
    )
    assert (empty != _draw(environment_active=True)).any() and (empty != taken).any()
    view = EnvironmentView("running", SNAPSHOT, zones={"çöp köşesi": 1})
    assert environment_telemetry(view, [], 0.0)["zones"] == {"çöp köşesi": 1}
    assert "e.zones" in PAGE_HTML


def test_the_command_line_names_what_is_wrong(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["--zones", "examples/zones.toml"])
    assert "--environment" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--environment", "--zones", str(tmp_path / "none.toml")])
    assert "cannot read" in capsys.readouterr().err
