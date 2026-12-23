"""Distance and obstacles on every surface, and the calibration command."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from holocontrol.app import distance_calibration_cli as calibration_cli
from holocontrol.app import loop, spatial_runtime
from holocontrol.app.cli import main
from holocontrol.app.headless import format_status_line
from holocontrol.app.paths import distance_calibration_path
from holocontrol.app.spatial_runtime import (
    SensorHealth,
    SpatialView,
    describe_obstacle_event,
    describe_sector,
    spatial_telemetry,
)
from holocontrol.app.surroundings import Surroundings
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.environment import Box, Detection, EnvironmentObject
from holocontrol.server.page import PAGE_HTML
from holocontrol.spatial.calibration import (
    CalibrationError,
    CameraCalibration,
    load_calibrations,
    save_calibration,
)
from holocontrol.spatial.obstacles import ObstacleEvent, ObstacleSnapshot, SectorState
from holocontrol.spatial.rig import default_rig, load_rig
from holocontrol.vision.debug_view import CvRenderer, DebugView


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOLOCONTROL_HOME", str(tmp_path / "home"))


def test_it_is_off_by_default_and_needs_confirmation(capsys):
    caps = CapabilitySet()
    assert caps.is_enabled(Capability.SPATIAL) is False
    assert caps.request({Capability.SPATIAL: True}).rejected
    assert "spatial: true" in PAGE_HTML.split("CONFIRM_NEEDED = {")[1].split("}")[0]
    assert main(["--spatial", "--capabilities"]) == 0
    assert any(line.split()[:2] == ["spatial", "on"] for line in capsys.readouterr().out.splitlines())


def test_wording():
    assert describe_sector(SectorState("ahead", "near", 1.14, "cam")) == "ahead ~1.1 m  NEAR"
    assert describe_sector(SectorState("left", "clear")) == "left clear"
    assert describe_obstacle_event(ObstacleEvent("near", "ahead", 0, 1.14, "cam")) == "obstacle ahead ~1.1 m (cam)"
    assert describe_obstacle_event(ObstacleEvent("cleared", "ahead", 0)) == "ahead no longer near"
    assert "no sensor sees it now" in describe_obstacle_event(ObstacleEvent("lost", "ahead", 0))


def test_telemetry_is_plain_json_values():
    view = SpatialView(
        "running",
        ObstacleSnapshot((SectorState("ahead", "near", 1.14, "cam"), SectorState("left", "unknown"))),
        (SensorHealth("cam", "camera", "ok"),),
        depth_ms=250.04,
    )
    assert spatial_telemetry(view, [ObstacleEvent("near", "ahead", 1.0, 1.14, "cam")], 3.0) == {
        "status": "running",
        "error": "",
        "depth_ms": 250.0,
        "sectors": [
            {"name": "ahead", "state": "near", "distance": 1.1, "sensor": "cam"},
            {"name": "left", "state": "unknown", "distance": None, "sensor": None},
        ],
        "sensors": [{"name": "cam", "type": "camera", "status": "ok", "detail": ""}],
        "events": [{"text": "obstacle ahead ~1.1 m (cam)", "seconds_ago": 2.0}],
    }


def test_the_page_does_not_build_html_from_sensor_text():
    body = PAGE_HTML.split("function renderSpatial")[1].split("// -- preview")[0]
    assert "innerHTML" not in body
    assert "renderSpatial(t);" in PAGE_HTML


def test_status_line():
    common = dict(state="NO_HAND", fps=30.0, hand=None, clicks=0, scroll_state="off")
    assert "near off" in format_status_line(**common)
    assert "near 2" in format_status_line(**common, spatial_active=True, spatial_near=2)


def _draw(**kwargs):
    return DebugView().draw(np.zeros((900, 1200, 3), dtype=np.uint8), [], {}, 30.0, 1.0, 1.0, **kwargs)


def test_the_overlay_shows_state_distance_and_problems():
    on = _draw(spatial_active=True)
    assert (on != _draw()).any()
    assert (on != _draw(spatial_active=True, spatial_lines=(("ahead ~1.1 m", False),))).any()
    assert (on != _draw(spatial_active=True, spatial_problems=("rear: failed",))).any()
    assert (_draw() != _draw(spatial_error="no model")).any()
    dog = EnvironmentObject(2, "dog", "animal", 0.8, Box(0.4, 0.4, 0.6, 0.6), 1.0)
    assert (
        _draw(environment_active=True, environment_objects=(dog,))
        != _draw(environment_active=True, environment_objects=(dog,), environment_distances={2: 1.8})
    ).any()


# -- a whole run -----------------------------------------------------------


class _NoHands:
    def detect(self, frame, t_ms):
        return []

    def close(self):
        pass


class _Wall:
    def estimate(self, frame):
        return np.full((63, 84), 2.0)

    def close(self):
        pass


def _run(monkeypatch, tmp_path, factory, frames=30, **kwargs):
    folder = tmp_path / "frames"
    folder.mkdir()
    for i in range(frames):
        cv2.imwrite(str(folder / f"f_{i}.png"), np.zeros((48, 64, 3), dtype=np.uint8))
    monkeypatch.setattr(loop, "HandTracker", _NoHands)
    monkeypatch.setattr(spatial_runtime, "_fetch_default_model", lambda: None)
    monkeypatch.setattr(spatial_runtime, "_load_default_estimator", factory)
    return loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        source_kind="frames", source_path=str(folder), **kwargs,
    )


def _messages(caplog):
    return [r.message for r in caplog.records if r.name == "holocontrol.spatial"]


def test_a_calibrated_run_reports_the_obstacle(monkeypatch, tmp_path, caplog):
    save_calibration(distance_calibration_path(), "main", CameraCalibration(0.5, 0))
    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, _Wall, spatial=True) == 0
    assert any(m.startswith("sensor main: ok") for m in _messages(caplog))
    assert "obstacle ahead ~1.0 m (main)" in _messages(caplog)


def test_an_uncalibrated_run_says_what_to_do_once(monkeypatch, tmp_path, caplog):
    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, _Wall, spatial=True) == 0
    assert _messages(caplog) == [
        "sensor main: uncalibrated (run holocontrol --distance-calibrate main)"
    ]


def test_a_damaged_calibration_is_treated_as_missing(monkeypatch, tmp_path, capsys):
    path = distance_calibration_path()
    path.parent.mkdir(parents=True)
    path.write_text("{")
    assert _run(monkeypatch, tmp_path, _Wall, frames=3, spatial=True) == 0
    assert "damaged" in capsys.readouterr().err


def test_the_example_rig_reports_the_recorded_lidar(monkeypatch, tmp_path, caplog):
    rig = load_rig(Path("examples/rig_camera_and_lidar.toml"))
    with caplog.at_level(logging.INFO):
        assert _run(monkeypatch, tmp_path, _Wall, frames=300, spatial=True, rig=rig) == 0
    assert any(m.startswith("obstacle left") and "roof-lidar" in m for m in _messages(caplog))


def test_a_failure_switches_it_off_and_the_run_continues(monkeypatch, tmp_path, capsys):
    save_calibration(distance_calibration_path(), "main", CameraCalibration(0.5, 0))
    attempts = []

    def broken():
        attempts.append(1)
        raise RuntimeError("onnxruntime is not installed")

    assert _run(monkeypatch, tmp_path, broken, spatial=True) == 0
    assert len(attempts) == 1
    assert "onnxruntime is not installed" in capsys.readouterr().err


def test_when_the_main_camera_freezes_the_other_sensors_go_on(monkeypatch, tmp_path, caplog):
    """The lidar must still be read, and old camera distances must expire."""

    class FreezingCamera:
        def __init__(self, device):
            self.started = self.last = None

        def latest(self):
            now = time.monotonic()
            self.started = self.started or now
            if now - self.started > 3.2:
                raise KeyboardInterrupt
            if self.last is None or (now - self.started < 0.3 and now - self.last[1] > 0.03):
                sequence = self.last[2] + 1 if self.last else 1
                self.last = (np.zeros((48, 64, 3), dtype=np.uint8), now, sequence)
            return self.last

        def close(self):
            pass

    (tmp_path / "late.jsonl").write_text(
        "\n".join(
            json.dumps({"t": i / 10, "kind": "distance", "distance": 5.0 if i < 10 else 0.5})
            for i in range(40)
        )
    )
    rig_file = tmp_path / "rig.toml"
    rig_file.write_text(
        '[[sensor]]\nname="main"\ntype="camera"\nz=1\n'
        '[[sensor]]\nname="late"\ntype="replay"\npath="late.jsonl"\nrange=10\nz=0.5\nyaw_deg=180\n'
    )
    save_calibration(distance_calibration_path(), "main", CameraCalibration(0.5, 0))
    monkeypatch.setattr(loop, "Camera", FreezingCamera)
    monkeypatch.setattr(loop, "HandTracker", _NoHands)
    monkeypatch.setattr(spatial_runtime, "_fetch_default_model", lambda: None)
    monkeypatch.setattr(spatial_runtime, "_load_default_estimator", _Wall)
    with caplog.at_level(logging.INFO):
        loop.run_loop(
            0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
            spatial=True, rig=load_rig(rig_file).with_main_device(0),
        )
    messages = _messages(caplog)
    assert any(m.startswith("obstacle behind ~0.5 m (late)") for m in messages)
    assert "sensor main: stale" in messages


def test_the_switches_work_while_the_main_camera_is_silent(monkeypatch):
    monkeypatch.setattr(spatial_runtime, "_fetch_default_model", lambda: None)
    monkeypatch.setattr(spatial_runtime, "_load_default_estimator", _Wall)
    capabilities = CapabilitySet()
    capabilities.request({Capability.SPATIAL: True, Capability.ENVIRONMENT: False}, confirmed=True)
    around = Surroundings(
        capabilities, rig=None, zones=(), mirror=True, source_kind="frames", real_output=False
    )
    around.look(np.zeros((48, 64, 3), dtype=np.uint8), 0.0)
    assert around.spatial.active
    capabilities.request({Capability.SPATIAL: False})
    page = around.look_without_camera(1.0)
    assert page["spatial"]["status"] == "off" and page["environment"]["error"] == "main camera silent"
    around.close()
    # And the loop asks for it then, after it has carried out what the page wants.
    text = Path("src/holocontrol/app/loop.py").read_text()
    silent = text.split("The main camera stopped delivering")[1].split("key = renderer.poll_key()")[0]
    assert silent.index("carry_out_requests(") < silent.index("look_without_camera(")


def test_the_old_picture_is_marked(monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: shown.append(frame.copy()))
    renderer = CvRenderer()
    renderer.notice("nothing to write on yet")
    assert shown == []
    renderer.show(np.zeros((200, 300, 3), dtype=np.uint8))
    renderer.notice("MAIN CAMERA SILENT")
    assert (shown[0] != shown[1]).any()


def test_without_the_flag_nothing_is_loaded(monkeypatch, tmp_path):
    save_calibration(distance_calibration_path(), "main", CameraCalibration(0.5, 0))

    def forbidden():
        raise AssertionError("must not load")

    assert _run(monkeypatch, tmp_path, forbidden, frames=3) == 0


def test_a_bad_rig_file_stops_the_program_with_the_reason(tmp_path, capsys):
    path = tmp_path / "rig.toml"
    path.write_text('[[sensor]]\nname="a"\ntype="lidarr"\n')
    with pytest.raises(SystemExit) as exit_info:
        main(["--spatial", "--rig", str(path)])
    assert exit_info.value.code == 2
    assert "lidarr" in capsys.readouterr().err


# -- calibration command -------------------------------------------------------


PERSON = Detection("person", 0.9, Box(0.3, 0.1, 0.7, 0.9))


class _Camera:
    def __init__(self):
        self.sequence = 0

    def latest(self):
        self.sequence += 1
        return np.zeros((48, 64, 3), dtype=np.uint8), 0.0, self.sequence


class _Detector:
    def __init__(self, *found):
        self.found = list(found)

    def detect(self, frame):
        return self.found


def _clock():
    now = [0.0]

    def tick():
        now[0] += 0.5
        return now[0]

    return tick


def test_a_person_is_measured_over_several_frames():
    value = calibration_cli.measure(_Camera(), _Detector(PERSON), _Wall(), clock=_clock())
    assert value == pytest.approx(2.0)


@pytest.mark.parametrize("found", [(), (PERSON, PERSON), (Detection("dog", 0.9, PERSON.box),)])
def test_no_person_or_several_cannot_be_measured(found):
    with pytest.raises(CalibrationError, match="one person"):
        calibration_cli.measure(_Camera(), _Detector(*found), _Wall(), clock=_clock())


def test_an_unknown_camera_name_lists_the_known_ones(capsys):
    assert calibration_cli.run_distance_calibrate(default_rig(), "rear", main_device=0) == 2
    assert "cameras: main" in capsys.readouterr().err


def test_a_whole_calibration_saves_the_scale(monkeypatch, capsys):
    from holocontrol.vision import camera, depth_estimator, object_detector

    reported = iter([1.6] * calibration_cli.SAMPLES + [3.2] * calibration_cli.SAMPLES)

    class Estimator(_Wall):
        def estimate(self, frame):
            return np.full((63, 84), next(reported))

    class Camera(_Camera):
        def __init__(self, device):
            super().__init__()

        def close(self):
            pass

    class Detector(_Detector):
        def __init__(self):
            super().__init__(PERSON)

        def close(self):
            pass

    monkeypatch.setattr(camera, "Camera", Camera)
    monkeypatch.setattr(depth_estimator, "DepthEstimator", Estimator)
    monkeypatch.setattr(object_detector, "ObjectDetector", Detector)
    monkeypatch.setattr(calibration_cli.time, "sleep", lambda s: None)
    assert calibration_cli.run_distance_calibrate(default_rig(), "", main_device=2) == 0
    saved = load_calibrations(calibration_cli.distance_calibration_path())["main"]
    assert saved.scale == pytest.approx(1 / 1.6, abs=1e-3)
    assert saved.device == 2
    assert "check it" in capsys.readouterr().out
