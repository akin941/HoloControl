"""Rig files, the sensor registry, replayed recordings and camera calibration."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess

import pytest

from holocontrol import config
from holocontrol.spatial.calibration import (
    CalibrationError,
    CameraCalibration,
    load_calibrations,
    save_calibration,
    scale_from_samples,
    usable_scales,
)
from holocontrol.spatial.frames import Mount
from holocontrol.spatial.obstacles import ObstacleMap
from holocontrol.spatial.readings import from_distance
from holocontrol.spatial.rig import RigError, default_rig, load_rig
from holocontrol.spatial.sensors import SENSOR_TYPES, open_sensor, register_sensor_type

RIG = """
[vehicle]
near_metres = 0.8
min_height = 0.05

[[sensor]]
name = "front"
type = "camera"
device = 0
hfov_deg = 68
z = 0.4
pitch_deg = -5

[[sensor]]
name = "rear"
type = "camera"
device = 1
yaw_deg = 180
z = 0.5

[[sensor]]
name = "roof"
type = "replay"
path = "roof.jsonl"
range=10
z = 0.6
"""


def _write(tmp_path, text, name="rig.toml"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_rig_file_lists_cameras_and_other_sensors(tmp_path):
    rig = load_rig(_write(tmp_path, RIG))
    assert rig.near_metres == 0.8
    assert (rig.band.low, rig.band.high) == (0.05, config.SPATIAL_MAX_HEIGHT_METRES)
    assert [(c.name, c.device, c.mount.yaw_deg) for c in rig.cameras] == [
        ("front", 0, 0.0), ("rear", 1, 180.0)
    ]
    assert rig.cameras[0].view.hfov_deg == 68
    assert rig.cameras[0].mount == Mount(z=0.4, pitch_deg=-5)
    assert [(s.name, s.type, s.options["path"]) for s in rig.sensors] == [
        ("roof", "replay", "roof.jsonl")
    ]
    assert rig.folder == tmp_path


def test_without_a_file_the_rig_is_the_main_camera():
    rig = default_rig()
    assert [c.name for c in rig.cameras] == ["main"]
    assert rig.sensors == () and rig.near_metres == config.SPATIAL_NEAR_METRES


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not toml [", "not valid TOML"),
        ("[vehicle]\n", "no sensors"),
        ('[[sensor]]\ntype = "camera"\n', "needs a name"),
        ('[[sensor]]\nname = "a"\n', "needs a type"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\n[[sensor]]\nname="a"\ntype="camera"\nz=1\n', "twice"),
        ('[[sensor]]\nname="a"\ntype="lidarr"\n', "lidarr"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\nyaw="left"\n', "yaw"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\nyaw_deg="left"\n', "yaw_deg"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\nhfov_deg=200\n', "hfov_deg"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=nan\n', "z"),
        ("[vehicle]\nnear=1\n", "near"),
        ("[vehicle]\nlength=-1\n", "length"),
        ("[vehicle]\nlength=4\n", "both needed"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\nx=2\n', "outside the vehicle"),
        ('[[sensor]]\nname="a"\ntype="camera"\n', "needs z"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\ndevice=2\n[[sensor]]\nname="b"\ntype="camera"\nz=1\ndevice=2\n', "same device"),
        ("[vehicle]\nmin_height=2\nmax_height=1\n", "min_height"),
        ('[[sensor]]\nname="a"\ntype="camera"\nz=1\n[[sensor]]\nname="b"\ntype="camera"\nz=1\n', "device"),
    ],
)
def test_mistakes_in_a_rig_file_are_named(tmp_path, text, message):
    with pytest.raises(RigError, match=message):
        load_rig(_write(tmp_path, text))


def test_a_missing_rig_file_is_named(tmp_path):
    with pytest.raises(RigError, match=r"nowhere\.toml"):
        load_rig(tmp_path / "nowhere.toml")


# -- sensors --------------------------------------------------------------


def _replay(tmp_path, lines, extra=""):
    (tmp_path / "rec.jsonl").write_text("\n".join(json.dumps(line) for line in lines))
    rig = load_rig(_write(
        tmp_path, f'[[sensor]]\nname="s"\ntype="replay"\npath="rec.jsonl"\nrange=10\n{extra or "z=0"}'
    ))
    return open_sensor(rig.sensors[0], rig)


def test_a_recording_plays_back_against_the_callers_clock(tmp_path):
    sensor = _replay(tmp_path, [
        {"t": 10.0, "kind": "distance", "distance": 3.0},
        {"t": 10.5, "kind": "distance", "distance": 1.0},
        {"t": 11.0, "kind": "distance", "distance": None},
    ])
    assert [r.t for r in sensor.poll(200.0)] == [200.0]
    assert sensor.poll(200.1) == []
    late = sensor.poll(201.2)
    assert [r.t for r in late] == [200.5, 201.0]
    assert len(late[1].points) == 0 and len(late[1].open_bearings) > 0
    assert sensor.poll(500.0) == []


def test_a_looping_recording_starts_again(tmp_path):
    sensor = _replay(
        tmp_path,
        [{"t": 0.0, "kind": "distance", "distance": 3.0}, {"t": 0.5, "kind": "distance", "distance": 1.0}],
        extra="loop=true\nz=0",
    )
    times = [r.t for i in range(30) for r in sensor.poll(i * 0.1)]
    assert len(times) > 4 and times == sorted(times)
    # A long pause does not make it work through every loop it missed.
    assert len(sensor.poll(1_000_000.0)) <= 2


def test_recorded_scans_and_clouds_reach_the_map(tmp_path):
    scan = {"t": 0, "kind": "scan", "start_deg": 0, "step_deg": 1, "ranges": [None] * 90 + [0.7] * 5 + [None] * 265}
    cloud = {"t": 0, "kind": "points", "points": [[2.0, 0.0, 1.0]] * 6}
    world = ObstacleMap()
    for reading in _replay(tmp_path, [scan], extra="z=0.2").poll(0.0):
        world.add(reading)
    states = {s.name: s for s in world.evaluate(0.0).sectors}
    assert states["left"].state == "near" and states["behind"].state == "clear"
    for reading in _replay(tmp_path, [cloud]).poll(0.0):
        world.add(reading)
    assert {s.name: s for s in world.evaluate(0.0).sectors}["ahead"].distance == pytest.approx(2.0)


def test_a_broken_recording_says_which_line(tmp_path):
    with pytest.raises(RigError, match=r"rec\.jsonl:2"):
        _replay(tmp_path, [{"t": 0, "kind": "distance", "distance": 1}, {"t": 1, "kind": "smell"}])
    with pytest.raises(RigError, match="empty"):
        _replay(tmp_path, [])


def test_a_new_sensor_type_needs_only_an_adapter(tmp_path):
    class Bumper:
        def __init__(self, config, rig):
            self.name, self.mount = config.name, config.mount

        def poll(self, t):
            return [from_distance(self.name, t, 0.1, self.mount, max_range=10.0)]

        def close(self):
            pass

    register_sensor_type("bumper", Bumper)
    try:
        rig = load_rig(_write(tmp_path, '[[sensor]]\nname="b"\ntype="bumper"\nz=0\nyaw_deg=180\n'))
        world = ObstacleMap()
        for reading in open_sensor(rig.sensors[0], rig).poll(1.0):
            world.add(reading)
        assert [e.sector for e in world.evaluate(1.0).events] == ["behind"]
        with pytest.raises(ValueError, match="bumper"):
            register_sensor_type("bumper", Bumper)
    finally:
        del SENSOR_TYPES["bumper"]


def test_the_shipped_example_rig_works():
    path = pathlib.Path("examples/rig_camera_and_lidar.toml")
    rig = load_rig(path)
    world = ObstacleMap(rig.near_metres)
    sensors = [open_sensor(s, rig) for s in rig.sensors]
    events = []
    for i in range(120):
        for sensor in sensors:
            for reading in sensor.poll(i * 0.1):
                world.add(reading)
        events += [(e.kind, e.sector) for e in world.evaluate(i * 0.1).events]
    assert ("near", "left") in events and ("cleared", "left") in events


# -- calibration ------------------------------------------------------------


def test_the_scale_corrects_what_the_model_reported():
    result = scale_from_samples([(1.0, 1.6), (2.0, 3.2)])
    assert result.scale == pytest.approx(1 / 1.6)
    assert result.disagreement == pytest.approx(0.0)


def test_samples_that_disagree_are_refused():
    with pytest.raises(CalibrationError, match="disagree"):
        scale_from_samples([(1.0, 1.6), (2.0, 1.7)])


@pytest.mark.parametrize("samples", [[], [(1.0, 1.6)], [(1.0, 0.0), (2.0, 3.0)], [(1.0, math.nan), (2.0, 3.0)]])
def test_unusable_samples_are_refused(samples):
    with pytest.raises(CalibrationError):
        scale_from_samples(samples)


def test_an_impossible_scale_is_refused():
    with pytest.raises(CalibrationError, match="plausible"):
        scale_from_samples([(1.0, 20.0), (2.0, 40.0)])


def test_calibrations_are_kept_per_camera(tmp_path):
    path = tmp_path / "sub" / "distance_calibration.json"
    assert load_calibrations(path) == {}
    save_calibration(path, "front", CameraCalibration(0.62, 0))
    save_calibration(path, "rear", CameraCalibration(0.7, 1))
    assert save_calibration(path, "front", CameraCalibration(0.6, 0)) is None
    assert load_calibrations(path) == {
        "front": CameraCalibration(0.6, 0), "rear": CameraCalibration(0.7, 1)
    }


@pytest.mark.parametrize("entry", ['{"scale": "x", "device": 0}', '{"scale": -1, "device": 0}', '{"scale": 50, "device": 0}', '{"scale": 1}', "1"])
def test_a_damaged_calibration_file_is_refused_not_guessed(tmp_path, entry):
    path = tmp_path / "c.json"
    for text in ("{", "[]", f'{{"cameras": {{"front": {entry}}}}}'):
        path.write_text(text)
        with pytest.raises(CalibrationError, match=r"c\.json"):
            load_calibrations(path)


def test_a_damaged_file_is_moved_aside_not_erased(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"cameras": {"rear": {"scale": "0,7", "device": 1}}}')
    moved = save_calibration(path, "front", CameraCalibration(0.6, 0))
    assert "0,7" in moved.read_text()
    assert list(load_calibrations(path)) == ["front"]


def test_a_calibration_belongs_to_the_camera_it_was_made_on(tmp_path):
    saved = {"main": CameraCalibration(0.6, 0)}
    scales, reasons = usable_scales(default_rig().with_main_device(0).cameras, saved)
    assert (scales, reasons) == ({"main": 0.6}, {})
    scales, reasons = usable_scales(default_rig().with_main_device(1).cameras, saved)
    assert scales == {} and "calibrated on camera 0, now on 1" in reasons["main"]
    # With a recording there is no device to compare.
    assert usable_scales(default_rig().cameras, saved)[0] == {"main": 0.6}


def test_the_main_camera_cannot_also_be_an_extra_one(tmp_path):
    rig = load_rig(_write(tmp_path, '[[sensor]]\nname="a"\ntype="camera"\nz=1\n[[sensor]]\nname="b"\ntype="camera"\nz=1\ndevice=0\n'))
    assert [c.device for c in rig.with_main_device(1).cameras] == [1, 0]
    with pytest.raises(RigError, match="same device"):
        rig.with_main_device(0)


def test_the_example_recording_is_in_the_repository():
    # *.jsonl is ignored in general, and this suite needs the file.
    tracked = subprocess.run(["git", "ls-files", "examples"], capture_output=True, text=True, check=False)
    if tracked.returncode != 0:
        pytest.skip("not a git checkout")
    assert "examples/lidar_walkby.jsonl" in tracked.stdout
