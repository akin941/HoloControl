"""The spatial runtime: several cameras and sensors behind one switch."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from holocontrol import config
from holocontrol.app.spatial_runtime import SpatialRuntime
from holocontrol.environment import Box
from holocontrol.spatial.frames import CameraView, Mount
from holocontrol.spatial.readings import from_distance
from holocontrol.spatial.rig import CameraConfig, Rig, SensorConfig, default_rig
from holocontrol.spatial.sensors import SENSOR_TYPES, register_sensor_type

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)
DT = config.SPATIAL_DEPTH_INTERVAL_SECONDS
VIEW = CameraView(65.0)
FRONT = CameraConfig("front", None, VIEW, Mount(z=1.0))
REAR = CameraConfig("rear", 1, VIEW, Mount(z=1.0, yaw_deg=180))


def _until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("condition not reached")


class FakeDepth:
    """Model depth is read from the frame's first pixel, in decimetres."""

    def __init__(self, error=None):
        self.error, self.calls, self.closed = error, 0, False

    def estimate(self, frame):
        self.calls += 1
        if self.error:
            raise self.error
        return np.full((63, 84), frame[0, 0, 0] / 10.0)

    def close(self):
        self.closed = True


class FakeCamera:
    def __init__(self, value=20):
        self.value, self.sequence, self.t, self.closed = value, 0, 0.0, False

    def latest(self):
        if self.sequence == 0:
            return None, 0.0, 0
        return np.full((48, 64, 3), self.value, dtype=np.uint8), self.t, self.sequence

    def close(self):
        self.closed = True


def _frame(decimetres):
    return np.full((48, 64, 3), decimetres, dtype=np.uint8)


def _runtime(rig, scales, depth, **kwargs):
    kwargs.setdefault("synchronous", True)
    rt = SpatialRuntime(rig, scales, estimator_factory=lambda: depth, **kwargs)
    rt.set_enabled(True)
    return rt


def _sector(view, name):
    return next(s for s in view.snapshot.sectors if s.name == name)


def _health(view):
    return {s.name: s.status for s in view.sensors}


def test_the_calibrated_distance_reaches_the_map():
    rt = _runtime(Rig((FRONT,)), {"front": 0.5}, FakeDepth())
    rt.submit(_frame(40), 0.0)  # the model says 4 m, the camera needs x 0.5
    view = rt.poll(0.0)
    assert _sector(view, "ahead").distance == pytest.approx(2.0, abs=0.1)
    assert _health(view) == {"front": "ok"}


def test_an_uncalibrated_camera_reports_no_distance_and_says_why():
    depth = FakeDepth()
    rt = _runtime(default_rig(), {}, depth)
    rt.submit(_frame(10), 0.0)
    view = rt.poll(0.0)
    assert {s.state for s in view.snapshot.sectors} == {"unknown"}
    assert _health(view) == {"main": "uncalibrated"}
    assert "--distance-calibrate" in view.sensors[0].detail
    assert depth.calls == 0
    assert rt.distance_of(Box(0, 0, 1, 1), 0.0) is None


def test_two_cameras_take_turns_and_cover_front_and_back():
    rear = FakeCamera(30)
    depth = FakeDepth()
    rt = _runtime(Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, depth, open_camera=lambda d: rear)
    for i in range(6):
        t = i * DT
        rear.sequence, rear.t = i + 1, t
        rt.submit(_frame(20), t)
        view = rt.poll(t)
    assert depth.calls == 6
    assert _sector(view, "ahead").distance == pytest.approx(2.0, abs=0.1)
    assert _sector(view, "behind").distance == pytest.approx(3.0, abs=0.1)


def test_the_other_camera_goes_on_while_the_main_one_is_silent():
    rear = FakeCamera(30)
    rt = _runtime(Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, FakeDepth(), open_camera=lambda d: rear)
    rt.submit(_frame(20), 0.0)
    for i in range(1, 12):
        rear.sequence, rear.t = i, i * DT
        rt.submit(None, i * DT)
        view = rt.poll(i * DT)
    assert _health(view) == {"front": "stale", "rear": "ok"}
    assert _sector(view, "behind").state == "obstacle"
    assert _sector(view, "ahead").state == "unknown"


def test_the_blind_zone_under_a_camera_is_stated():
    rt = _runtime(Rig((FRONT,)), {"front": 1.0}, FakeDepth())
    rt.submit(_frame(20), 0.0)
    assert "nearer than 1.5 m" in rt.poll(0.0).sensors[0].detail


def test_a_camera_that_cannot_be_opened_leaves_the_others_working():
    def broken(device):
        raise RuntimeError(f"no camera {device}")

    rt = _runtime(Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, FakeDepth(), open_camera=broken)
    rt.submit(_frame(20), 0.0)
    view = rt.poll(0.0)
    assert view.status == "running"
    assert _health(view) == {"front": "ok", "rear": "failed"}
    assert "no camera 1" in view.sensors[1].detail
    assert _sector(view, "behind").state == "unknown"


def test_an_unplugged_camera_goes_stale_and_its_side_unknown():
    rear = FakeCamera(10)
    rear.sequence = 1
    rt = _runtime(Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, FakeDepth(), open_camera=lambda d: rear)
    for i in range(20):  # the rear camera never delivers a second frame
        rt.submit(_frame(20), i * DT)
        view = rt.poll(i * DT)
    assert _health(view) == {"front": "ok", "rear": "stale"}
    assert _sector(view, "behind").state == "unknown"
    assert _sector(view, "ahead").state == "obstacle"


@pytest.fixture
def sonar():
    """Registers sensor type "fake"; the returned dict controls it."""
    control = {"distance": 1.0, "error": None, "closed": 0, "open_error": None}

    class Sonar:
        def __init__(self, sensor, rig):
            if control["open_error"]:
                raise control["open_error"]
            self.sensor = sensor

        def poll(self, t):
            if control["error"]:
                raise control["error"]
            return [from_distance(self.sensor.name, t, control["distance"], self.sensor.mount, max_range=10.0)]

        def close(self):
            control["closed"] += 1

    register_sensor_type("fake", Sonar)
    yield control
    del SENSOR_TYPES["fake"]


BACK = SensorConfig("back", "fake", Mount(yaw_deg=180))


def test_a_distance_sensor_is_read_on_every_frame_between_depth_runs(sonar):
    rt = _runtime(Rig((FRONT,), (BACK,)), {"front": 1.0}, FakeDepth())
    rt.submit(_frame(50), 0.0)
    rt.poll(0.0)
    sonar["distance"] = 0.4
    view = rt.poll(0.03)
    assert _sector(view, "behind").distance == pytest.approx(0.4)
    assert _sector(view, "ahead").state == "obstacle"


def test_other_sensors_work_without_any_calibrated_camera(sonar):
    rt = _runtime(Rig((FRONT,), (BACK,)), {}, FakeDepth())
    rt.submit(FRAME, 0.0)
    view = rt.poll(0.0)
    assert _sector(view, "behind").state == "near"


def test_a_depth_failure_does_not_stop_the_other_sensors(sonar):
    depth = FakeDepth(error=RuntimeError("model broke"))
    rt = _runtime(Rig((FRONT,), (BACK,)), {"front": 1.0}, depth)
    for i in range(4):
        rt.submit(FRAME, i * DT)
        view = rt.poll(i * DT)
    assert view.status == "running"
    assert _health(view) == {"front": "failed", "back": "ok"}
    assert "model broke" in view.sensors[0].detail
    assert _sector(view, "behind").state == "near"
    assert depth.calls == 1  # not retried on every frame


def test_a_model_that_cannot_load_keeps_the_other_sensors(sonar):
    def broken():
        raise RuntimeError("onnxruntime is not installed")

    rt = SpatialRuntime(
        Rig((FRONT,), (BACK,)), {"front": 1.0}, estimator_factory=broken, synchronous=True
    )
    rt.set_enabled(True)
    rt.submit(FRAME, 0.0)
    view = rt.poll(0.0)
    assert _health(view) == {"front": "failed", "back": "ok"}


def test_with_nothing_left_to_run_the_whole_thing_reports_failure():
    def broken():
        raise RuntimeError("onnxruntime is not installed")

    rt = SpatialRuntime(Rig((FRONT,)), {"front": 1.0}, estimator_factory=broken, synchronous=True)
    rt.set_enabled(True)
    view = rt.poll(0.0)
    assert view.status == "failed" and "onnxruntime is not installed" in view.error


@pytest.mark.parametrize("when", ["open_error", "error"])
def test_a_failing_sensor_is_reported_and_its_side_unknown(sonar, when):
    sonar[when] = OSError("cable")
    rt = _runtime(Rig((FRONT,), (BACK,)), {"front": 1.0}, FakeDepth())
    rt.submit(_frame(20), 0.0)
    view = rt.poll(0.0)
    assert _health(view) == {"front": "ok", "back": "failed"}
    assert "cable" in view.sensors[1].detail
    assert _sector(view, "behind").state == "unknown"


def test_switching_off_clears_everything_and_releases_the_devices(sonar):
    rear, depth = FakeCamera(), FakeDepth()
    rt = _runtime(
        Rig((FRONT, REAR), (BACK,)), {"front": 1.0, "rear": 1.0}, depth, open_camera=lambda d: rear
    )
    rt.submit(_frame(10), 0.0)
    assert _sector(rt.poll(0.0), "ahead").state == "near"
    rt.set_enabled(False)
    view = rt.poll(0.1)
    assert view.status == "off" and not view.active
    assert {s.state for s in view.snapshot.sectors} == {"unknown"} and view.snapshot.events == ()
    assert depth.closed and rear.closed and sonar["closed"] == 1
    assert rt.distance_of(Box(0, 0, 1, 1), 0.1) is None
    rt.set_enabled(True)
    rt.submit(_frame(10), 1.0)
    assert [e.kind for e in rt.poll(1.0).snapshot.events].count("near") >= 1


def test_the_frame_loop_never_waits_for_devices_or_the_model():
    def slow(device=None):
        time.sleep(0.4)
        return FakeCamera()

    def slow_model():
        time.sleep(0.4)
        return FakeDepth()

    rt = SpatialRuntime(
        Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, estimator_factory=slow_model, open_camera=slow
    )
    started = time.monotonic()
    rt.set_enabled(True)
    rt.submit(FRAME, 0.0)
    assert rt.poll(0.0).status == "loading"
    assert time.monotonic() - started < 0.2
    rt.close()


def test_nothing_is_opened_after_switching_off():
    opened, building = [], threading.Event()
    proceed = threading.Event()

    def model():
        building.set()
        assert proceed.wait(5)
        return FakeDepth()

    rt = SpatialRuntime(
        Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, estimator_factory=model,
        open_camera=lambda d: opened.append(d) or FakeCamera(),
    )
    rt.set_enabled(True)
    assert building.wait(5)
    rt.set_enabled(False)
    proceed.set()
    rt._background._previous.join(5)
    assert opened == []


def test_off_and_on_again_waits_until_the_camera_is_released():
    held = []

    class Exclusive(FakeCamera):
        def __init__(self):
            if held:
                raise RuntimeError("device busy")
            held.append(1)
            super().__init__()

        def close(self):
            time.sleep(0.2)
            held.clear()

    rt = SpatialRuntime(
        Rig((FRONT, REAR)), {"front": 1.0, "rear": 1.0}, estimator_factory=FakeDepth,
        open_camera=lambda d: Exclusive(),
    )
    for wanted in (True, False, True):
        rt.set_enabled(wanted)
        if wanted:
            _until(lambda: rt.poll(0.0).status == "running")
    rt.submit(_frame(20), 0.0)
    _until(lambda: _health(rt.poll(0.0))["front"] == "ok")
    assert _health(rt.poll(0.0))["rear"] == "waiting"
    rt.close()


def test_a_camera_that_breaks_later_does_not_stop_the_rest(sonar):
    class Breaking(FakeCamera):
        def latest(self):
            raise OSError("usb gone")

    rt = _runtime(
        Rig((FRONT, REAR), (BACK,)), {"front": 1.0, "rear": 1.0}, FakeDepth(),
        open_camera=lambda d: Breaking(),
    )
    for i in range(4):
        rt.submit(_frame(20), i * DT)
        view = rt.poll(i * DT)
    assert _health(view) == {"front": "ok", "rear": "failed", "back": "ok"}


def test_a_depth_map_of_the_wrong_shape_fails_only_that_camera(sonar):
    class Flat(FakeDepth):
        def estimate(self, frame):
            return np.zeros(7)

    rt = _runtime(Rig((FRONT,), (BACK,)), {"front": 1.0}, Flat())
    rt.submit(FRAME, 0.0)
    view = rt.poll(0.0)
    assert view.status == "running"
    assert _health(view) == {"front": "failed", "back": "ok"}


def test_a_driver_that_hangs_only_makes_its_own_sensor_stale(sonar):
    release = threading.Event()
    calls = []

    class Hanging:
        def __init__(self, sensor, rig):
            self.sensor = sensor

        def poll(self, t):
            calls.append(threading.get_ident())
            if len(calls) > 1:
                release.wait(10)
            return [from_distance(self.sensor.name, t, 3.0, self.sensor.mount, max_range=10.0)]

        def close(self):
            pass

    register_sensor_type("hanging", Hanging)
    try:
        rt = SpatialRuntime(Rig((), (SensorConfig("slow", "hanging", Mount()), BACK)), {})
        rt.set_enabled(True)
        _until(lambda: rt.poll(time.monotonic()).status == "running")
        rt.submit(FRAME, time.monotonic())
        _until(lambda: _health(rt.poll(time.monotonic())).get("slow") == "stale")
        started = time.monotonic()
        view = rt.poll(started)
        assert time.monotonic() - started < 0.1
        assert _health(view)["back"] == "ok"
        assert threading.get_ident() not in calls
    finally:
        release.set()
        rt.close()
        del SENSOR_TYPES["hanging"]


def test_a_reading_newer_than_the_frame_still_counts(sonar):
    class Ahead:
        def __init__(self, sensor, rig):
            self.sensor = sensor

        def poll(self, t):
            return [from_distance(self.sensor.name, t + 0.02, 3.0, self.sensor.mount, beam_deg=60, max_range=10.0)]

        def close(self):
            pass

    register_sensor_type("ahead", Ahead)
    try:
        rt = _runtime(Rig((), (SensorConfig("s", "ahead", Mount()),)), {}, FakeDepth())
        rt.submit(FRAME, 1.0)
        assert _sector(rt.poll(1.0), "ahead").distance == pytest.approx(3.0)
        # A frame stamped a moment before the last poll is not a restart.
        assert _sector(rt.poll(0.99), "ahead").distance == pytest.approx(3.0)
    finally:
        del SENSOR_TYPES["ahead"]


def test_the_reason_a_camera_is_not_calibrated_is_shown():
    rt = _runtime(default_rig(), {}, FakeDepth(), uncalibrated={"main": "calibrated on camera 0"})
    rt.submit(FRAME, 0.0)
    assert rt.poll(0.0).sensors[0].detail == "calibrated on camera 0"


def test_the_distance_of_an_object_is_the_depth_inside_its_box():
    class HalfDepth(FakeDepth):
        def estimate(self, frame):
            depth = np.full((60, 80), 6.0)
            depth[:, 50:70] = 2.0
            return depth

    rt = _runtime(Rig((FRONT,)), {"front": 1.0}, HalfDepth())
    rt.submit(FRAME, 0.0)
    rt.poll(0.0)
    assert rt.distance_of(Box(0.60, 0.1, 0.90, 0.9), 0.0) == pytest.approx(2.0, abs=0.2)
    assert rt.distance_of(Box(0.05, 0.1, 0.45, 0.9), 0.0) == pytest.approx(6.0, abs=0.6)
    assert rt.distance_of(Box(0.5, 0.5, 0.5, 0.5), 0.0) is None
    assert rt.distance_of(Box(0.60, 0.1, 0.90, 0.9), 60.0) is None  # too old
