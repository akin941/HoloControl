"""The environment runtime: a detector thread the frame loop never waits for."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from holocontrol import config
from holocontrol.app.environment_runtime import EnvironmentRuntime
from holocontrol.environment import Box, Detection
from holocontrol.vision import model_store
from holocontrol.vision.object_detector import detections_from_result

FRAME = np.zeros((48, 64, 3), dtype=np.uint8)
PERSON = Detection("person", 0.9, Box(0.1, 0.1, 0.4, 0.9))
DT = config.ENVIRONMENT_DETECT_INTERVAL_SECONDS


class FakeDetector:
    def __init__(self, result=(PERSON,), gate=None, error=None):
        self.result = list(result)
        self.gate = gate
        self.error = error
        self.frames = []
        self.threads = set()
        self.started = threading.Event()
        self.closed = threading.Event()

    def detect(self, frame):
        self.threads.add(threading.get_ident())
        self.frames.append(frame)
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5)
        if self.error is not None:
            raise self.error
        return list(self.result)

    def close(self):
        self.closed.set()


def _until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.002)
    raise AssertionError("condition not reached")


@pytest.fixture
def runtime():
    created = []

    def make(detector, **kwargs):
        rt = EnvironmentRuntime(lambda: detector, **kwargs)
        created.append((rt, detector))
        return rt

    yield make
    for rt, detector in created:
        if detector.gate is not None:
            detector.gate.set()
        rt.close()


def _wait_running(rt):
    _until(lambda: rt.poll().status == "running")


def test_nothing_is_loaded_until_it_is_switched_on():
    calls = []
    rt = EnvironmentRuntime(lambda: calls.append(1))
    rt.submit(FRAME, 0.0)
    assert calls == []
    assert rt.poll().status == "off"
    rt.close()


def test_loading_and_detecting_happen_off_the_callers_thread(runtime):
    release = threading.Event()
    detector = FakeDetector()
    loader = []

    def slow_factory():
        loader.append(threading.get_ident())
        assert release.wait(5)
        return detector

    rt = EnvironmentRuntime(slow_factory)
    started = time.monotonic()
    rt.set_enabled(True)
    rt.submit(FRAME, 0.0)
    assert time.monotonic() - started < 1.0
    assert rt.poll().status == "loading"
    release.set()
    _wait_running(rt)
    rt.submit(FRAME, 1.0)
    assert detector.started.wait(5)
    me = threading.get_ident()
    assert me not in detector.threads and me not in loader
    rt.close()


def test_a_busy_detector_never_blocks_or_queues_frames(runtime):
    detector = FakeDetector(gate=threading.Event())
    rt = runtime(detector)
    rt.set_enabled(True)
    _wait_running(rt)
    rt.submit(FRAME, 0.0)
    assert detector.started.wait(5)
    started = time.monotonic()
    for i in range(1, 200):
        rt.submit(FRAME, i * 1.0)
    assert time.monotonic() - started < 1.0
    detector.gate.set()
    time.sleep(0.05)
    assert len(detector.frames) == 1


def test_synchronous_mode_respects_the_interval_and_reports_events_once(runtime):
    detector = FakeDetector()
    rt = runtime(detector, synchronous=True)
    rt.set_enabled(True)
    events = []
    for i in range(61):  # two seconds of a 30 fps clip
        rt.submit(FRAME, i / 30.0)
        view = rt.poll()
        events.extend(view.events)
    assert len(detector.frames) == round(2.0 / DT) + 1
    assert [(e.kind, e.id) for e in events] == [("entered", 1)]
    assert view.snapshot.counts == {"person": 1}
    assert rt.poll().events == ()


def test_a_clock_that_jumps_back_does_not_stop_detection(runtime):
    detector = FakeDetector()
    rt = runtime(detector, synchronous=True)
    rt.set_enabled(True)
    rt.submit(FRAME, 100.0)
    rt.submit(FRAME, 0.0)
    assert len(detector.frames) == 2


def test_the_detector_gets_its_own_copy_of_the_frame(runtime):
    detector = FakeDetector(gate=threading.Event())
    rt = runtime(detector)
    rt.set_enabled(True)
    _wait_running(rt)
    frame = FRAME.copy()
    rt.submit(frame, 0.0)
    assert detector.started.wait(5)
    frame[:] = 255  # the overlay may draw on the original
    assert detector.frames[0].max() == 0


@pytest.mark.parametrize("synchronous", [False, True])
def test_a_model_that_cannot_load_is_reported_not_raised(synchronous):
    def broken():
        raise RuntimeError("model download failed")

    rt = EnvironmentRuntime(broken, synchronous=synchronous)
    rt.set_enabled(True)
    _until(lambda: rt.poll().status == "failed")
    assert "model download failed" in rt.poll().error
    rt.submit(FRAME, 0.0)
    rt.close()


@pytest.mark.parametrize("synchronous", [False, True])
def test_a_crashing_detector_is_reported_and_closed(runtime, synchronous):
    detector = FakeDetector(error=ValueError("boom"))
    rt = runtime(detector, synchronous=synchronous)
    rt.set_enabled(True)
    _wait_running(rt)
    rt.submit(FRAME, 0.0)
    _until(lambda: rt.poll().status == "failed")
    assert "boom" in rt.poll().error
    assert detector.closed.wait(5)


def test_it_can_be_switched_on_again_after_a_failure(runtime):
    outcomes = [RuntimeError("offline"), FakeDetector()]

    def factory():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    rt = EnvironmentRuntime(factory)
    rt.set_enabled(True)
    _until(lambda: rt.poll().status == "failed")
    rt.set_enabled(False)
    assert rt.poll().status == "off"
    rt.set_enabled(True)
    _wait_running(rt)
    rt.close()


def test_switching_off_does_not_wait_and_drops_the_late_result(runtime):
    detector = FakeDetector(gate=threading.Event())
    rt = runtime(detector)
    rt.set_enabled(True)
    _wait_running(rt)
    rt.submit(FRAME, 0.0)
    assert detector.started.wait(5)
    started = time.monotonic()
    rt.set_enabled(False)
    assert time.monotonic() - started < 0.5
    detector.gate.set()
    assert detector.closed.wait(5)
    view = rt.poll()
    assert view.status == "off" and view.snapshot.objects == () and view.events == ()


def test_close_is_idempotent_and_releases_the_detector(runtime):
    detector = FakeDetector()
    rt = runtime(detector)
    rt.set_enabled(True)
    _wait_running(rt)
    rt.close()
    rt.close()
    assert detector.closed.is_set()


def test_switched_off_during_the_download_the_model_is_never_built():
    downloading, finish = threading.Event(), threading.Event()
    built = []

    def prepare():
        downloading.set()
        assert finish.wait(5)

    rt = EnvironmentRuntime(lambda: built.append(1), prepare=prepare)
    rt.set_enabled(True)
    assert downloading.wait(5)
    thread = rt._background._worker.thread
    rt.set_enabled(False)
    finish.set()
    thread.join(5)
    assert not thread.is_alive() and built == []


def test_no_download_starts_after_the_last_switch_off():
    closing, prepared = threading.Event(), []

    class SlowToClose(FakeDetector):
        def close(self):
            assert closing.wait(5)

    rt = EnvironmentRuntime(SlowToClose, prepare=lambda: prepared.append(1))
    rt.set_enabled(True)
    _wait_running(rt)
    rt.set_enabled(False)
    rt.set_enabled(True)
    thread = rt._background._worker.thread
    rt.set_enabled(False)
    closing.set()
    thread.join(5)
    assert prepared == [1]


def test_a_thread_that_cannot_start_is_reported_not_raised(monkeypatch):
    def no_threads(self):
        raise RuntimeError("can't start new thread")

    rt = EnvironmentRuntime(FakeDetector)
    monkeypatch.setattr(threading.Thread, "start", no_threads)
    rt.set_enabled(True)
    rt.submit(FRAME, 0.0)
    view = rt.poll()
    assert view.status == "failed" and "can't start new thread" in view.error
    rt.set_enabled(False)
    assert rt.poll().status == "off"


def test_a_frame_that_cannot_be_copied_is_reported_not_raised(runtime):
    class Uncopyable:
        def copy(self):
            raise MemoryError("no memory")

    rt = runtime(FakeDetector())
    rt.set_enabled(True)
    _wait_running(rt)
    rt.submit(Uncopyable(), 0.0)
    assert rt.poll().status == "failed"


# -- the MediaPipe side ---------------------------------------------------


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_pixel_boxes_become_clipped_normalized_boxes():
    result = _Obj(detections=[
        _Obj(
            bounding_box=_Obj(origin_x=-10, origin_y=50, width=110, height=100),
            categories=[_Obj(category_name="dog", score=0.7)],
        ),
        _Obj(bounding_box=_Obj(origin_x=0, origin_y=0, width=1, height=1), categories=[]),
    ])
    assert detections_from_result(result, width=200, height=100) == [
        Detection("dog", 0.7, Box(0.0, 0.5, 0.5, 1.0))
    ]


def test_the_object_model_is_pinned():
    spec = model_store.MODELS["object_detector"]
    assert spec.url.startswith("https://storage.googleapis.com/mediapipe-models/object_detector/")
    assert "/latest/" not in spec.url
    assert len(spec.sha256) == 64 and spec.size_bytes > 1_000_000
