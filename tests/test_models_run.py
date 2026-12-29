"""Every pinned model is fetched, loaded and run once. Only where asked for, as it downloads
some 170 MB: ``HOLOCONTROL_TEST_MODELS=1``."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("HOLOCONTROL_TEST_MODELS"), reason="set HOLOCONTROL_TEST_MODELS=1"
)

ROOM = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


def _timed(name, run, times=5):
    run(0)
    began = time.perf_counter()
    for i in range(1, times + 1):
        answer = run(i)
    print(f"\n{name}: {(time.perf_counter() - began) / times * 1000:.0f} ms a picture")
    return answer


def test_hands():
    from holocontrol.vision.hand_tracker import HandTracker

    tracker = HandTracker()
    assert _timed("hands", lambda i: tracker.detect(ROOM, t_ms=33 * i), 15) == []
    tracker.close()


def test_face():
    from holocontrol.vision.face_tracker import FaceTracker

    tracker = FaceTracker(detect_every_n_frames=1)
    reading = _timed("face", lambda i: tracker.process(ROOM, 33 * i))
    assert reading is None or not reading.present
    tracker.close()


def test_people_animals_vehicles():
    from holocontrol.app.environment_runtime import _fetch_default_model
    from holocontrol.vision.object_detector import ObjectDetector

    _fetch_default_model()
    detector = ObjectDetector()
    assert isinstance(_timed("objects", lambda i: detector.detect(ROOM)), list)
    detector.close()


def test_fire():
    from holocontrol.app.fire_runtime import _fetch_default_model, _load_default_classifier

    _fetch_default_model()
    classifier = _load_default_classifier()
    look = _timed("fire", lambda i: classifier.look(ROOM))
    assert all(0.0 <= v <= 1.0 for v in look.scores.values())
    classifier.close()


def test_depth():
    from holocontrol.app.spatial_runtime import _fetch_default_model, _load_default_estimator

    _fetch_default_model()
    estimator = _load_default_estimator()
    depth = _timed("depth", lambda i: estimator.estimate(ROOM), 3)
    assert depth.ndim == 2 and np.isfinite(depth).all() and (depth > 0).all()
    estimator.close()
