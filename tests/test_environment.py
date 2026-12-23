"""The pure environment tracker: detections in, tracked objects and events out."""

from __future__ import annotations

import pathlib
import re

import pytest

from holocontrol import config
from holocontrol.environment import (
    LABEL_GROUPS,
    Box,
    Detection,
    EnvironmentTracker,
)

DT = config.ENVIRONMENT_DETECT_INTERVAL_SECONDS
LEFT_BOX = Box(0.1, 0.2, 0.3, 0.8)
RIGHT_BOX = Box(0.6, 0.2, 0.8, 0.8)


def _det(label="person", score=0.8, box=LEFT_BOX):
    return Detection(label, score, box)


def _run(tracker, frames, start=0.0):
    """Feed one detection list per detector interval; return last snapshot and all events."""
    events = []
    snapshot = None
    for i, detections in enumerate(frames):
        snapshot, new = tracker.update(detections, start + i * DT)
        events.extend(new)
    return snapshot, events


def _frames_for(seconds):
    return int(seconds / DT) + 2


def test_an_object_enters_once_after_being_confirmed():
    snapshot, events = _run(EnvironmentTracker(), [[_det()]] * 10)
    assert [(e.kind, e.id, e.label, e.group) for e in events] == [
        ("entered", 1, "person", "person")
    ]
    assert [(o.id, o.label) for o in snapshot.objects] == [(1, "person")]
    assert snapshot.counts == {"person": 1}


def test_a_single_frame_ghost_is_never_reported():
    snapshot, events = _run(EnvironmentTracker(), [[_det("dog", 0.9)]] + [[]] * 20)
    assert events == []
    assert snapshot.objects == ()


def test_unconfirmed_objects_are_not_in_the_snapshot():
    snapshot, _ = _run(EnvironmentTracker(), [[_det()]])
    assert snapshot.objects == ()


def test_a_weak_detection_keeps_a_track_but_never_starts_one():
    weak = (config.ENVIRONMENT_KEEP_SCORE + config.ENVIRONMENT_START_SCORE) / 2
    snapshot, events = _run(EnvironmentTracker(), [[_det(score=weak)]] * 10)
    assert events == [] and snapshot.objects == ()

    frames = [[_det()]] * 5 + [[_det(score=weak)]] * _frames_for(config.ENVIRONMENT_EXIT_SECONDS)
    snapshot, events = _run(EnvironmentTracker(), frames)
    assert [e.kind for e in events] == ["entered"]
    assert len(snapshot.objects) == 1


def test_a_short_dropout_is_bridged_with_the_same_number():
    gap = [[]] * int(config.ENVIRONMENT_EXIT_SECONDS / DT - 1)
    snapshot, events = _run(EnvironmentTracker(), [[_det()]] * 5 + gap + [[_det()]] * 5)
    assert [e.kind for e in events] == ["entered"]
    assert [o.id for o in snapshot.objects] == [1]


def test_leaving_is_reported_once_with_how_long_it_was_seen():
    frames = [[_det("dog")]] * 11 + [[]] * _frames_for(config.ENVIRONMENT_EXIT_SECONDS)
    snapshot, events = _run(EnvironmentTracker(), frames)
    assert [(e.kind, e.id, e.label) for e in events] == [("entered", 1, "dog"), ("left", 1, "dog")]
    assert events[1].duration_seconds == pytest.approx(10 * DT)
    assert snapshot.objects == ()


def test_two_people_keep_their_own_numbers_when_detection_order_changes():
    a, b = _det(box=LEFT_BOX), _det(box=RIGHT_BOX)
    snapshot, events = _run(EnvironmentTracker(), [[a, b], [b, a]] * 5)
    assert [e.kind for e in events] == ["entered", "entered"]
    assert {o.id: o.box for o in snapshot.objects} == {1: LEFT_BOX, 2: RIGHT_BOX}


def test_a_moving_object_keeps_its_number():
    frames = [[_det(box=Box(0.1 + i * 0.04, 0.2, 0.3 + i * 0.04, 0.8))] for i in range(12)]
    snapshot, events = _run(EnvironmentTracker(), frames)
    assert [e.kind for e in events] == ["entered"]
    assert snapshot.objects[0].box.x0 == pytest.approx(0.54)


def test_a_misread_animal_keeps_its_name_and_number():
    frames = [[_det("dog", 0.8)]] * 6 + [[_det("cat", 0.6)]] + [[_det("dog", 0.8)]] * 3
    tracker = EnvironmentTracker()
    labels = set()
    for i, frame in enumerate(frames):
        snapshot, _ = tracker.update(frame, i * DT)
        labels |= {(o.id, o.label) for o in snapshot.objects}
    assert labels == {(1, "dog")}


def test_a_person_is_never_matched_to_a_vehicle_in_the_same_place():
    frames = [[_det("person")]] * 5 + [[_det("car")]] * 5
    _, events = _run(EnvironmentTracker(), frames)
    assert [(e.kind, e.group) for e in events] == [("entered", "person"), ("entered", "vehicle")]


def test_one_animal_reported_under_two_names_is_one_object():
    both = [_det("cat", 0.6), _det("dog", 0.8, Box(0.1, 0.2, 0.3, 0.79))]
    snapshot, events = _run(EnvironmentTracker(), [both] * 8)
    assert [e.label for e in events] == ["dog"]
    assert len(snapshot.objects) == 1


def test_labels_outside_the_three_groups_are_ignored():
    assert "chair" not in LABEL_GROUPS
    snapshot, events = _run(EnvironmentTracker(), [[_det("chair", 0.99)]] * 8)
    assert events == [] and snapshot.objects == ()
    assert set(LABEL_GROUPS.values()) == {"person", "animal", "vehicle"}


def test_time_going_backwards_does_not_stop_tracking_or_invent_events():
    tracker = EnvironmentTracker()
    _run(tracker, [[_det()]] * 10, start=100.0)
    snapshot, events = _run(tracker, [[_det()]] * 10, start=0.0)
    assert events == []
    assert [o.id for o in snapshot.objects] == [1]
    assert snapshot.objects[0].age_seconds >= 0.0
    # Leaving still works on the new clock.
    _, events = _run(tracker, [[]] * _frames_for(config.ENVIRONMENT_EXIT_SECONDS), start=10 * DT)
    assert [e.kind for e in events] == ["left"]


def test_mirroring_flips_boxes_left_to_right():
    box = LEFT_BOX.mirrored()
    assert (box.x0, box.x1) == pytest.approx((0.7, 0.9))
    assert (box.y0, box.y1) == (0.2, 0.8)
    snapshot, _ = _run(EnvironmentTracker(), [[_det()]] * 5)
    assert snapshot.mirrored().objects[0].box == box


def test_iou():
    assert LEFT_BOX.iou(LEFT_BOX) == pytest.approx(1.0)
    assert LEFT_BOX.iou(RIGHT_BOX) == 0.0
    assert Box(0, 0, 0, 0).iou(Box(0, 0, 0, 0)) == 0.0


def test_thresholds_keep_their_hysteresis():
    assert config.ENVIRONMENT_KEEP_SCORE < config.ENVIRONMENT_START_SCORE
    assert config.ENVIRONMENT_EXIT_SECONDS > config.ENVIRONMENT_DETECT_INTERVAL_SECONDS * 2


def test_environment_holds_no_clock():
    assert "import time" not in pathlib.Path("src/holocontrol/environment.py").read_text()


def test_nothing_that_drives_input_can_import_environment_code():
    pattern = re.compile(r"\benvironment(_runtime)?\b|object_detector|\bzones\b")
    root = pathlib.Path("src/holocontrol")
    paths = [p for pkg in ("gestures", "cursor") for p in (root / pkg).rglob("*.py")]
    paths += [root / "app" / "session.py", root / "app" / "outputs.py"]
    paths += (root / "platform").rglob("*.py")
    imports = re.compile(r"^\s*(from|import)\s.*$", re.M)
    for path in paths:
        for match in imports.finditer(path.read_text()):
            assert not pattern.search(match.group(0)), f"{path}: {match.group(0)}"
