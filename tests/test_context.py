"""Tests for T30 context signals (attention / fatigue / expression),
advisory only. Everything here is synthetic FaceReading sequences -- no
camera, no real model.
"""

from __future__ import annotations

import dataclasses

from holocontrol import config
from holocontrol.context import (
    ATTENTION_AWAY,
    ATTENTION_PRESENT,
    ATTENTION_UNKNOWN,
    EXPRESSION_NEUTRAL,
    FATIGUE_ELEVATED,
    FATIGUE_LOW,
    ContextTracker,
)
from holocontrol.vision.face_tracker import FaceReading


def _face(
    *,
    present=True,
    yaw=0.0,
    pitch=0.0,
    eye_open=0.9,
    blink_left=0.0,
    blink_right=0.0,
    **extra_blendshapes,
) -> FaceReading:
    blendshapes = {"eyeBlinkLeft": blink_left, "eyeBlinkRight": blink_right, **extra_blendshapes}
    return FaceReading(
        present=present,
        blendshapes=blendshapes,
        head_yaw=yaw,
        head_pitch=pitch,
        head_roll=0.0,
        eye_openness_left=eye_open,
        eye_openness_right=eye_open,
        detection_score=1.0,
        stale_frames=0,
    )


def _feed(tracker: ContextTracker, samples: list[tuple[float, FaceReading | None]]):
    """samples: list of (t, face). dt is derived from consecutive t's."""
    snapshot = None
    events: list = []
    prev_t = samples[0][0]
    for t, face in samples:
        dt = t - prev_t
        prev_t = t
        snapshot, new_events = tracker.update(face, t, dt)
        events.extend(new_events)
    return snapshot, events


def test_attention_present_when_facing_forward_with_open_eyes():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), _face()) for i in range(10)]
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.attention == ATTENTION_PRESENT


def test_attention_needs_sustained_away_before_reporting_lost():
    tracker = ContextTracker()
    # Establish PRESENT first.
    samples = [(i * (1 / 30), _face()) for i in range(10)]
    _feed(tracker, samples)
    # A brief one-second glance away.
    t0 = 10 * (1 / 30)
    glance = [(t0 + i * (1 / 30), _face(yaw=80.0)) for i in range(1, 31)]  # ~1s
    snapshot, events = _feed(tracker, glance)
    assert snapshot.attention == ATTENTION_PRESENT
    assert not any(e.kind == "attention_lost" for e in events)


def test_attention_is_unknown_when_no_face_is_detected():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), None) for i in range(5)]
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.attention == ATTENTION_UNKNOWN
    assert snapshot.attention != ATTENTION_AWAY


def test_sustained_away_eventually_reports_lost():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), _face()) for i in range(10)]
    _feed(tracker, samples)
    t0 = 10 * (1 / 30)
    away = [
        (t0 + i * (1 / 30), _face(yaw=80.0))
        for i in range(1, int(config.CONTEXT_ATTENTION_AWAY_SECONDS * 30) + 10)
    ]
    snapshot, events = _feed(tracker, away)
    assert snapshot.attention == ATTENTION_AWAY
    assert any(e.kind == "attention_lost" for e in events)


def test_blink_rate_counts_crossings_not_frames():
    tracker = ContextTracker()
    samples = []
    t = 0.0
    # Eyes open for a while, then one blink held for 10 frames, then open again.
    for _ in range(20):
        samples.append((t, _face(blink_left=0.0)))
        t += 1 / 30
    for _ in range(10):
        samples.append((t, _face(blink_left=0.9)))
        t += 1 / 30
    for _ in range(20):
        samples.append((t, _face(blink_left=0.0)))
        t += 1 / 30
    snapshot, _ = _feed(tracker, samples)
    # One blink over ~1.67s of data; the rate is normalized by the full
    # window (confidence is correspondingly low), so just check the ratio.
    expected_rate = (1 / config.CONTEXT_FATIGUE_WINDOW_SECONDS) * 60.0
    assert abs(snapshot.blink_rate_per_minute - expected_rate) < 1e-9


def test_fatigue_confidence_is_low_until_the_window_fills():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), _face()) for i in range(30)]  # 1 second of data
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.confidence < 0.1


def test_fatigue_elevated_above_the_rate_threshold():
    tracker = ContextTracker()
    window = config.CONTEXT_FATIGUE_WINDOW_SECONDS
    # Enough blinks spread across the (nearly full) window to exceed the
    # elevated-rate threshold once normalized by the window length.
    n_blinks = int(config.CONTEXT_BLINK_RATE_ELEVATED * window / 60.0) + 5
    samples: list[tuple[float, FaceReading]] = []
    interval = window / n_blinks
    t = 0.0
    for _ in range(n_blinks):
        samples.append((t, _face(blink_left=0.0)))
        t += interval / 2
        samples.append((t, _face(blink_left=0.9)))  # blink rising edge
        t += interval / 2
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.fatigue == FATIGUE_ELEVATED


def test_fatigue_stays_low_below_the_rate_threshold():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), _face()) for i in range(60)]
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.fatigue == FATIGUE_LOW


def test_expression_requires_score_and_margin():
    tracker = ContextTracker()
    # Two groups (smile, frown) both moderately active and close together:
    # neither should win outright.
    samples = [
        (
            i * (1 / 30),
            _face(mouthSmileLeft=0.5, mouthSmileRight=0.5, browDownLeft=0.48, browDownRight=0.48),
        )
        for i in range(20)
    ]
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.expression == EXPRESSION_NEUTRAL


def test_expression_is_smoothed():
    tracker = ContextTracker()
    # Neutral for a while, then ONE strong smile frame.
    samples = [(i * (1 / 30), _face()) for i in range(10)]
    samples.append((10 * (1 / 30), _face(mouthSmileLeft=0.95, mouthSmileRight=0.95)))
    snapshot, _ = _feed(tracker, samples)
    assert snapshot.expression == EXPRESSION_NEUTRAL  # EMA has not caught up yet


def test_events_are_debounced():
    tracker = ContextTracker()
    samples = [(i * (1 / 30), _face()) for i in range(5)]
    _feed(tracker, samples)
    t0 = 5 * (1 / 30)
    # A strong, sustained smile long enough to pass the EMA + debounce.
    smile_samples = [
        (t0 + i * (1 / 30), _face(mouthSmileLeft=0.95, mouthSmileRight=0.95))
        for i in range(1, 120)
    ]
    _, events = _feed(tracker, smile_samples)
    changed_events = [e for e in events if e.kind == "expression_changed"]
    assert len(changed_events) == 1  # exactly one, not one per frame past the debounce


def test_snapshot_has_no_face_landmarks():
    tracker = ContextTracker()
    snapshot, _ = _feed(tracker, [(0.0, _face())])
    field_names = [f.name for f in dataclasses.fields(snapshot)]
    assert not any("landmark" in name.lower() for name in field_names)


def test_no_gesture_cursor_or_platform_module_imports_context():
    import pathlib
    import re

    pattern = re.compile(r"holocontrol\.context\b|\bimport\s+context\b")
    for pkg in ("gestures", "cursor", "platform"):
        root = pathlib.Path("src/holocontrol") / pkg
        for path in root.rglob("*.py"):
            text = path.read_text()
            assert not pattern.search(text), f"{path} must not import holocontrol.context"


def test_context_holds_no_clock():
    import pathlib

    text = pathlib.Path("src/holocontrol/context.py").read_text()
    assert "time." not in text
