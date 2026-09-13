"""Tests for T29 face perception. None need a camera or the real MediaPipe
model: Session-level tests use hand-built FaceReading objects directly, and
the rate-limiting/staleness tests use FaceRateLimiter, which is pure and has
no MediaPipe dependency.
"""

from __future__ import annotations

import dataclasses

from holocontrol.app.session import Session
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.trace import build_frame_record
from holocontrol.vision.face_tracker import FaceRateLimiter, FaceReading
from holocontrol.vision.model_store import HAND_LANDMARKER, MODELS, ModelIntegrityError, _verify

_SAMPLE_FACE = FaceReading(
    present=True,
    blendshapes={"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1},
    head_yaw=3.0,
    head_pitch=-2.0,
    head_roll=0.5,
    eye_openness_left=0.9,
    eye_openness_right=0.9,
    detection_score=1.0,
    stale_frames=0,
)


def test_face_capability_is_off_by_default():
    caps = CapabilitySet()
    assert caps.is_enabled(Capability.FACE_TRACKING) is False


def test_enabling_face_requires_confirmation():
    caps = CapabilitySet()
    report = caps.request({Capability.FACE_TRACKING: True}, confirmed=False)
    assert report.applied == []
    assert caps.is_enabled(Capability.FACE_TRACKING) is False

    report2 = caps.request({Capability.FACE_TRACKING: True}, confirmed=True)
    assert caps.is_enabled(Capability.FACE_TRACKING) is True
    assert report2.changed


def _run_session(face):
    from holocontrol.synthetic import FingerStates, make_hand

    session = Session(button_enabled=True)
    frames = []
    t = 0.0
    hand_sequences = (
        [make_hand(FingerStates(), thumb_gap=0.60)] * 6
        + [make_hand(FingerStates(), thumb_gap=0.05)] * 8
        + [make_hand(FingerStates(), thumb_gap=0.60)] * 6
    )
    for hand in hand_sequences:
        t += 1 / 30
        frames.append(session.step([hand], t, 1 / 30, cursor_position=(500.0, 500.0), face=face))
    return frames


def test_session_decisions_are_identical_with_and_without_a_face_reading():
    frames_with_face = _run_session(_SAMPLE_FACE)
    frames_without_face = _run_session(None)

    assert len(frames_with_face) == len(frames_without_face)
    for wf, nf in zip(frames_with_face, frames_without_face, strict=True):
        wf_stripped = dataclasses.replace(wf, face=None)
        assert wf_stripped == nf


def test_face_reading_holds_no_landmarks():
    field_names = [f.name for f in dataclasses.fields(FaceReading)]
    assert not any("landmark" in name.lower() for name in field_names)
    # And structurally: no field is a sequence of 478 of anything.
    for value in dataclasses.asdict(_SAMPLE_FACE).values():
        if isinstance(value, list | tuple):
            assert len(value) != 478


def test_stale_frames_increments_on_skipped_frames():
    limiter = FaceRateLimiter(detect_every_n_frames=3, max_stale_frames=100)
    assert limiter.should_detect() is False  # frame 1
    r1 = limiter.skip()
    assert r1.stale_frames == 1
    assert limiter.should_detect() is False  # frame 2
    r2 = limiter.skip()
    assert r2.stale_frames == 2
    assert limiter.should_detect() is True  # frame 3


def test_present_goes_false_after_max_staleness():
    limiter = FaceRateLimiter(detect_every_n_frames=1, max_stale_frames=3)
    limiter.record_reading(dataclasses.replace(_SAMPLE_FACE, stale_frames=0))
    reading = None
    for _ in range(5):
        limiter.should_detect()
        reading = limiter.no_face_detected()
    assert reading is not None
    assert reading.present is False


def test_default_trace_omits_face_fields():
    record = build_frame_record(
        seq=0, t=0.0, dt=1 / 30, fps=30.0, hands=[], readings={},
        cursor=type("C", (), {
            "control_hand": None, "movement_state": "STATIC", "suppress_reason": "",
            "cursor_dx": 0.0, "cursor_dy": 0.0, "hand_dx": 0.0, "hand_dy": 0.0,
            "gain": 1.0, "velocity": 0.0, "position": None, "clutch_state": "RELEASED",
            "outlier_count": 0, "hand_switch_count": 0,
        })(),
    )
    assert "face" not in record


def test_trace_face_flag_includes_them():
    record = build_frame_record(
        seq=0, t=0.0, dt=1 / 30, fps=30.0, hands=[], readings={},
        cursor=type("C", (), {
            "control_hand": None, "movement_state": "STATIC", "suppress_reason": "",
            "cursor_dx": 0.0, "cursor_dy": 0.0, "hand_dx": 0.0, "hand_dy": 0.0,
            "gain": 1.0, "velocity": 0.0, "position": None, "clutch_state": "RELEASED",
            "outlier_count": 0, "hand_switch_count": 0,
        })(),
        face=_SAMPLE_FACE,
    )
    assert "face" in record
    assert record["face"]["present"] is True
    assert record["face"]["blendshapes"]["mouthSmileLeft"] == 0.8
    assert "478" not in str(record["face"])  # no landmark payload of any kind


def test_trace_face_requires_trace():
    """CLI-level requirement, exercised at the argparse layer."""
    import pytest

    from holocontrol.app.cli import main

    with pytest.raises(SystemExit) as exc_info:
        main(["--trace-face"])  # no --trace
    assert exc_info.value.code == 2


def test_model_spec_table_keeps_the_hand_pin_unchanged():
    assert HAND_LANDMARKER.sha256 == "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    assert HAND_LANDMARKER.size_bytes == 7_819_105
    assert MODELS["hand_landmarker"] is HAND_LANDMARKER


def test_model_verification_rejects_a_wrong_digest(tmp_path):
    for spec in MODELS.values():
        bad_file = tmp_path / spec.filename
        bad_file.write_bytes(b"not the real model")
        try:
            _verify(bad_file, spec)
        except ModelIntegrityError:
            pass
        else:
            raise AssertionError(f"{spec.key}: wrong digest was not rejected")


def test_revoking_the_capability_closes_the_tracker():
    closed = []

    class _FakeFaceTracker:
        def close(self):
            closed.append(True)

    caps = CapabilitySet()
    caps.request({Capability.FACE_TRACKING: True}, confirmed=True)
    tracker = _FakeFaceTracker()
    # Mirrors app/loop.py's revoke-closes-tracker wiring: on any capability
    # change, a caller checks whether FACE_TRACKING is now off and closes.
    report = caps.request({Capability.FACE_TRACKING: False})
    revoked = any(
        c.capability is Capability.FACE_TRACKING and not c.enabled for c in report.applied
    )
    if revoked:
        tracker.close()
    assert closed == [True]
