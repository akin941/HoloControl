"""Tests for T18 pose calibration: thresholds derived from real samples,
the confusion matrix, and profile backward compatibility."""

from __future__ import annotations

from holocontrol.gestures.calibration import (
    POSE_NAMES,
    PoseStageCollector,
    calibrate_poses,
    profile_from_json,
    profile_to_json,
)
from holocontrol.gestures.state_machine import GestureEngine
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.synthetic import FingerStates, make_hand


def _fill_stage(collector: PoseStageCollector, samples: list[tuple[dict, str, float]]) -> None:
    """Push warmup frames then the given (scores, classified, margin) samples."""
    for _ in range(collector.warmup_frames + 1):
        collector.observe_frame(False, "warmup", None, None, None)
    for scores, classified, margin in samples:
        collector.observe_frame(True, "ok", scores, classified, margin)


def _clean_stage(held: str, n: int = 20, score: float = 0.8, margin: float = 0.4) -> PoseStageCollector:
    """A stage where every frame is correctly classified as `held`."""
    collector = PoseStageCollector(held, sample_frames=n, warmup_frames=2)
    scores = {name: (score if name == held else 0.05) for name in POSE_NAMES}
    _fill_stage(collector, [(scores, held, margin)] * n)
    return collector


def test_profile_without_pose_fields_still_loads():
    text = profile_to_json(CalibrationProfile(contact_enter_2d=0.3, contact_exit_2d=0.5, local_gap_enter=0.7))
    assert "min_pose_score" not in text
    profile = profile_from_json(text)
    assert profile.min_pose_score is None
    assert profile.pose_min_margin is None
    assert profile.pose_confusion is None


def test_profile_round_trips_pose_fields():
    original = CalibrationProfile(
        contact_enter_2d=0.3,
        contact_exit_2d=0.5,
        local_gap_enter=0.7,
        min_pose_score=0.22,
        pose_min_margin=0.18,
        pose_confusion={"FIST": {"FIST": 10, "UNKNOWN": 1}},
    )
    restored = profile_from_json(profile_to_json(original))
    assert restored.min_pose_score == 0.22
    assert restored.pose_min_margin == 0.18
    assert restored.pose_confusion == {"FIST": {"FIST": 10, "UNKNOWN": 1}}


def test_min_pose_score_sits_below_the_weakest_true_score():
    stages = {name: _clean_stage(name, score=0.8) for name in POSE_NAMES}
    # Make TWO_FINGER the weakest.
    stages["TWO_FINGER"] = _clean_stage("TWO_FINGER", score=0.4)
    result = calibrate_poses(stages)
    assert result.min_pose_score < 0.4
    assert result.min_pose_score_stage == "TWO_FINGER"


def test_min_pose_score_is_clamped_to_the_floor():
    stages = {name: _clean_stage(name, score=0.05) for name in POSE_NAMES}
    result = calibrate_poses(stages)
    assert result.min_pose_score >= 0.15


def test_margin_is_derived_from_misclassified_frames():
    stages = {name: _clean_stage(name) for name in POSE_NAMES}
    # POINT stage: mostly correct, a handful misclassified as TWO_FINGER
    # with a known margin.
    collector = PoseStageCollector("POINT", sample_frames=20, warmup_frames=2)
    good = [({"POINT": 0.8, "OPEN_PALM": 0.1, "FIST": 0.05, "TWO_FINGER": 0.1}, "POINT", 0.5)] * 15
    bad = [({"POINT": 0.4, "TWO_FINGER": 0.35, "OPEN_PALM": 0.1, "FIST": 0.05}, "TWO_FINGER", 0.05)] * 5
    _fill_stage(collector, good + bad)
    stages["POINT"] = collector

    result = calibrate_poses(stages)
    assert not result.pose_min_margin_from_default
    assert result.n_misclassified == 5
    assert result.pose_min_margin > 0.05


def test_margin_falls_back_to_the_default_when_nothing_was_misclassified():
    stages = {name: _clean_stage(name) for name in POSE_NAMES}
    result = calibrate_poses(stages)
    assert result.pose_min_margin_from_default
    from holocontrol import config

    assert result.pose_min_margin == config.POSE_MIN_MARGIN


def test_confusion_matrix_rows_sum_to_the_sample_count():
    stages = {name: _clean_stage(name, n=17) for name in POSE_NAMES}
    result = calibrate_poses(stages)
    for name in POSE_NAMES:
        assert sum(result.confusion[name].values()) == 17


def test_verdict_thresholds():
    def stage_with_accuracy(held: str, accuracy: float, n: int = 100) -> PoseStageCollector:
        n_correct = round(n * accuracy)
        n_wrong = n - n_correct
        collector = PoseStageCollector(held, sample_frames=n, warmup_frames=1)
        scores_ok = {name: (0.8 if name == held else 0.05) for name in POSE_NAMES}
        other = next(p for p in POSE_NAMES if p != held)
        scores_wrong = {name: (0.8 if name == other else 0.05) for name in POSE_NAMES}
        samples = [(scores_ok, held, 0.5)] * n_correct + [(scores_wrong, other, 0.5)] * n_wrong
        _fill_stage(collector, samples)
        return collector

    stages = {name: _clean_stage(name) for name in POSE_NAMES}

    stages["OPEN_PALM"] = stage_with_accuracy("OPEN_PALM", 0.96)
    stages["FIST"] = stage_with_accuracy("FIST", 0.90)
    stages["POINT"] = stage_with_accuracy("POINT", 0.70)
    result = calibrate_poses(stages)
    assert result.verdicts["OPEN_PALM"].verdict == "RELIABLE"
    assert result.verdicts["FIST"].verdict == "USABLE"
    assert result.verdicts["POINT"].verdict == "UNRELIABLE"


def test_unreliable_pose_names_its_most_common_confusion():
    collector = PoseStageCollector("TWO_FINGER", sample_frames=20, warmup_frames=1)
    ok = [({"TWO_FINGER": 0.8, "POINT": 0.1, "FIST": 0.05, "OPEN_PALM": 0.05}, "TWO_FINGER", 0.5)] * 5
    confused = [({"POINT": 0.7, "TWO_FINGER": 0.3, "FIST": 0.05, "OPEN_PALM": 0.05}, "POINT", 0.4)] * 15
    _fill_stage(collector, ok + confused)
    stages = {name: _clean_stage(name) for name in POSE_NAMES}
    stages["TWO_FINGER"] = collector

    result = calibrate_poses(stages)
    verdict = result.verdicts["TWO_FINGER"]
    assert verdict.verdict == "UNRELIABLE"
    assert verdict.most_confused_with == "POINT"


def test_engine_uses_the_profile_thresholds_when_present():
    profile = CalibrationProfile(min_pose_score=1.5, pose_min_margin=0.01)
    engine = GestureEngine(profile=profile)
    hand = make_hand(FingerStates(index=False, middle=False, ring=False, pinky=False))  # FIST
    reading = None
    for _ in range(5):
        readings = engine.update([hand])
        reading = readings["RIGHT"]
    assert reading is not None
    assert reading.pose.value == "UNKNOWN"


# --------------------------------------------------------------------- #
# Regression: a real calibration (2026-09-27) produced pose_min_margin=1.05.
# Margin is winner minus runner-up, both in [0, 1], so 1.05 can never be met:
# every pose -- including the engage (OPEN_PALM) and disengage (FIST)
# gestures -- became UNKNOWN. Cause: POINT frames CONFIDENTLY misread as FIST
# (margin 1.0) fed the "p90 of misclassified margins" rule.
# --------------------------------------------------------------------- #


def _users_real_stages() -> dict[str, PoseStageCollector]:
    """The shape of the user's actual confusion matrix."""
    def stage(held: str, rows: list[tuple[str, float, int]]) -> PoseStageCollector:
        n = sum(count for _, _, count in rows)
        collector = PoseStageCollector(held, sample_frames=n, warmup_frames=2)
        samples = []
        for classified, margin, count in rows:
            winner = classified if classified != "UNKNOWN" else held
            scores = {name: (0.9 if name == winner else 0.9 - margin) for name in POSE_NAMES}
            samples += [(scores, classified, margin)] * count
        _fill_stage(collector, samples)
        return collector

    return {
        "OPEN_PALM": stage("OPEN_PALM", [("OPEN_PALM", 0.8, 90)]),
        "FIST": stage("FIST", [("FIST", 0.7, 89), ("UNKNOWN", 0.05, 1)]),
        "POINT": stage("POINT", [("POINT", 0.35, 47), ("FIST", 1.0, 32), ("UNKNOWN", 0.05, 11)]),
        "TWO_FINGER": stage("TWO_FINGER", [("TWO_FINGER", 0.5, 65), ("POINT", 0.6, 15), ("UNKNOWN", 0.05, 10)]),
    }


def test_confidently_wrong_frames_never_produce_an_impossible_margin():
    from holocontrol import config

    result = calibrate_poses(_users_real_stages())
    assert result.pose_min_margin < 1.0
    assert result.pose_min_margin <= config.POSE_MIN_MARGIN_MAX
    assert result.pose_min_margin_capped_by in ("correct_frames", "absolute_max")
    assert result.n_confident_errors >= 32


def test_calibrated_margin_keeps_most_correctly_classified_frames():
    stages = _users_real_stages()
    result = calibrate_poses(stages)
    correct = [
        s.margin for name, c in stages.items() for s in c.samples if s.classified == name
    ]
    kept = sum(1 for m in correct if m >= result.pose_min_margin) / len(correct)
    assert kept >= 0.90


def test_report_explains_confident_errors():
    from holocontrol.gestures.calibration import render_pose_calibration_report

    text = render_pose_calibration_report(calibrate_poses(_users_real_stages()))
    assert "CONFIDENTLY wrong" in text
    assert "1.05" not in text


def test_engage_and_disengage_poses_survive_the_calibrated_profile():
    result = calibrate_poses(_users_real_stages())
    profile = CalibrationProfile(min_pose_score=result.min_pose_score, pose_min_margin=result.pose_min_margin)
    for fingers, expected in ((FingerStates(True, True, True, True), "OPEN_PALM"),
                              (FingerStates(False, False, False, False), "FIST")):
        engine = GestureEngine(profile=profile)
        for _ in range(10):
            reading = engine.update([make_hand(fingers, thumb_anchor=None, world_rotation=(0, 0, 0))])["RIGHT"]
        assert reading.pose.value == expected


def test_an_already_saved_impossible_margin_is_clamped_at_runtime():
    """The user's existing pinch_profile_v2.json holds 1.05; it must work
    without recalibrating."""
    profile = CalibrationProfile(min_pose_score=0.6301, pose_min_margin=1.05)
    for fingers, expected in ((FingerStates(True, True, True, True), "OPEN_PALM"),
                              (FingerStates(False, False, False, False), "FIST")):
        engine = GestureEngine(profile=profile)
        for _ in range(10):
            reading = engine.update([make_hand(fingers, thumb_anchor=None, world_rotation=(0, 0, 0))])["RIGHT"]
        assert reading.pose.value == expected
