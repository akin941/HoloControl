"""Phase 2.5 tests: pinch contact calibration correctness.

Covers the required Phase 2.5 behaviors:
  * stage-transition frames are never sampled (warm-up discard)
  * sample quality filtering (invalid hand frames rejected)
  * robust IQR outlier filtering
  * TOUCH/NEAR overlap detection and refusal of unsafe thresholds
  * FP-prioritized ENTER optimization with FPR/recall reporting
  * ENTER < EXIT hysteresis from the NEAR distribution
  * local fingertip-gap feature (geometry + decision fusion)
  * global FP + local non-contact => no pinch; global+local => pinch
  * HOLD exits when fingers return to calibrated NEAR
  * legacy combined-gesture debug label removed
  * ready-pinch (UNARMED) regression preserved

All tests use synthetic hands / numeric samples. No camera or network.
"""

from __future__ import annotations

import re

import pytest

from holocontrol import config
from holocontrol.gestures.calibration import (
    StageCollector,
    _evaluate_enter,
    calibrate,
    derive_exit,
    filter_outliers,
    optimize_enter,
    percentile,
    profile_from_json,
    profile_to_json,
    rank_separation,
    summarize,
    validate_sample,
)
from holocontrol.gestures.geometry import compute_features
from holocontrol.gestures.state_machine import GestureEngine, HandGestureTracker, _PinchStateMachine
from holocontrol.gestures.types import Action, CalibrationProfile, Gesture, GestureReading, Pose
from holocontrol.vision.debug_view import DebugView
from tests.hand_factory import FingerStates, make_hand, make_points

CONFIRM = config.PINCH_ACTION_CONFIRM_FRAMES
EXIT_CONFIRM = config.PINCH_HOLD_EXIT_CONFIRM_FRAMES


# ==================================================================== #
# Sample quality validation (invalid hand samples rejected)
# ==================================================================== #

class TestValidateSample:
    @pytest.mark.parametrize(
        "kwargs,reason",
        [
            (dict(has_hand=False), "no_hand"),
            (dict(tracking_confidence=0.3), "low_confidence"),
            (dict(hand_scale_value=0.001), "small_scale"),
            (dict(hand_scale_value=float("nan")), "small_scale"),
            (dict(ratio_finite=False), "nonfinite_ratio"),
            (dict(local_finite=False), "nonfinite_local"),
            (dict(point_jump=0.9), "large_jump"),
            (dict(point_jump=float("nan")), "large_jump"),
        ],
    )
    def test_rejects_each_bad_condition(self, kwargs, reason):
        ok, got = validate_sample(**kwargs)
        assert ok is False
        assert got == reason

    def test_accepts_clean_frame(self):
        ok, reason = validate_sample()
        assert ok is True
        assert reason == "ok"

    def test_jump_and_scale_defaults_from_config(self):
        _, r1 = validate_sample(point_jump=config.PINCH_CALIB_MAX_JUMP + 0.01)
        assert r1 == "large_jump"
        _, r2 = validate_sample(hand_scale_value=config.PINCH_CALIB_MIN_HAND_SCALE - 0.01)
        assert r2 == "small_scale"


# ==================================================================== #
# Stage transition frames not sampled (warm-up discard)
# ==================================================================== #

class TestCollector:
    def test_transition_frames_are_never_sampled(self):
        """The first `warmup` frames are transition frames and are rejected."""
        col = StageCollector("NEAR", sample_frames=90, warmup_frames=20)
        # 25 valid frames: frames 1..20 are warm-up, 21..25 accepted.
        for _ in range(20):
            assert col.observe_frame(True, "ok", 0.40, 1.0) is False
        for _ in range(5):
            assert col.observe_frame(True, "ok", 0.40, 1.0) is True
        assert len(col.samples) == 5
        assert col.rejected["warmup"] == 20
        assert col.is_done is False

    def test_valid_frames_during_warmup_are_discarded(self):
        col = StageCollector("TOUCH", sample_frames=3, warmup_frames=2)
        ok_flags = [col.observe_frame(True, "ok", 0.10, 0.2) for _ in range(5)]
        # Only frames beyond warm-up are accepted.
        assert ok_flags == [False, False, True, True, True]
        assert col.samples == [0.10, 0.10, 0.10]
        assert col.is_done is True

    def test_invalid_frames_rejected_by_reason(self):
        col = StageCollector("FAR", sample_frames=3, warmup_frames=1)
        col.observe_frame(True, "ok", 0.9, 2.0)  # warmup
        col.observe_frame(False, "no_hand", None, None)
        col.observe_frame(False, "large_jump", None, None)
        assert col.observe_frame(True, "ok", 0.9, 2.0) is True
        assert col.rejected == {"warmup": 1, "no_hand": 1, "large_jump": 1}
        assert len(col.samples) == 1

    def test_in_warmup_flag(self):
        col = StageCollector("NEAR", sample_frames=90, warmup_frames=20)
        assert col.in_warmup is True
        for _ in range(20):
            col.observe_frame(False, "no_hand", None, None)
        # The 20 warm-up frames are consumed; the 21st observed frame is
        # the first sampling-window frame.
        col.observe_frame(True, "ok", 0.40, 1.0)
        assert col.in_warmup is False

    def test_warmup_less_than_sample_window(self):
        assert (
            config.PINCH_CALIB_WARMUP_FRAMES
            < config.PINCH_CALIB_SAMPLE_FRAMES
        )


# ==================================================================== #
# Robust statistics + outlier filtering
# ==================================================================== #

class TestStats:
    def test_summarize_computes_median_and_percentiles(self):
        s = summarize([0.1, 0.2, 0.3, 0.4, 0.5])
        assert s.n_raw == 5
        assert s.raw_median == pytest.approx(0.3)
        assert s.n_filtered == 5
        assert s.n_outliers_removed == 0

    def test_summarize_removes_outliers_and_reports_rejection(self):
        values = [0.10] * 10 + [0.11] * 10 + [0.9]
        s = summarize(values)
        assert s.n_raw == 21
        assert s.n_outliers_removed == 1
        assert s.n_filtered == 20
        # Outlier removed, so the filtered bulk median reflects the 0.10/0.11 split.
        assert s.filtered_median == pytest.approx(0.105)

    def test_iqr_bounds_degenerate(self):
        lower, _upper = filter_outliers([0.1, 0.1, 0.1])
        # Fewer than 4 samples => no filtering.
        assert len(lower) == 3

    def test_percentile_bounds(self):
        assert percentile([1, 2, 3, 4], 0) == 1
        assert percentile([1, 2, 3, 4], 100) == 4


# ==================================================================== #
# Separability
# ==================================================================== #

class TestSeparability:
    def test_rank_good_marginal_poor(self):
        assert rank_separation([0.13, 0.15], [0.35, 0.37]) == "GOOD"
        assert rank_separation([0.20, 0.22], [0.24, 0.26]) == "MARGINAL"
        assert rank_separation([0.20, 0.25], [0.20, 0.25]) == "POOR"

    def test_empty_lists_are_poor(self):
        assert rank_separation([], [0.3]) == "POOR"


# ==================================================================== #
# Threshold optimization (FP before FN)
# ==================================================================== #

class TestOptimize:
    # Test fixtures: tuples are immutable, so a buggy test cannot mutate
    # shared state across instances.  Callers convert to list at use site.
    TOUCH: tuple[float, ...] = (0.10, 0.11, 0.12, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34)
    NEAR: tuple[float, ...] = (0.20, 0.21, 0.22, 0.23, 0.24)

    def test_prefers_safe_low_fp_candidate_over_recall(self):
        """A threshold with 0 FP beats one with 100% recall but large FP."""
        _enter, fp, recall, safe = optimize_enter(list(self.TOUCH), list(self.NEAR))
        assert safe is True
        assert fp == 0.0
        # It must have sacrificed recall (missed high TOUCH samples) to
        # keep NEAR false positives at zero.
        assert recall < 1.0

    def test_enter_fpr_and_recall_computed(self):
        fp, recall = _evaluate_enter(list(self.TOUCH), list(self.NEAR), 0.15)
        assert fp == 0.0
        # 3 of 10 TOUCH samples are below 0.15.
        assert recall == pytest.approx(0.3)
        fp, recall = _evaluate_enter(list(self.TOUCH), list(self.NEAR), 0.30)
        # All 5 NEAR samples are below 0.30.
        assert fp == pytest.approx(1.0)

    def test_places_enter_in_clean_gap(self):
        touch = (0.11, 0.12, 0.13, 0.14, 0.15)
        near = (0.35, 0.36, 0.37, 0.38)
        enter, fp, recall, safe = optimize_enter(list(touch), list(near))
        assert safe is True
        assert fp == 0.0
        assert recall == pytest.approx(1.0)
        assert max(touch) < enter < min(near)

    def test_fp_cap_bounds_cost_based_selection(self):
        """When equal-cost weights tempt the optimizer toward an FP-bearing
        candidate, the hard FPR cap still marks it unsafe."""
        touch = [0.05] * 10 + [0.40] * 90
        near = [0.30] * 5 + [0.45] * 95
        _enter, fp, _recall, safe = optimize_enter(
            touch, near, fp_cost=1.0, fn_cost=1.0
        )
        # With balanced costs the optimizer may pick the higher-FP spot,
        # but it must be reported unsafe because FP > PINCH_CALIB_MAX_NEAR_FP_RATE.
        assert fp > config.PINCH_CALIB_MAX_NEAR_FP_RATE
        assert safe is False


# ==================================================================== #
# Full calibration pipeline
# ==================================================================== #

def _clean_samples() -> dict[str, list[float]]:
    far = [0.95, 0.96, 0.98, 1.0, 1.0, 0.97, 0.99, 0.96, 1.0, 0.98]
    near = [0.36, 0.37, 0.35, 0.38, 0.36, 0.35, 0.37, 0.36, 0.38, 0.35]
    touch = [0.12, 0.14, 0.11, 0.15, 0.13, 0.12, 0.14, 0.11, 0.13, 0.15]
    return {"FAR": far, "NEAR": near, "TOUCH": touch}


class TestCalibrate:
    def test_recommends_safe_profile_when_separable(self):
        r = calibrate(_clean_samples())
        assert r.separation.rank == "GOOD"
        assert r.separation.overlap_detected is False
        assert r.profile is not None
        assert r.separation.enter_fp_rate <= config.PINCH_CALIB_MAX_NEAR_FP_RATE
        assert r.separation.enter_recall >= config.PINCH_CALIB_MIN_TOUCH_RECALL

    def test_enter_below_exit(self):
        r = calibrate(_clean_samples())
        assert r.profile.contact_enter_2d < r.profile.contact_exit_2d

    def test_exit_derived_from_near_distribution(self):
        near = [0.36, 0.37, 0.35, 0.38, 0.36, 0.35, 0.37, 0.36, 0.38, 0.35]
        r = calibrate(_clean_samples())
        expected_exit = derive_exit(r.profile.contact_enter_2d, near)
        assert r.profile.contact_exit_2d == pytest.approx(expected_exit, abs=0.001)

    def test_overlap_detected(self):
        samples = _clean_samples()
        # TOUCH and NEAR genuinely interleave (survives outlier filtering):
        # six touching samples, four stray high ones; NEAR starts at 0.30.
        samples["TOUCH"] = [0.12, 0.13, 0.12, 0.14, 0.12, 0.15, 0.31, 0.32, 0.33, 0.34]
        samples["NEAR"] = [0.30, 0.31, 0.35, 0.36, 0.37, 0.30, 0.31, 0.35, 0.36, 0.37]
        r = calibrate(samples)
        assert r.separation.overlap_detected is True
        assert r.profile is None
        assert "NOT SEPARABLE" in r.reason

    def test_overlap_refuses_unsafe_threshold(self):
        """No safe threshold: an FP of 0 only sacrifices 60% of touches."""
        samples = _clean_samples()
        samples["TOUCH"] = [0.145, 0.15, 0.16, 0.33, 0.38]
        samples["NEAR"] = [0.20, 0.21, 0.22, 0.30, 0.40]
        r = calibrate(samples)
        assert r.profile is None
        assert "NOT SEPARABLE" in r.reason

    def test_empty_stage_returns_no_profile(self):
        samples = _clean_samples()
        samples["TOUCH"] = []
        r = calibrate(samples)
        assert r.profile is None
        assert "Insufficient data" in r.reason

    def test_local_gap_profile_recommended(self):
        samples = _clean_samples()
        local = {
            "FAR": [2.0, 2.1, 1.9, 2.0, 2.2] * 2,
            "NEAR": [0.7, 0.8, 0.9, 0.75, 0.7] * 2,
            "TOUCH": [0.25, 0.3, 0.28, 0.26, 0.3] * 2,
        }
        r = calibrate(samples, local)
        assert r.profile is not None
        assert r.profile.local_gap_enter > max(local["TOUCH"])

    def test_profile_json_roundtrip(self):
        p = CalibrationProfile(0.12, 0.34, 0.55)
        p2 = profile_from_json(profile_to_json(p))
        assert p2 == p


# ==================================================================== #
# Local fingertip gap geometry
# ==================================================================== #

class TestLocalGap:
    def test_ordering_touch_near_far(self):
        touch = compute_features(make_points(thumb_gap=0.05))
        near = compute_features(make_points(thumb_gap=0.35))
        far = compute_features(make_points(thumb_gap=0.60))
        assert touch.thumb_index_local_gap < near.thumb_index_local_gap < far.thumb_index_local_gap
        assert touch.pinch_contact_2d < near.pinch_contact_2d < far.pinch_contact_2d

    def test_normalized_and_finite(self):
        f = compute_features(make_points(thumb_gap=0.05))
        assert f.thumb_index_local_gap == pytest.approx(0.19, abs=0.05)
        assert f.thumb_index_local_gap > 0.0

    def test_carried_into_reading(self):
        t = HandGestureTracker()
        r = t.update(make_hand(FingerStates(True, False, False, False), thumb_gap=0.05))
        assert r.thumb_index_local_gap == pytest.approx(0.19, abs=0.05)


# ==================================================================== #
# Decision fusion in the state machine
# ==================================================================== #

class TestContactFusion:
    PROFILE = CalibrationProfile(
        contact_enter_2d=0.25,
        contact_exit_2d=0.30,
        local_gap_enter=0.55,
    )

    def _arm(self, sm, far_ratio=0.9, local_gap=2.0):
        """Drive UNARMED -> FAR_ARMED (trajectory reset on the transition)."""
        sm.update(far_ratio, 0.0, Pose.POINT, local_gap=local_gap)

    def _enter_hold(self, sm, contact=0.12, local_gap=0.20):
        """Drive FAR_ARMED -> CLOSING -> PINCHED -> HOLD and return actions."""
        self._arm(sm)
        actions = []
        for _ in range(CONFIRM):  # -> CLOSING (trajectory confirms closure)
            actions.append(sm.update(contact, 0.0, Pose.POINT, local_gap=local_gap))
        for _ in range(CONFIRM):  # -> PINCHED
            actions.append(sm.update(contact, 0.0, Pose.POINT, local_gap=local_gap))
        actions.append(sm.update(contact, 0.0, Pose.POINT, local_gap=local_gap))  # -> HOLD
        assert sm.state == _PinchStateMachine.HOLD
        return actions

    def test_global_and_local_contact_pinch(self):
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._arm(sm)
        actions, states = [], []
        for _ in range(CONFIRM * 2 + 4):
            a = sm.update(0.12, 0.0, Pose.POINT, local_gap=0.20)
            actions.append(a)
            states.append(sm.state)
        assert states[-1] in (_PinchStateMachine.PINCHED, _PinchStateMachine.HOLD)
        assert Action.PINCH_START in actions

    def test_global_contact_large_local_gap_no_pinch(self):
        """Global ratio below ENTER alone is NOT enough (LOCAL vetoes)."""
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._arm(sm)
        for _ in range(CONFIRM * 3 + 5):
            a = sm.update(0.12, 0.0, Pose.POINT, local_gap=3.0)
            assert a == Action.NONE
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_near_not_touching_never_enters(self):
        """A NEAR hand (closed enough to dip under ENTER) with a big local
        tip gap can never arm the pinch."""
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._arm(sm)
        actions = []
        for _ in range(20):
            actions.append(sm.update(0.18, 0.0, Pose.POINT, local_gap=0.9))
        assert all(a == Action.NONE for a in actions)
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_3d_support_alone_cannot_start_pinch(self):
        """3D corroboration widens ENTER but cannot create contact by itself."""
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._arm(sm)
        # 0.60 is above even the 3D-widened threshold.
        for _ in range(CONFIRM + 2):
            a = sm.update(0.60, 1.0, Pose.POINT, local_gap=0.1)
            assert a == Action.NONE
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_hold_stable_while_touching(self):
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._enter_hold(sm)
        for _ in range(5):
            a = sm.update(0.12, 0.0, Pose.POINT, local_gap=0.20)
            assert a == Action.PINCH_HOLD
        assert sm.state == _PinchStateMachine.HOLD

    def test_hold_exits_when_fingers_return_to_calibrated_near(self):
        sm = _PinchStateMachine(profile=self.PROFILE)
        self._enter_hold(sm)

        actions: list[Action] = []
        # Fingers separate to a calibrated NEAR ratio (0.36 > EXIT 0.30).
        for _ in range(CONFIRM + EXIT_CONFIRM + 3):
            actions.append(sm.update(0.36, 0.0, Pose.POINT, local_gap=1.0))
        assert Action.PINCH_RELEASE in actions
        assert sm.state == _PinchStateMachine.FAR_ARMED

    def test_ready_pinch_protected_with_profile(self):
        """Regression: a hand appearing already pinched stays UNARMED."""
        sm = _PinchStateMachine(profile=self.PROFILE)
        for _ in range(10):
            a = sm.update(0.12, 0.0, Pose.POINT, local_gap=0.1)
            assert a == Action.NONE
        assert sm.state == _PinchStateMachine.UNARMED

    def test_calibrated_enter_overrides_default(self):
        tight = CalibrationProfile(contact_enter_2d=0.10, contact_exit_2d=0.20)
        sm = _PinchStateMachine(profile=tight)
        self._arm(sm, far_ratio=0.5)
        # 0.12 is above this profile's ENTER (0.10): not contact.
        for _ in range(CONFIRM + 2):
            a = sm.update(0.12, 0.0, Pose.POINT, local_gap=0.2)
            assert a == Action.NONE
        assert sm.state == _PinchStateMachine.FAR_ARMED
        # But 0.05 (< 0.10) with local contact arms it.
        for _ in range(CONFIRM + 2):
            sm.update(0.05, 0.0, Pose.POINT, local_gap=0.2)
        assert sm.state not in (_PinchStateMachine.UNARMED, _PinchStateMachine.FAR_ARMED)


# ==================================================================== #
# Engine integration with a calibrated profile
# ==================================================================== #

class TestEngineWithProfile:
    def test_engine_respects_profile_thresholds(self):
        profile = CalibrationProfile(contact_enter_2d=0.20, contact_exit_2d=0.25, local_gap_enter=0.8)
        engine = GestureEngine(profile=profile)
        # UNARMED must observe FAR first.
        for _ in range(3):
            engine.update([make_hand(FingerStates(True, False, False, False), thumb_gap=0.60)])
        actions = []
        for _ in range(CONFIRM * 2 + 4):
            r = engine.update([make_hand(FingerStates(True, False, False, False), thumb_gap=0.05)])
            actions.append(r["RIGHT"].action)
        assert Action.PINCH_START in actions
        assert Action.PINCH_HOLD in actions

    def test_near_hand_with_engine_profile_never_pinches(self):
        profile = CalibrationProfile(contact_enter_2d=0.35, contact_exit_2d=0.40, local_gap_enter=0.5)
        engine = GestureEngine(profile=profile)
        for _ in range(CONFIRM * 2 + 6):
            r = engine.update([make_hand(FingerStates(True, False, False, False), thumb_gap=0.35)])
            assert r["RIGHT"].action == Action.NONE
        assert r["RIGHT"].action == Action.NONE


# ==================================================================== #
# Legacy debug label removed
# ==================================================================== #

class TestDebugLabel:
    def _captured_labels(self, monkeypatch, reading):
        captured: list[str] = []

        def fake_puttext(img, text, org, font, scale, color, thickness, line_type=None):
            if scale == 0.5:
                captured.append(str(text))
            return None

        monkeypatch.setattr("holocontrol.vision.debug_view.cv2.putText", fake_puttext)
        import numpy as np

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        hand = make_hand(FingerStates(True, False, False, False), thumb_gap=0.05, handedness="RIGHT")
        DebugView()._draw_hands(frame, [hand], {"RIGHT": reading})
        return captured

    def test_label_uses_pose_and_action(self, monkeypatch):
        # Even if the legacy combined field says PINCH, the label must not.
        reading = GestureReading(
            gesture=Gesture.PINCH,
            raw_gesture=Gesture.PINCH,
            pose=Pose.OPEN_PALM,
            action=Action.PINCH_HOLD,
        )
        labels = self._captured_labels(monkeypatch, reading)
        assert labels, "expected a per-hand label"
        label = labels[0]
        assert "RIGHT 0.95" in label
        assert "POSE=OPEN_PALM" in label
        assert "ACTION=PINCH_HOLD" in label

    def test_no_legacy_combined_gesture_suffix(self, monkeypatch):
        reading = GestureReading(
            gesture=Gesture.PINCH,
            raw_gesture=Gesture.PINCH,
            pose=Pose.OPEN_PALM,
            action=Action.PINCH_HOLD,
        )
        labels = self._captured_labels(monkeypatch, reading)
        for label in labels:
            # Legacy form was "RIGHT 0.95 PINCH" (score directly followed
            # by the gesture enum).  That exact pattern must not exist.
            assert not re.search(r"\d\.\d{2}\s+PINCH\b", label)
            assert "POSE=" in label
