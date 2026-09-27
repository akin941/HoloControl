"""Pinch contact calibration: sample statistics, robust filtering,
separability testing, and false-positive-first threshold optimization.

Pure Python.  No camera, OpenCV, MediaPipe, or disk I/O here: the module
operates on numeric sample lists so every algorithm is unit-testable.

Semantics used throughout:
  - contact_2d (global ratio): 0 = fingertips touching, 1 = far apart.
  - TOUCH samples are physically touching       -> ratio should be LOW.
  - NEAR samples are close-but-not-touching     -> ratio above TOUCH.
  - FAR samples are widely apart                -> ratio highest.

The ENTER threshold separates TOUCH (below) from NEAR (above).  The EXIT
threshold is derived from the NEAR distribution and separates NEAR (below
it, still "held") from actual separation (above it, release fires).  For
a proper pinch we need:

    TOUCH < ENTER < NEAR < EXIT < FAR

Because a false PINCH becomes a mouse click, false positives (NEAR
samples treated as contact) are penalized far more heavily than false
negatives (missed TOUCH samples).
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from itertools import pairwise

from holocontrol import config
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.stage_collector import BaseStageCollector

# ------------------------------------------------------------------ #
# Value types
# ------------------------------------------------------------------ #


@dataclass
class StageStats:
    """Raw and filtered statistics for one calibration stage (one feature)."""

    n_raw: int = 0
    n_filtered: int = 0
    n_outliers_removed: int = 0
    raw_median: float = float("nan")
    raw_p10: float = float("nan")
    raw_p90: float = float("nan")
    filtered_median: float = float("nan")
    filtered_p10: float = float("nan")
    filtered_p90: float = float("nan")

    def has_data(self) -> bool:
        return self.n_filtered > 0 and not math.isnan(self.filtered_median)


@dataclass
class SeparationMetrics:
    """Measured separation quality and projected threshold performance."""

    rank: str = "POOR"  # GOOD | MARGINAL | POOR
    overlap_detected: bool = True
    touch_p90: float = float("nan")
    near_p10: float = float("nan")
    gap: float = float("nan")  # near_p10 - touch_p90
    enter: float | None = None
    exit: float | None = None
    local_gap_enter: float | None = None
    enter_fp_rate: float | None = None  # fraction of NEAR below ENTER
    enter_recall: float | None = None  # fraction of TOUCH below ENTER


@dataclass
class CalibrationResult:
    """Full calibration outcome, ready for terminal rendering."""

    global_gap: dict[str, StageStats] = field(default_factory=dict)
    local_gap: dict[str, StageStats] = field(default_factory=dict)
    separation: SeparationMetrics = field(default_factory=SeparationMetrics)
    profile: CalibrationProfile | None = None
    reason: str = ""
    noise_p90: float = 0.0
    noise_required_gap: float = 0.0
    exit_widened: bool = False
    exit_widened_from: float = 0.0
    degraded: bool = False


# ------------------------------------------------------------------ #
# Robust statistics
# ------------------------------------------------------------------ #


def percentile(values: list[float] | tuple[float, ...], p: float) -> float:
    """Linear-interpolated percentile `p` in [0, 100]."""
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def iqr_bounds(
    values: list[float] | tuple[float, ...], k: float = 1.5
) -> tuple[float | None, float | None]:
    """IQR outlier fences `(lower, upper)`, or (None, None) if degenerate.

    Boundaries are clamped to the observed range so the tails of a real
    distribution are never silently truncated by interpolation.
    """
    if len(values) < 4:
        return None, None
    q1 = percentile(values, 25)
    q3 = percentile(values, 75)
    if not (math.isfinite(q1) and math.isfinite(q3)):
        return None, None
    iqr = q3 - q1
    if iqr <= 0.0:
        return None, None
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    lo = min(values)
    hi = max(values)
    return max(lower, lo), min(upper, hi)


def filter_outliers(
    values: list[float], k: float | None = None
) -> tuple[list[float], int]:
    """Remove samples outside the IQR fences; return (filtered, n_removed)."""
    k = config.PINCH_CALIB_OUTLIER_K if k is None else k
    lower, upper = iqr_bounds(values, k)
    if lower is None:
        return values, 0
    kept = [v for v in values if lower <= v <= upper]  # type: ignore[operator]
    return kept, len(values) - len(kept)


def frame_to_frame_noise(
    samples: list[float], percentile_p: float = 90.0
) -> float:
    """Typical absolute change between consecutive samples (capture order).

    The contact signal jitters from landmark noise even when the fingers are
    perfectly still.  A hysteresis gap smaller than this jitter lets a held
    pinch oscillate between HOLD and RELEASING.  Samples must be in capture
    order; sorting them would return the wrong number.

    Returns 0.0 for fewer than two samples.
    """
    if len(samples) < 2:
        return 0.0
    diffs = [abs(samples[i] - samples[i - 1]) for i in range(1, len(samples))]
    return percentile(diffs, percentile_p)


def summarize(values: list[float]) -> StageStats:
    """Compute raw and filtered stats for a list of samples."""
    stats = StageStats(n_raw=len(values))
    if not values:
        return stats
    stats.raw_median = statistics.median(values)
    stats.raw_p10 = percentile(values, 10)
    stats.raw_p90 = percentile(values, 90)

    filtered, removed = filter_outliers(values)
    stats.n_filtered = len(filtered)
    stats.n_outliers_removed = removed
    if filtered:
        stats.filtered_median = statistics.median(filtered)
        stats.filtered_p10 = percentile(filtered, 10)
        stats.filtered_p90 = percentile(filtered, 90)
    return stats


# ------------------------------------------------------------------ #
# Separability + threshold optimization
# ------------------------------------------------------------------ #


def rank_separation(touch: list[float], near: list[float]) -> str:
    """Grade how cleanly TOUCH and NEAR distributions separate.

    GOOD      - touch_p90 < near_p10, margin >= 0.10
    MARGINAL  - touch_p90 < near_p10, margin >= 0.02
    POOR      - distributions overlap (touch_p90 >= near_p10)
    """
    if not touch or not near:
        return "POOR"
    touch_p90 = percentile(touch, 90)
    near_p10 = percentile(near, 10)
    if not (math.isfinite(touch_p90) and math.isfinite(near_p10)):
        return "POOR"
    gap = near_p10 - touch_p90
    if gap >= 0.10:
        return "GOOD"
    if gap >= 0.02:
        return "MARGINAL"
    return "POOR"


def _evaluate_enter(
    touch: list[float], near: list[float], candidate: float
) -> tuple[float, float]:
    """(false_positive_rate, recall) for a candidate ENTER threshold.

    FP rate: fraction of NEAR samples below `candidate` (treated as a
    false PINCH).  Recall: fraction of TOUCH samples below `candidate`
    (correctly recognized contact).
    """
    if not near:
        fp = 0.0
    else:
        fp = sum(1.0 for v in near if v < candidate) / len(near)
    if not touch:
        recall = 0.0
    else:
        recall = sum(1.0 for v in touch if v < candidate) / len(touch)
    return fp, recall


def _candidate_thresholds(
    touch: list[float], near: list[float], max_candidates: int = 400
) -> list[float]:
    """Candidate ENTER values spanning the merged touch+near range.

    Includes the observed values plus midpoints between adjacent distinct
    values, so a clean gap between the TOUCH and NEAR clusters always has
    usable candidates (the optimizer can place ENTER inside the gap
    instead of snapping to a cluster edge).
    """
    merged = sorted(set(touch + near))
    if not merged:
        return []
    candidates = list(merged)
    for lo, hi in pairwise(merged):
        candidates.append((lo + hi) / 2.0)
    candidates = sorted(set(candidates))
    if len(candidates) <= max_candidates:
        return candidates
    step = (len(candidates) - 1) / (max_candidates - 1)
    return [candidates[round(i * step)] for i in range(max_candidates)]


def optimize_enter(
    touch: list[float],
    near: list[float],
    *,
    fp_cost: float | None = None,
    fn_cost: float | None = None,
    max_fp_rate: float | None = None,
) -> tuple[float, float, float, bool]:
    """Find the ENTER threshold minimizing FP-penalized cost.

    Returns (enter, fp_rate, recall, is_safe) where `is_safe` is True only
    when the chosen threshold keeps NEAR false positives at or below the
    configured target (default 2%).  When no candidate achieves the FPR
    target, the lowest-FP candidate is returned with is_safe=False so the
    caller can report CALIBRATION NOT SEPARABLE.

    Placement: among equally-priced candidates the threshold is centered in
    the gap between TOUCH and NEAR so it tolerates drift on both sides.
    """
    fp_cost = config.PINCH_CALIB_FP_COST if fp_cost is None else fp_cost
    fn_cost = config.PINCH_CALIB_FN_COST if fn_cost is None else fn_cost
    max_fp = config.PINCH_CALIB_MAX_NEAR_FP_RATE if max_fp_rate is None else max_fp_rate

    candidates = _candidate_thresholds(touch, near)
    if not candidates:
        return 0.0, 1.0, 0.0, False

    touch_p90 = percentile(touch, 90)
    near_p10 = percentile(near, 10)
    has_mid = math.isfinite(touch_p90) and math.isfinite(near_p10)
    midpoint = (touch_p90 + near_p10) / 2.0 if has_mid else None

    best: tuple[float, float, float, bool] | None = None
    best_cost = float("inf")
    best_mid_dist = float("inf")
    for c in candidates:
        fp, recall = _evaluate_enter(touch, near, c)
        cost = fp_cost * fp + fn_cost * (1.0 - recall)
        if not (cost < best_cost - 1e-9):
            # Tie: prefer the candidate nearest the TOUCH/NEAR midpoint for
            # drift tolerance, then safety, then recall.
            if abs(cost - best_cost) <= 1e-9:
                mid_dist = abs(c - midpoint) if midpoint is not None else 0.0
                if best is not None:
                    if mid_dist < best_mid_dist - 1e-9:
                        best = (c, fp, recall, fp <= max_fp)
                        best_mid_dist = mid_dist
                    elif abs(mid_dist - best_mid_dist) <= 1e-9:
                        safe = fp <= max_fp
                        if (safe and not best[3]) or (best[3] and (safe == best[3]) and recall > best[2]):
                            best = (c, fp, recall, safe)
            continue
        best = (c, fp, recall, fp <= max_fp)
        best_cost = cost
        best_mid_dist = abs(c - midpoint) if midpoint is not None else 0.0

    if best is None:
        return 0.0, 1.0, 0.0, False
    # Force is_safe=False if the chosen threshold busts the FPR target.
    return best[0], best[1], best[2], best[3] and best[1] <= max_fp


def derive_exit(enter: float, near: list[float]) -> float:
    """EXIT from the NEAR distribution with hysteresis EXIT > ENTER.

    EXIT must sit so that physically separated fingertips (NEAR-level
    ratios) push contact_2d above it and fire RELEASE, yet stay below the
    NEAR cluster so a return to NEAR actually crosses it.  The midpoint
    between ENTER and NEAR p10 gives hysteresis on both sides.
    """
    if not near:
        return enter + 0.10
    near_p10 = percentile(near, 10)
    if not math.isfinite(near_p10):
        return enter + 0.10
    if near_p10 <= enter:
        return enter + 0.01
    return max(enter + 0.01, (enter + near_p10) / 2.0)


def derive_local_gap_enter(local_touch: list[float]) -> float:
    """Calibrated local-gap ENTER from TOUCH samples.

    Genuine contact yields a tip gap that is a small fraction of the
    distal phalanx length; the threshold sits above the TOUCH bulk with a
    conservative margin so touching is never falsely rejected.
    """
    if not local_touch:
        return config.PINCH_LOCAL_GAP_ENTER_DEFAULT
    touch_p90 = percentile(local_touch, 90)
    if not math.isfinite(touch_p90):
        return config.PINCH_LOCAL_GAP_ENTER_DEFAULT
    # Touch gaps are ~0.1-0.4 * phalanx; a threshold around the p90 plus
    # a relative margin distinguishes touch from NEAR cleanly.
    candidate = touch_p90 * 1.5 + 0.1
    return min(max(candidate, 0.5), config.PINCH_LOCAL_GAP_CONTACT_CAP)


def calibrate(
    global_samples: dict[str, list[float]],
    local_samples: dict[str, list[float]] | None = None,
) -> CalibrationResult:
    """Run the full calibration pipeline over collected sample lists.

    Args:
        global_samples: {"FAR": [...], "NEAR": [...], "TOUCH": [...]}
            collected contact_2d values per stage.
        local_samples: optional parallel local-gap features per stage.

    Returns a CalibrationResult with per-stage stats, separability
    ranking, recommended thresholds (or None when not separable), and a
    human-readable reason.
    """
    result = CalibrationResult()

    for stage in ("FAR", "NEAR", "TOUCH"):
        vals = global_samples.get(stage, [])
        result.global_gap[stage] = summarize(vals)
    if local_samples:
        for stage in ("FAR", "NEAR", "TOUCH"):
            vals = local_samples.get(stage, [])
            result.local_gap[stage] = summarize(vals)

    touch = global_samples.get("TOUCH", [])
    near = global_samples.get("NEAR", [])
    far = global_samples.get("FAR", [])

    if not touch or not near or not far:
        result.separation.rank = "POOR"
        result.reason = "Insufficient data: one or more stages are empty."
        return result

    # Robust decisioning: thresholds are derived from outlier-filtered
    # samples so a stray glitch cannot move ENTER/EXIT.
    touch_f, _ = filter_outliers(touch)
    near_f, _ = filter_outliers(near)
    far_f, _ = filter_outliers(far)
    if not touch_f or not near_f or not far_f:
        result.separation.rank = "POOR"
        result.reason = (
            "Insufficient stable data after outlier filtering: one or more "
            "stages have no remaining samples."
        )
        return result

    touch_p90 = percentile(touch_f, 90)
    near_p10 = percentile(near_f, 10)
    result.separation.touch_p90 = touch_p90
    result.separation.near_p10 = near_p10
    result.separation.gap = near_p10 - touch_p90
    result.separation.rank = rank_separation(touch_f, near_f)
    result.separation.overlap_detected = near_p10 < touch_p90

    enter, fp, recall, is_safe = optimize_enter(touch_f, near_f)

    min_recall = config.PINCH_CALIB_MIN_TOUCH_RECALL
    if not is_safe or recall < min_recall:
        result.separation.enter = enter
        result.separation.enter_fp_rate = fp
        result.separation.enter_recall = recall
        if not is_safe:
            result.reason = (
                "CALIBRATION NOT SEPARABLE: TOUCH and NEAR distributions "
                f"overlap. At the best ENTER={enter:.3f} the NEAR "
                f"false-positive rate would be {fp:.1%} (target <= "
                f"{config.PINCH_CALIB_MAX_NEAR_FP_RATE:.0%}). No safe threshold is recommended; re-run "
                "with cleaner poses because accepting these thresholds "
                "would turn non-touching hands into mouse clicks."
            )
        else:
            result.reason = (
                "CALIBRATION NOT SEPARABLE: TOUCH recall at the safest "
                f"ENTER={enter:.3f} is {recall:.1%}, below the required "
                f"{min_recall:.0%}. The optimizer had to sacrifice real "
                "touches to keep NEAR false positives at or below "
                f"{config.PINCH_CALIB_MAX_NEAR_FP_RATE:.0%}; pinch unusably far inside, or re-run with "
                "cleaner TOUCH samples."
            )
        return result

    exit_threshold = derive_exit(enter, near_f)
    if not (exit_threshold > enter):
        exit_threshold = enter + 0.05

    # Noise-aware hysteresis: the EXIT must clear the contact signal's own
    # frame-to-frame noise, otherwise a held pinch can let go by itself.
    noise = frame_to_frame_noise(touch)
    required_gap = noise * config.PINCH_CALIB_MIN_HYSTERESIS_NOISE_FACTOR
    if exit_threshold - enter < required_gap:
        original_exit = exit_threshold
        exit_threshold = enter + required_gap
        # If widening crosses the NEAR median, the two states are not
        # separable on this camera/posture -- keep the widened value but
        # mark the calibration as degraded so the user is told.
        degraded = bool(near_f) and exit_threshold > percentile(near_f, 50)
        result.exit_widened = True
        result.exit_widened_from = original_exit
        result.noise_p90 = noise
        result.noise_required_gap = required_gap
        result.degraded = degraded

    local_enter = None
    if local_samples and local_samples.get("TOUCH"):
        local_f, _ = filter_outliers(local_samples["TOUCH"])
        local_enter = derive_local_gap_enter(local_f)

    result.separation.enter = enter
    result.separation.exit = exit_threshold
    result.separation.local_gap_enter = local_enter
    result.separation.enter_fp_rate = fp
    result.separation.enter_recall = recall

    # Report-quality details for the terminal output.
    details = [
        f"ENTER={enter:.3f} separates TOUCH (below) from NEAR (above).",
        f"Estimated ENTER false-positive rate on NEAR samples: {fp:.1%} "
        f"(target <= {config.PINCH_CALIB_MAX_NEAR_FP_RATE:.0%}).",
        f"Estimated ENTER touch recall: {recall:.1%}.",
        f"EXIT={exit_threshold:.3f} derived from NEAR so fingertips that "
        "physically separate trigger RELEASE while ENTER < EXIT preserves "
        "hysteresis.",
    ]
    if result.exit_widened:
        if result.degraded:
            details.append(
                f"EXIT widened from {result.exit_widened_from:.3f} to "
                f"{exit_threshold:.3f} to clear the measured contact noise "
                f"({result.noise_p90:.3f}, required gap "
                f"{result.noise_required_gap:.3f}). Calibration DEGRADED: "
                "widened EXIT crosses the NEAR distribution, so the two "
                "states may not separate reliably on this camera/posture."
            )
        else:
            details.append(
                f"EXIT widened from {result.exit_widened_from:.3f} to "
                f"{exit_threshold:.3f} to clear the measured contact noise "
                f"({result.noise_p90:.3f}, required gap "
                f"{result.noise_required_gap:.3f})."
            )
    result.reason = " ".join(details)

    result.profile = build_profile(enter, exit_threshold, local_enter)
    return result


# ------------------------------------------------------------------ #
# Sample quality validation
# ------------------------------------------------------------------ #


def validate_sample(
    *,
    has_hand: bool = True,
    tracking_confidence: float = 1.0,
    hand_scale_value: float = 0.1,
    ratio_finite: bool = True,
    local_finite: bool = True,
    point_jump: float = 0.0,
    min_scale: float | None = None,
    max_jump: float | None = None,
) -> tuple[bool, str]:
    """Validate one candidate calibration frame before sampling.

    A frame is accepted only when the hand is present, confidence is high
    enough, the hand has a reliable finite scale, both ratio features are
    finite, and the landmark jump since the previous frame is not
    excessive.

    Returns (accepted: bool, reason: str).
    """
    min_scale = config.PINCH_CALIB_MIN_HAND_SCALE if min_scale is None else min_scale
    max_jump = config.PINCH_CALIB_MAX_JUMP if max_jump is None else max_jump

    if not has_hand:
        return False, "no_hand"
    if tracking_confidence < config.PINCH_CALIB_MIN_TRACKING_CONFIDENCE:
        return False, "low_confidence"
    if not math.isfinite(hand_scale_value) or hand_scale_value < min_scale:
        return False, "small_scale"
    if not ratio_finite:
        return False, "nonfinite_ratio"
    if not local_finite:
        return False, "nonfinite_local"
    if not math.isfinite(point_jump) or point_jump > max_jump:
        return False, "large_jump"
    return True, "ok"


def make_count_report(
    accepted: dict[str, int],
    rejected: dict[str, dict[str, int]],
) -> str:
    """Render an accepted/rejected sample ledger for one stage."""
    lines = []
    for key, count in accepted.items():
        lines.append(f"      accepted[{key}] = {count}")
    for reason, count in sorted(rejected.items()):  # type: ignore[assignment]
        lines.append(f"      rejected[{reason}] = {count}")
    return "\n".join(lines) if lines else "      (no samples)"


class StageCollector(BaseStageCollector):
    """Accumulates validated calibration samples for one pose.

    Encapsulates the two Phase 2.5 sampling rules:
      * the first `warmup_frames` frames are transition frames and are
        never sampled (rejected with reason "warmup");
      * only frames admitted by the caller's validation (validate_sample)
        contribute to the running list, until `sample_frames` valid
        samples are collected.

    The collector is pure Python so it can be driven in tests frame by
    frame without a camera.
    """

    def __init__(
        self,
        stage: str,
        sample_frames: int,
        warmup_frames: int,
    ) -> None:
        super().__init__(stage, sample_frames, warmup_frames)
        self.samples: list[float] = []
        self.local_samples: list[float] = []

    def observe_frame(
        self,
        ok: bool,
        reason: str,
        value: float | None,
        local: float | None,
    ) -> bool:
        """Advance one camera frame (warm-up or sampling window).

        Args:
            ok: True when validate_sample admitted this frame.
            reason: rejection reason when not ok (e.g. "no_hand").
            value: the global contact_2d sample to record when admitted.
            local: the local fingertip gap sample when admitted.

        Returns True when the frame produced an accepted sample.
        Warm-up frames are counted toward `rejected["warmup"]` and never
        sampled, so stage-transition frames cannot contaminate stats.
        """
        if not self._advance(ok, reason):
            return False
        self.samples.append(float(value))  # type: ignore[arg-type]
        self.local_samples.append(float(local))  # type: ignore[arg-type]
        self._mark_accepted()
        return True


# ------------------------------------------------------------------ #
# Profile persistence (numeric config only, never camera images)
# ------------------------------------------------------------------ #


def build_profile(
    enter: float,
    exit_threshold: float,
    local_enter: float | None,
) -> CalibrationProfile:
    """Assemble a concrete profile for runtime use."""
    local = local_enter if local_enter is not None else config.PINCH_LOCAL_GAP_ENTER_DEFAULT
    return CalibrationProfile(
        contact_enter_2d=round(enter, 4),
        contact_exit_2d=round(max(exit_threshold, enter + 0.001), 4),
        local_gap_enter=round(local, 4),
    )


POSE_NAMES: tuple[str, ...] = ("OPEN_PALM", "FIST", "POINT", "TWO_FINGER")
_POSE_VERDICT_RELIABLE = "RELIABLE"
_POSE_VERDICT_USABLE = "USABLE"
_POSE_VERDICT_UNRELIABLE = "UNRELIABLE"

# Small safety margins so the derived thresholds do not sit exactly on the
# observed edge of the user's own data.
_MIN_POSE_SCORE_MARGIN: float = 0.05
_MIN_POSE_SCORE_FLOOR: float = 0.15
_POSE_MIN_MARGIN_MARGIN: float = 0.05

_VERDICT_RELIABLE_THRESHOLD: float = 0.95
_VERDICT_USABLE_THRESHOLD: float = 0.85


@dataclass
class PoseSample:
    """One classified frame collected while the user held a known pose."""

    scores: dict[str, float]
    classified: str
    margin: float

    @property
    def winner_score(self) -> float:
        return max(self.scores.values()) if self.scores else 0.0


class PoseStageCollector(BaseStageCollector):
    """Accumulates validated pose samples for one held pose (T18).

    Mirrors ``StageCollector``: the first ``warmup_frames`` are transition
    frames and are never sampled, then up to ``sample_frames`` validated
    samples are collected. Each sample carries the whole score vector (not
    just the winner) so thresholds can be derived from the true distribution
    rather than only the classifier's own decision.
    """

    def __init__(self, stage: str, sample_frames: int, warmup_frames: int) -> None:
        super().__init__(stage, sample_frames, warmup_frames)
        self.samples: list[PoseSample] = []

    def observe_frame(
        self,
        ok: bool,
        reason: str,
        scores: dict[str, float] | None,
        classified: str | None,
        margin: float | None,
    ) -> bool:
        """Advance one frame; returns True when it produced an accepted sample."""
        if not self._advance(ok, reason):
            return False
        self.samples.append(
            PoseSample(scores=dict(scores or {}), classified=classified or "UNKNOWN", margin=margin or 0.0)
        )
        self._mark_accepted()
        return True


@dataclass
class PoseVerdict:
    pose: str
    correct: int
    total: int
    accuracy: float
    verdict: str
    most_confused_with: str | None


@dataclass
class PoseCalibrationResult:
    """Derived pose thresholds and diagnostic confusion matrix."""

    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    min_pose_score: float = config.MIN_GESTURE_SCORE
    min_pose_score_stage: str = ""
    pose_min_margin: float = config.POSE_MIN_MARGIN
    pose_min_margin_from_default: bool = True
    n_misclassified: int = 0
    pose_min_margin_capped_by: str = ""
    """Why the margin was lowered below the misclassified-frame p90: ""
    (not capped), "correct_frames" or "absolute_max"."""
    n_confident_errors: int = 0
    """Misclassified frames whose margin is above the final threshold: wrong
    with a confidence no margin threshold can reject."""
    verdicts: dict[str, PoseVerdict] = field(default_factory=dict)
    reason: str = ""


def calibrate_poses(stages: dict[str, PoseStageCollector]) -> PoseCalibrationResult:
    """Derive pose score thresholds and a confusion matrix from real samples.

    MIN_GESTURE_SCORE is set below the weakest true-pose score the user
    actually produces, so a genuine pose is not thrown away as UNKNOWN.
    POSE_MIN_MARGIN is set above the margin observed on misclassified frames,
    so an ambiguous frame becomes UNKNOWN instead of a wrong pose. Producing
    UNKNOWN is cheap; producing the wrong pose triggers the wrong action.
    """
    result = PoseCalibrationResult()

    # -- min_pose_score: 10th percentile of the per-frame winning raw score,
    # pooled across every stage, minus a small margin, floor-clamped.
    per_stage_winner_p10: dict[str, float] = {}
    pooled_winners: list[float] = []
    for stage_name, collector in stages.items():
        winners = [s.winner_score for s in collector.samples]
        if winners:
            per_stage_winner_p10[stage_name] = percentile(winners, 10)
            pooled_winners.extend(winners)

    if pooled_winners:
        candidate = percentile(pooled_winners, 10) - _MIN_POSE_SCORE_MARGIN
        result.min_pose_score = max(_MIN_POSE_SCORE_FLOOR, candidate)
        if per_stage_winner_p10:
            result.min_pose_score_stage = min(per_stage_winner_p10, key=per_stage_winner_p10.get)  # type: ignore[arg-type]
    else:
        result.min_pose_score = max(_MIN_POSE_SCORE_FLOOR, config.MIN_GESTURE_SCORE)

    # -- confusion matrix + misclassified-frame margins.
    confusion: dict[str, dict[str, int]] = {}
    misclassified_margins: list[float] = []
    correct_margins: list[float] = []
    for stage_name, collector in stages.items():
        row: dict[str, int] = {name: 0 for name in (*POSE_NAMES, "UNKNOWN")}
        for sample in collector.samples:
            row[sample.classified] = row.get(sample.classified, 0) + 1
            if sample.classified == stage_name:
                correct_margins.append(sample.margin)
            elif sample.classified != "UNKNOWN":
                misclassified_margins.append(sample.margin)
        confusion[stage_name] = row
    result.confusion = confusion

    if misclassified_margins:
        # Above the margin of most misclassified frames, so an ambiguous frame
        # becomes UNKNOWN -- but never so high that it also rejects the poses
        # the classifier gets right. A confidently wrong frame (margin near 1)
        # cannot be fixed by any margin; chasing it produced an impossible
        # threshold (>= 1) that made every pose UNKNOWN.
        candidate = percentile(misclassified_margins, 90) + _POSE_MIN_MARGIN_MARGIN
        margin = candidate
        if correct_margins:
            keep_correct = percentile(
                correct_margins, config.POSE_CALIB_MAX_CORRECT_REJECTION * 100
            )
            if margin > keep_correct:
                margin = keep_correct
                result.pose_min_margin_capped_by = "correct_frames"
        if margin > config.POSE_MIN_MARGIN_MAX:
            margin = config.POSE_MIN_MARGIN_MAX
            result.pose_min_margin_capped_by = "absolute_max"
        result.pose_min_margin = max(0.0, margin)
        result.pose_min_margin_from_default = False
        result.n_misclassified = len(misclassified_margins)
        result.n_confident_errors = sum(1 for m in misclassified_margins if m > result.pose_min_margin)
    else:
        result.pose_min_margin = config.POSE_MIN_MARGIN
        result.pose_min_margin_from_default = True

    # -- per-pose verdicts.
    for stage_name, row in confusion.items():
        total = sum(row.values())
        correct = row.get(stage_name, 0)
        accuracy = correct / total if total else 0.0
        if accuracy >= _VERDICT_RELIABLE_THRESHOLD:
            verdict = _POSE_VERDICT_RELIABLE
        elif accuracy >= _VERDICT_USABLE_THRESHOLD:
            verdict = _POSE_VERDICT_USABLE
        else:
            verdict = _POSE_VERDICT_UNRELIABLE

        confusions = {k: v for k, v in row.items() if k != stage_name and v > 0}
        most_confused_with = max(confusions, key=confusions.get) if confusions else None  # type: ignore[arg-type]

        result.verdicts[stage_name] = PoseVerdict(
            pose=stage_name,
            correct=correct,
            total=total,
            accuracy=accuracy,
            verdict=verdict,
            most_confused_with=most_confused_with,
        )

    unreliable = [v for v in result.verdicts.values() if v.verdict != _POSE_VERDICT_RELIABLE]
    lines = [
        f"min_pose_score = {result.min_pose_score:.3f} "
        f"(weakest stage: {result.min_pose_score_stage or 'n/a'})",
    ]
    if result.pose_min_margin_from_default:
        lines.append(
            f"pose_min_margin = {result.pose_min_margin:.3f} "
            "(no misclassified frames; kept the config default)"
        )
    else:
        lines.append(
            f"pose_min_margin = {result.pose_min_margin:.3f} "
            f"(from the p90 margin of {result.n_misclassified} misclassified frames)"
        )
    for v in unreliable:
        if v.verdict == _POSE_VERDICT_UNRELIABLE:
            confusion_note = (
                f", most often confused with {v.most_confused_with}"
                if v.most_confused_with
                else ""
            )
            lines.append(
                f"{v.pose} is UNRELIABLE ({v.accuracy:.0%} correct{confusion_note}). "
                "Do not build a gesture on it until this improves."
            )
        elif v.verdict == _POSE_VERDICT_USABLE and v.most_confused_with:
            lines.append(
                f"{v.pose} is USABLE ({v.accuracy:.0%} correct), most often "
                f"confused with {v.most_confused_with}."
            )
    result.reason = " ".join(lines)
    return result


def render_pose_calibration_report(result: PoseCalibrationResult) -> str:
    """Render the confusion matrix and verdicts as plain text (T18)."""
    lines = ["=== POSE CALIBRATION ===", ""]
    columns = (*POSE_NAMES, "UNKNOWN")
    header = f"  {'held \\ classified':<20}" + "".join(f"{c:>12}" for c in columns) + f"{'verdict':>14}"
    lines.append(header)
    for stage in POSE_NAMES:
        row = result.confusion.get(stage, {})
        verdict = result.verdicts.get(stage)
        cells = "".join(f"{row.get(c, 0):>12}" for c in columns)
        verdict_label = verdict.verdict if verdict else "N/A"
        lines.append(f"  {stage:<20}{cells}{verdict_label:>14}")
    lines.append("")
    lines.append(
        f"  min_pose_score   = {result.min_pose_score:.3f}   "
        f"(weakest stage: {result.min_pose_score_stage or 'n/a'})"
    )
    if result.pose_min_margin_from_default:
        lines.append(f"  pose_min_margin  = {result.pose_min_margin:.3f}   (no misclassified frames; kept default)")
    else:
        source = {
            "": f"from the p90 margin of {result.n_misclassified} misclassified frames",
            "correct_frames": "capped so >= 90% of correctly classified frames still pass",
            "absolute_max": "capped at the maximum usable margin",
        }[result.pose_min_margin_capped_by]
        lines.append(f"  pose_min_margin  = {result.pose_min_margin:.3f}   ({source})")
        if result.n_confident_errors:
            lines.append(
                f"  {result.n_confident_errors} of {result.n_misclassified} misclassified frames were "
                "CONFIDENTLY wrong (margin above the threshold):"
            )
            lines.append(
                "  no threshold can reject those -- the classifier itself confuses these poses."
            )
    lines.append("")
    for stage in POSE_NAMES:
        verdict = result.verdicts.get(stage)
        if verdict and verdict.verdict != _POSE_VERDICT_RELIABLE:
            note = f", most often confused with {verdict.most_confused_with}" if verdict.most_confused_with else ""
            lines.append(f"  {stage} is {verdict.verdict} ({verdict.accuracy:.0%} correct{note}).")
            if verdict.verdict == _POSE_VERDICT_UNRELIABLE:
                lines.append("  Do not build a gesture on it until this improves.")
    return "\n".join(lines)


def profile_to_json(profile: CalibrationProfile) -> str:
    """Serialize a profile as a compact JSON document (numeric only).

    Pose fields (T18) are omitted entirely when absent, so a profile written
    without pose calibration round-trips byte-for-byte like the pre-T18
    format.
    """
    data: dict = {
        "contact_enter_2d": profile.contact_enter_2d,
        "contact_exit_2d": profile.contact_exit_2d,
        "local_gap_enter": profile.local_gap_enter,
    }
    if profile.min_pose_score is not None:
        data["min_pose_score"] = profile.min_pose_score
    if profile.pose_min_margin is not None:
        data["pose_min_margin"] = profile.pose_min_margin
    if profile.pose_confusion is not None:
        data["pose_confusion"] = profile.pose_confusion
    if profile.middle_contact_enter_2d is not None:
        data["middle_contact_enter_2d"] = profile.middle_contact_enter_2d
    if profile.middle_contact_exit_2d is not None:
        data["middle_contact_exit_2d"] = profile.middle_contact_exit_2d
    if profile.middle_local_gap_enter is not None:
        data["middle_local_gap_enter"] = profile.middle_local_gap_enter
    if profile.ring_contact_enter_2d is not None:
        data["ring_contact_enter_2d"] = profile.ring_contact_enter_2d
    if profile.ring_contact_exit_2d is not None:
        data["ring_contact_exit_2d"] = profile.ring_contact_exit_2d
    if profile.ring_local_gap_enter is not None:
        data["ring_local_gap_enter"] = profile.ring_local_gap_enter
    return json.dumps(data, indent=2)


def profile_from_json(text: str) -> CalibrationProfile:
    """Parse a profile JSON document.

    Every field beyond the original three (T18 pose fields, T19 middle-pinch
    fields) is optional so a profile written by older code keeps loading.
    """
    data = json.loads(text)
    return CalibrationProfile(
        contact_enter_2d=float(data["contact_enter_2d"]),
        contact_exit_2d=float(data["contact_exit_2d"]),
        local_gap_enter=float(data.get("local_gap_enter", config.PINCH_LOCAL_GAP_ENTER_DEFAULT)),
        min_pose_score=(
            float(data["min_pose_score"]) if data.get("min_pose_score") is not None else None
        ),
        pose_min_margin=(
            float(data["pose_min_margin"]) if data.get("pose_min_margin") is not None else None
        ),
        pose_confusion=data.get("pose_confusion"),
        middle_contact_enter_2d=(
            float(data["middle_contact_enter_2d"])
            if data.get("middle_contact_enter_2d") is not None
            else None
        ),
        middle_contact_exit_2d=(
            float(data["middle_contact_exit_2d"])
            if data.get("middle_contact_exit_2d") is not None
            else None
        ),
        middle_local_gap_enter=(
            float(data["middle_local_gap_enter"])
            if data.get("middle_local_gap_enter") is not None
            else None
        ),
        ring_contact_enter_2d=(
            float(data["ring_contact_enter_2d"])
            if data.get("ring_contact_enter_2d") is not None
            else None
        ),
        ring_contact_exit_2d=(
            float(data["ring_contact_exit_2d"])
            if data.get("ring_contact_exit_2d") is not None
            else None
        ),
        ring_local_gap_enter=(
            float(data["ring_local_gap_enter"])
            if data.get("ring_local_gap_enter") is not None
            else None
        ),
    )
