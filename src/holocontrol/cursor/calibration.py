"""Cursor motion calibration: numeric, camera-free collector + recommendations.

The pipeline measures the One Euro filtered hand movement signal (the exact
per-frame deltas the RELATIVE cursor path consumes) and turns it into three
independent settings, all pure numbers -- no camera images are stored:

* DEAD ZONE   -- from the STILL stage (jitter): the per-frame displacement
  below which the pipeline parks the cursor.  Recommended value = p98 of the
  STILL displacement distribution times a modest safety multiplier, so
  tremor is suppressed while real PRECISION movement still passes.
* ACCEL START -- from the PRECISION stage: the hand speed below which gain
  stays at the precision (low) level.  Recommended = p90 of PRECISION speeds.
* ACCEL FULL  -- from the FAST stage: the hand speed at/above which gain
  reaches its maximum.  Recommended = p90 of the *full* FAST speed
  distribution, which is robust to the natural low-speed turnaround tail of
  a side-to-side flick (decelerate -> ~zero -> accelerate the other way).
  The full distribution is used for the recommendation itself (no
  cherry-picking); active-motion percentiles are reported only as
  diagnostics.  Reversal frames therefore never reject the calibration.

Fast sweeps must cover more cursor distance than slow ones (same hand
displacement), so ACCEL START < ACCEL FULL must hold with a clear working
band.  Separability no longer relies on FAST p10 (contaminated by turnaround
frames); instead ACCEL_FULL must clear ACCEL_START by a relative margin and
a substantial fraction of FAST frames must genuinely exceed ACCEL_START.
Only when the stages are genuinely not performed differently is the
calibration reported as NOT SEPARABLE and the defaults kept.

The collector is driven per frame and is pure Python, so both the collector
and the recommendation math are unit-testable without a camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot

from holocontrol import config
from holocontrol.cursor.types import percentile

CURSOR_CALIB_STAGES = ("STILL", "PRECISION", "FAST")


# ------------------------------------------------------------------ #
# Value types
# ------------------------------------------------------------------ #


@dataclass
class MotionStageStats:
    """Statistics for one calibration stage (displacement + speed)."""

    stage: str = ""
    n_accepted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    displacement_min: float = float("nan")
    displacement_p50: float = float("nan")
    displacement_p90: float = float("nan")
    displacement_p98: float = float("nan")
    speed_p10: float = float("nan")
    speed_p50: float = float("nan")
    speed_p90: float = float("nan")
    speed_max: float = float("nan")
    # FAST active-motion analysis (nutrition only, filled after ACCEL_START is
    # derived): the fraction of FAST frames genuinely above ACCEL_START and
    # the upper speed range *of those active frames*.  Slow turnaround frames
    # around direction reversals are excluded from this range but are still
    # part of the full distribution used to pick ACCEL_FULL.
    active_fraction: float = float("nan")
    active_p50: float = float("nan")
    active_p75: float = float("nan")
    active_p90: float = float("nan")

    def has_data(self) -> bool:
        return self.n_accepted > 0


@dataclass
class MotionCalibrationResult:
    """Full cursor-motion calibration outcome, ready for terminal rendering."""

    stages: dict[str, MotionStageStats] = field(default_factory=dict)
    dead_zone: float | None = None
    dead_zone_warning: str = ""
    dead_zone_source: str = ""
    accel_start: float | None = None
    accel_full: float | None = None
    accel_start_source: str = ""
    accel_full_source: str = ""
    accel_valid: bool = False
    accel_reason: str = ""
    reason: str = ""

    def has_data(self) -> bool:
        return any(s.has_data() for s in self.stages.values())


# ------------------------------------------------------------------ #
# Stage collector
# ------------------------------------------------------------------ #


class MotionStageCollector:
    """Accumulates validated motion samples for one calibration stage.

    Mirrors the pose collector conventions (warm-up discarded, only frames
    admitted by the caller contribute), but records the per-frame delta the
    cursor pipeline actually consumes: the One Euro filtered hand
    displacement in normalized units plus its resulting hand speed.
    """

    def __init__(
        self,
        stage: str,
        sample_frames: int,
        warmup_frames: int,
    ) -> None:
        if stage not in CURSOR_CALIB_STAGES:
            raise ValueError(f"unknown cursor calibration stage: {stage!r}")
        self.stage = stage
        self.sample_frames = sample_frames
        self.warmup_frames = warmup_frames
        self.displacements: list[float] = []
        self.speeds: list[float] = []
        self.rejected: dict[str, int] = {}
        self._frames_observed = 0

    @property
    def is_done(self) -> bool:
        return len(self.displacements) >= self.sample_frames

    @property
    def in_warmup(self) -> bool:
        return self._frames_observed <= self.warmup_frames

    @property
    def frames_observed(self) -> int:
        return self._frames_observed

    def observe_frame(
        self,
        ok: bool,
        reason: str,
        dx: float,
        dy: float,
        dt: float,
    ) -> bool:
        """Advance one camera frame (warm-up or sampling window).

        A sample is the displacement `hypot(dx, dy)` of the filtered hand
        signal plus the implied speed.  Warm-up frames and rejected frames
        (no hand, low confidence, outlier, etc.) never contribute.
        """
        self._frames_observed += 1
        if self.in_warmup:
            self.rejected["warmup"] = self.rejected.get("warmup", 0) + 1
            return False
        if not ok:
            self.rejected[reason] = self.rejected.get(reason, 0) + 1
            return False
        displacement = hypot(dx, dy)
        speed = displacement / dt if dt and dt > 0 else 0.0
        self.displacements.append(displacement)
        self.speeds.append(speed)
        return True


# ------------------------------------------------------------------ #
# Recommendations
# ------------------------------------------------------------------ #


def recommend_dead_zone(
    still_displacements: list[float],
    precision_displacements: list[float],
    min_separation_ratio: float | None = None,
) -> tuple[float | None, str]:
    """Dead zone from STILL jitter, validated against PRECISION movement.

    The dead zone is the p98 of the STILL displacement distribution times a
    modest safety multiplier (config CURSOR_CALIB_DEADZONE_SAFETY_MULTIPLIER),
    so ~2% of tremor samples remain at the boundary and real motion passes.
    When the PRECISION stage's slow movement sits on top of the jitter the
    two stages cannot be told apart, which makes the recommendation unsafe.

    Returns (dead_zone or None, warning).
    """
    min_ratio = (
        config.CURSOR_CALIB_MIN_SEPARATION_RATIO
        if min_separation_ratio is None
        else min_separation_ratio
    )
    if not still_displacements or not precision_displacements:
        return None, "missing STILL or PRECISION samples"
    still_deadzone_pct = config.CURSOR_CALIB_STILL_DEADZONE_PCT
    safety_mult = config.CURSOR_CALIB_DEADZONE_SAFETY_MULTIPLIER
    still_p98 = percentile(still_displacements, still_deadzone_pct)
    precision_p10 = percentile(precision_displacements, 0.10)
    if not (still_p98 > 0) or not (precision_p10 > 0):
        return None, "STILL or PRECISION produced only zero movement"
    candidate = still_p98 * safety_mult
    if precision_p10 < candidate * (1.0 + min_ratio):
        return None, (
            "PRECISION movement overlaps STILL jitter: a dead zone that "
            "suppresses tremor would also block slow precision movement. "
            "Hold extra still for the STILL stage or move slightly faster "
            "for PRECISION, then re-run."
        )
    warning = ""
    if precision_p10 < candidate * (1.0 + 2.0 * min_ratio):
        warning = "precision margin is small; consider a very steady STILL take"
    return candidate, warning


def recommend_accel(
    precision_speeds: list[float],
    fast_speeds: list[float],
) -> tuple[float | None, float | None, bool, str]:
    """Acceleration curve from PRECISION and FAST hand speeds.

    accel_start = p90 of PRECISION speeds (above it the gain starts rising)
    accel_full  = p90 of the *full* FAST speed distribution (at/above it the
                  gain is maximum).

    The FAST stage is performed as side-to-side flicks: every direction
    reversal naturally produces deceleration -> ~zero velocity -> reversed
    acceleration, so a low-speed tail in the FAST distribution is expected
    physics and does NOT make the two stages inseparable.  FAST p10 is
    therefore not used as a separability gate.  Instead:

      * ACCEL_FULL (a high, robust percentile of the full distribution) must
        clear ACCEL_START by at least ACCEL_MIN_SEPARATION_RATIO, giving the
        curve a real working band, and
      * at least ACCEL_MIN_ACTIVE_FRACTION of FAST frames must actually
        exceed ACCEL_START, so the FAST stage was genuinely fast (not a
        mostly-stationary take).

    Returns (accel_start, accel_full, is_valid, reason).
    """
    if not precision_speeds or not fast_speeds:
        return None, None, False, "missing PRECISION or FAST samples"
    start_pct = config.CURSOR_CALIB_ACCEL_START_PCT
    full_pct = config.CURSOR_CALIB_ACCEL_FULL_PCT
    min_sep = config.CURSOR_CALIB_ACCEL_MIN_SEPARATION_RATIO
    min_active = config.CURSOR_CALIB_ACCEL_MIN_ACTIVE_FRACTION
    start = percentile(precision_speeds, start_pct)
    full = percentile(fast_speeds, full_pct)
    if not (start > 0 and full > 0):
        return None, None, False, "PRECISION or FAST produced only zero speeds"
    if full <= start:
        return None, None, False, (
            f"FAST upper working speed (p{full_pct:.0%} = {full:.4f}/s) is "
            f"not above ACCEL_START (p{start_pct:.0%} PRECISION = "
            f"{start:.4f}/s); the two stages were performed with similar "
            "speeds. Re-run FAST with clearly faster flicks."
        )
    if full < start * (1.0 + min_sep):
        return None, None, False, (
            f"FAST upper working speed (p{full_pct:.0%} = {full:.4f}/s) is "
            f"only {full / start:.2f}x ACCEL_START (p{start_pct:.0%} PRECISION "
            f"= {start:.4f}/s); too close for a useful acceleration band. "
            "Re-run FAST with faster flicks."
        )
    active = sum(1.0 for v in fast_speeds if v > start) / len(fast_speeds)
    if active < min_active:
        return None, None, False, (
            f"only {active:.0%} of FAST frames exceed ACCEL_START "
            f"(p{start_pct:.0%} PRECISION = {start:.4f}/s); the FAST stage "
            "was mostly stationary/turnaround frames. Re-run FAST with "
            "sustained quick flicks."
        )
    return start, full, True, ""


# ------------------------------------------------------------------ #
# Full pipeline
# ------------------------------------------------------------------ #


def _summarize_stage(
    stage: str,
    collector: MotionStageCollector,
) -> MotionStageStats:
    stats = MotionStageStats(stage=stage, n_accepted=len(collector.displacements))
    stats.rejected = dict(collector.rejected)
    if stats.n_accepted == 0:
        return stats
    stats.displacement_min = min(collector.displacements)
    stats.displacement_p50 = percentile(collector.displacements, 0.50)
    stats.displacement_p90 = percentile(collector.displacements, 0.90)
    stats.displacement_p98 = percentile(collector.displacements, 0.98)
    stats.speed_p10 = percentile(collector.speeds, 0.10)
    stats.speed_p50 = percentile(collector.speeds, 0.50)
    stats.speed_p90 = percentile(collector.speeds, 0.90)
    stats.speed_max = max(collector.speeds)
    return stats


def calibrate_cursor_motion(
    collectors: dict[str, MotionStageCollector],
) -> MotionCalibrationResult:
    """Run the cursor-motion calibration over the per-stage collectors."""
    result = MotionCalibrationResult()
    for stage in CURSOR_CALIB_STAGES:
        col = collectors.get(stage)
        if col is not None:
            result.stages[stage] = _summarize_stage(stage, col)
    if not result.has_data():
        result.reason = "no valid samples collected for any stage"
        return result

    still = result.stages.get("STILL")
    precision = result.stages.get("PRECISION")
    fast = result.stages.get("FAST")
    still_col = collectors.get("STILL")
    precision_col = collectors.get("PRECISION")
    fast_col = collectors.get("FAST")
    if not (
        still and still.has_data()
        and precision and precision.has_data()
        and still_col and precision_col
    ):
        result.reason = "STILL and PRECISION stages are required for the dead zone"
        return result

    result.dead_zone, result.dead_zone_warning = recommend_dead_zone(
        still_col.displacements,
        precision_col.displacements,
    )
    if result.dead_zone is not None:
        still_p98 = result.stages["STILL"].displacement_p98
        safety_mult = config.CURSOR_CALIB_DEADZONE_SAFETY_MULTIPLIER
        result.dead_zone_source = (
            f"p{config.CURSOR_CALIB_STILL_DEADZONE_PCT * 100:.0f} STILL displacement "
            f"{still_p98:.5f} x safety {safety_mult:.2f} = {result.dead_zone:.5f}"
        )
        result.dead_zone = round(result.dead_zone, 5)

    if fast and fast.has_data() and fast_col:
        start, full, valid, reason = recommend_accel(
            precision_col.speeds,
            fast_col.speeds,
        )
        result.accel_start = round(start, 4) if start is not None else None
        result.accel_full = round(full, 4) if full is not None else None
        result.accel_valid = valid
        result.accel_reason = reason
        start_pct = config.CURSOR_CALIB_ACCEL_START_PCT
        full_pct = config.CURSOR_CALIB_ACCEL_FULL_PCT
        if result.accel_start is not None:
            result.accel_start_source = (
                f"p{start_pct * 100:.0f} PRECISION speed = {result.accel_start:.4f}/s "
                "(top of the precision working range)"
            )
        if result.accel_full is not None:
            result.accel_full_source = (
                f"p{full_pct * 100:.0f} of the FULL FAST speed distribution = "
                f"{result.accel_full:.4f}/s (robust to turnaround low-tail frames)"
            )
        if start is not None and start > 0:
            fast_speeds = fast_col.speeds
            active = [v for v in fast_speeds if v > start]
            fast_stats = result.stages["FAST"]
            fast_stats.active_fraction = len(active) / len(fast_speeds)
            if active:
                fast_stats.active_p50 = percentile(active, 0.50)
                fast_stats.active_p75 = percentile(active, 0.75)
                fast_stats.active_p90 = percentile(active, 0.90)

    if result.dead_zone is None:
        result.reason = result.dead_zone_warning
    elif not result.accel_valid:
        result.reason = result.accel_reason or "acceleration not recommended"
    else:
        result.reason = (
            "recommendations validated: STILL jitter separable from PRECISION "
            "movement, and the FAST working band sits clearly above the "
            "PRECISION band (turnaround frames do not invalidate it)."
        )
    return result
