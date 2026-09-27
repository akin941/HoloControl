"""Session metrics: what actually happened, in numbers.

Pure accumulator.  It is fed one ``SessionFrame`` per camera frame and
produces a summary at the end.  Keeping it separate from the loop means the
same numbers come out of a live session and out of a replay, so a fix can be
measured against the recording that showed the problem rather than judged by
feel.

``observe`` reads no clock: duration comes from the first and last frame
timestamps it is given, never from an assumed frame rate, because the real
loop is not a fixed 30 fps and a replay run is not paced at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from holocontrol import config
from holocontrol.cursor.types import percentile


@dataclass
class SessionMetrics:
    frames: int = 0
    hand_present_frames: int = 0

    clicks: int = 0
    double_clicks: int = 0
    double_click_attempts: int = 0
    """Downs that had a pending click to pair with, promoted or not."""
    rejection_reasons: dict[str, int] = field(default_factory=dict)

    drags: int = 0
    emergency_releases: int = 0
    snaps: int = 0

    outlier_rejections: int = 0
    hand_switches: int = 0

    fps_samples: list[float] = field(default_factory=list)
    pinch_cycle_ms: list[float] = field(default_factory=list)
    """A completed LEFT_UP to the following LEFT_DOWN, in milliseconds."""
    click_travel_points: list[float] = field(default_factory=list)
    """Cursor travel while the button was held, per interaction."""

    # Pinch-level reliability (docs/analysis/DRAG_RELIABILITY.md). Measured
    # from the gesture layer, so they are meaningful in virtual mode too,
    # where there is no button and therefore no click counts at all.
    pinches: int = 0
    pinch_ends: dict[str, int] = field(default_factory=dict)
    """How each held index pinch ended: opened / fist / interrupted."""
    pinch_hold_ms: list[float] = field(default_factory=list)
    hold_rescue_frames: int = 0
    dropout_bridges: int = 0
    """Tracking dropouts bridged (episodes, not frames)."""
    label_flips: int = 0

    # Activation gate (docs/analysis/ACTIVATION.md). Only reported when a
    # gate ran, so virtual-mode summaries are not cluttered with zeros.
    gate_seen: bool = False
    arms: int = 0
    activations: int = 0
    consumed_confirmations: int = 0
    disarms: dict[str, int] = field(default_factory=dict)
    last_disarm_reason: str = ""

    # -- internal state, not part of the public summary ------------------
    _first_t: float | None = field(default=None, repr=False)
    _last_t: float | None = field(default=None, repr=False)
    _last_up_t: float | None = field(default=None, repr=False)
    _pinch_held_since: float | None = field(default=None, repr=False)
    _was_bridging: bool = field(default=False, repr=False)
    _last_gate_state: str = field(default="", repr=False)

    def observe(self, frame) -> None:
        """Accumulate one ``SessionFrame``.  Called once per processed frame."""
        self.frames += 1

        if self._first_t is None:
            self._first_t = frame.t
        self._last_t = frame.t

        if frame.cursor.active:
            self.hand_present_frames += 1

        if frame.dt > 0:
            self.fps_samples.append(1.0 / frame.dt)

        if frame.button_event == "LEFT_DOWN":
            self.clicks += 1
            if self._last_up_t is not None:
                gap_ms = (frame.t - self._last_up_t) * 1000.0
                # A gap beyond a few seconds is a separate later click, not a
                # failed double-click attempt; do not let it skew the timing
                # percentiles that describe the pinch cycle itself.
                if gap_ms <= 5000.0:
                    self.pinch_cycle_ms.append(gap_ms)
            if frame.double_click_reason != "FIRST_CLICK":
                self.double_click_attempts += 1
                if frame.double_click_reason == "PROMOTED":
                    self.double_clicks += 1
                else:
                    reason = frame.double_click_reason.lower()
                    self.rejection_reasons[reason] = (
                        self.rejection_reasons.get(reason, 0) + 1
                    )

        elif frame.button_event == "LEFT_UP":
            self._last_up_t = frame.t
            self.click_travel_points.append(frame.drag_distance_points)
            if frame.drag_distance_points > config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS:
                self.drags += 1

        if frame.snapped:
            self.snaps += 1

        if frame.emergency:
            self.emergency_releases += 1

        # Cumulative counters already maintained by CursorController: take
        # the latest value rather than re-deriving it from movement_state,
        # which would double-count a switch that spans several frames.
        self.outlier_rejections = frame.cursor.outlier_count
        self.hand_switches = frame.cursor.hand_switch_count

        self._observe_pinch(frame)
        self._observe_gate(frame)

    def _observe_gate(self, frame) -> None:
        state = getattr(frame, "control_state", "ACTIVE")
        if state in ("DISARMED", "ARMING", "ARMED"):
            self.gate_seen = True
        if state == "ARMED" and self._last_gate_state != "ARMED":
            self.arms += 1
        if getattr(frame, "gate_activated", False):
            self.gate_seen = True
            self.activations += 1
            if getattr(frame, "consumed_pinches", ()):
                self.consumed_confirmations += 1
        reason = getattr(frame, "disarm_reason", "")
        if reason:
            self.disarms[reason] = self.disarms.get(reason, 0) + 1
            self.last_disarm_reason = reason
        self._last_gate_state = state

    def _observe_pinch(self, frame) -> None:
        # getattr defaults: callers (and older tests) may pass frame stubs
        # that predate these fields.
        readings = getattr(frame, "readings", None) or {}
        control = getattr(frame.cursor, "control_hand", None)
        reading = readings.get(control) if control is not None else None
        held = reading is not None and reading.pinch_state in ("PINCHED", "HOLD", "RELEASING")

        if held and self._pinch_held_since is None:
            self.pinches += 1
            self._pinch_held_since = frame.t
        elif not held and self._pinch_held_since is not None:
            self.pinch_hold_ms.append((frame.t - self._pinch_held_since) * 1000.0)
            reason = getattr(frame, "pinch_end_reason", "") or "interrupted"
            if not frame.cursor.active or reading is None:
                reason = "interrupted"
            self.pinch_ends[reason] = self.pinch_ends.get(reason, 0) + 1
            self._pinch_held_since = None

        if getattr(frame, "pinch_hold_rescued_3d", False):
            self.hold_rescue_frames += 1
        bridging = bool(getattr(frame, "dropout_bridged", ()))
        if bridging and not self._was_bridging:
            self.dropout_bridges += 1
        self._was_bridging = bridging
        self.label_flips = max(self.label_flips, int(getattr(frame, "label_flips", 0) or 0))

    @property
    def duration_seconds(self) -> float:
        if self._first_t is None or self._last_t is None:
            return 0.0
        return max(0.0, self._last_t - self._first_t)

    @property
    def double_click_success_rate(self) -> float:
        """Promoted doubles divided by attempts; 0.0 when there were none."""
        if self.double_click_attempts == 0:
            return 0.0
        return self.double_clicks / self.double_click_attempts

    def summary_lines(self) -> list[str]:
        """Human-readable summary, one line per metric.

        A metric with no observations prints "no data" rather than a zero
        that would read as a measurement.  A metric whose zero is itself
        meaningful (a count of events that simply did not happen, such as
        emergency releases) prints the zero.
        """
        lines = ["=== SESSION SUMMARY ==="]

        lines.append(
            f"  duration            {self.duration_seconds:.1f} s over {self.frames} frames"
        )
        if self.fps_samples:
            lines.append(
                f"  frame rate          p50 {percentile(self.fps_samples, 0.50):.1f}   "
                f"p10 {percentile(self.fps_samples, 0.10):.1f}   "
                f"min {min(self.fps_samples):.1f}"
            )
        else:
            lines.append("  frame rate          no data")
        if self.frames > 0:
            hand_pct = round(100 * self.hand_present_frames / self.frames)
            lines.append(f"  hand present        {hand_pct}% of frames")
        else:
            lines.append("  hand present        no data")

        lines.append("")
        lines.append(f"  pinches             {self.pinches}")
        if self.pinches > 0:
            for reason in ("opened", "fist", "interrupted"):
                count = self.pinch_ends.get(reason, 0)
                if count > 0:
                    lines.append(f"    ended: {reason:<11} {count}")
            if self.pinch_ends.get("interrupted", 0) > 0:
                lines.append("    (interrupted = the pinch ended without the fingers")
                lines.append("     opening: the hand was lost for longer than the")
                lines.append("     dropout bridge -- this is what a dropped drag is)")
        if self.pinch_hold_ms:
            lines.append(
                f"  pinch hold          p50 {percentile(self.pinch_hold_ms, 0.50):.0f} ms   "
                f"max {max(self.pinch_hold_ms):.0f} ms"
            )
        lines.append(f"  3D-kept hold frames {self.hold_rescue_frames}")
        lines.append(f"  dropouts bridged    {self.dropout_bridges}")
        lines.append(f"  label flips kept    {self.label_flips}")

        if self.gate_seen:
            lines.append("")
            lines.append(f"  armed               {self.arms}")
            lines.append(
                f"  activated           {self.activations}"
                f"   (confirmation pinches consumed: {self.consumed_confirmations})"
            )
            for reason, count in sorted(self.disarms.items()):
                lines.append(f"    disarmed: {reason:<16} {count}")

        lines.append("")
        lines.append(f"  clicks              {self.clicks}")
        if self.double_click_attempts > 0:
            rate = round(100 * self.double_click_success_rate)
            lines.append(
                f"  double-click        {self.double_clicks} of "
                f"{self.double_click_attempts} attempts ({rate}%)"
            )
            for reason in (
                "rejected_time",
                "rejected_distance",
                "rejected_no_position",
                "cleared_drag",
                "cleared_abort",
                "cleared_after_double",
            ):
                count = self.rejection_reasons.get(reason, 0)
                if count > 0:
                    label = reason.replace("_", " ").replace("cleared ", "cleared: ")
                    lines.append(f"    {label:<18} {count}")
        else:
            lines.append("  double-click        no data")
        lines.append(f"  drags               {self.drags}")
        lines.append(f"  snaps applied       {self.snaps}")

        lines.append("")
        if self.pinch_cycle_ms:
            lines.append(
                f"  pinch cycle         p50 {percentile(self.pinch_cycle_ms, 0.50):.0f} ms   "
                f"p90 {percentile(self.pinch_cycle_ms, 0.90):.0f} ms   "
                f"max {max(self.pinch_cycle_ms):.0f} ms"
            )
        else:
            lines.append("  pinch cycle         no data")
        if self.click_travel_points:
            lines.append(
                f"  click travel        p50 {percentile(self.click_travel_points, 0.50):.1f} pt   "
                f"p90 {percentile(self.click_travel_points, 0.90):.1f} pt   "
                f"max {max(self.click_travel_points):.1f} pt"
            )
        else:
            lines.append("  click travel        no data")

        lines.append("")
        lines.append(f"  emergency releases  {self.emergency_releases}")
        if self.emergency_releases > 0:
            lines.append("    (the hand was lost, or ownership genuinely")
            lines.append("     switched, while a button was held)")
        lines.append(f"  outlier rejections  {self.outlier_rejections}")
        lines.append(f"  hand switches       {self.hand_switches}")

        return lines
