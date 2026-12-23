"""What the preview, the page and the trace say about the buttons. Decides nothing."""

from __future__ import annotations

from typing import Any

from holocontrol import config
from holocontrol.app.session import Session, SessionFrame
from holocontrol.platform import ButtonDebugLatch


class ButtonPanel:
    def __init__(self, *, left: bool, right: bool, dry_run: bool) -> None:
        """``left``, ``right``: whether that button may really be pressed."""
        self._dry_run = dry_run
        self._left, self._right = _latch(left), _latch(right)
        self._last = self._right_last = "NONE"
        self._sequence, self._clean_age_ms, self._window_open = "NONE", 0.0, False
        self._sf: SessionFrame | None = None
        self._gate_engaged, self._suppressed = False, 0

    @property
    def presses(self) -> int:
        return self._left.down_count if self._left is not None else 0

    def update(
        self, sf: SessionFrame, session: Session, t: float, now: float,
        *, gate_engaged: bool, suppressed: int,
    ) -> None:
        """``t``: when the picture was taken; ``now``: the clock."""
        self._sf, self._gate_engaged, self._suppressed = sf, gate_engaged, suppressed
        clicks = session.clicks
        self._window_open = clicks.pending_within_window(t) if clicks is not None else False
        self._sequence, self._clean_age_ms = "NONE", 0.0
        if session.right_button is not None and self._right is not None:
            # The right button's controller uses the same events as the left one's.
            self._right_last = self._note(self._right, sf.right_button_event, sf, now)
        if session.button is not None and self._left is not None:
            self._last = self._note(self._left, sf.button_event, sf, now)
            if clicks is not None:
                self._sequence = (
                    "SECOND" if sf.click_state == 2 else "FIRST" if clicks.has_pending else "NONE"
                )
                self._clean_age_ms = clicks.age_since_last_ms(now)

    def _note(self, latch: ButtonDebugLatch, event: str, sf: SessionFrame, now: float) -> str:
        if event in ("LEFT_DOWN", "LEFT_UP"):
            latch.record(event.replace("LEFT", "WOULD") if self._dry_run else event, 0.0, 0.0, now)
        elif sf.emergency:
            latch.record("EMERGENCY_UP", 0.0, 0.0, now)
        view = latch.view(now)
        return view.event if view is not None else "NONE"

    def overlay(self) -> dict[str, Any]:
        sf = self._sf
        assert sf is not None, "update comes first"
        return {
            "button_state": sf.button_state,
            "button_last_event": self._last,
            "button_down_age_ms": sf.down_age_ms,
            "button_drag_dist": sf.drag_distance_points,
            "button_down_count": self.presses,
            "button_up_count": self._left.up_count if self._left is not None else 0,
            "button_emergency_count": self._emergencies,
            "drag_event_count": 0,
            "drag_gate_engaged": self._gate_engaged,
            "drag_suppressed": self._suppressed,
            "snap_count": int(sf.snapped),
            "dbl_window_open": self._window_open,
            "click_seq_label": self._sequence,
            "click_state": sf.click_state,
            "click_last_clean_age_ms": self._clean_age_ms,
            "dbl_reason": sf.double_click_reason,
            "dbl_age_ms": sf.double_click_age_ms,
            "dbl_distance": sf.double_click_distance,
            "right_button_state": sf.right_button_state,
            "right_button_last_event": self._right_last,
            "right_button_down_age_ms": sf.right_down_age_ms,
            "right_button_down_count": self._right.down_count if self._right is not None else 0,
            "right_button_up_count": self._right.up_count if self._right is not None else 0,
            "right_button_emergency_count": self._right.emergency_count if self._right is not None else 0,
        }

    def for_trace(self) -> dict[str, Any]:
        sf = self._sf
        assert sf is not None, "update comes first"
        return {
            "state": sf.button_state,
            "event": sf.button_event,
            "click_state": sf.click_state,
            "down_age_ms": sf.down_age_ms,
            "drag_dist": sf.drag_distance_points,
            "emergency_count": self._emergencies,
            "drag_gate_engaged": self._gate_engaged,
            "drag_suppressed": self._suppressed,
            "snap": int(sf.snapped),
            "dbl_window": self._window_open,
            "dbl_reason": sf.double_click_reason,
            "dbl_age_ms": sf.double_click_age_ms,
            "dbl_distance": sf.double_click_distance,
        }

    @property
    def _emergencies(self) -> int:
        return self._left.emergency_count if self._left is not None else 0


def _latch(wanted: bool) -> ButtonDebugLatch | None:
    if not wanted:
        return None
    return ButtonDebugLatch(display_seconds=config.CURSOR_BUTTON_LAST_EVENT_DISPLAY_SECONDS)
