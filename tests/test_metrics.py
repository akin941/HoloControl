"""Unit tests for holocontrol.app.metrics.SessionMetrics.

Uses a lightweight stand-in for SessionFrame/CursorSnapshot instead of
driving the real pipeline, since SessionMetrics only duck-types the handful
of attributes it reads.  test_session.py and test_replay.py exercise the
real integration.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from holocontrol.app.metrics import SessionMetrics


@dataclass
class _CursorStub:
    active: bool = True
    outlier_count: int = 0
    hand_switch_count: int = 0


@dataclass
class _FrameStub:
    t: float
    dt: float = 1.0 / 30.0
    cursor: _CursorStub = None  # type: ignore[assignment]
    button_event: str = "NONE"
    double_click_reason: str = "FIRST_CLICK"
    drag_distance_points: float = 0.0
    snapped: bool = False
    emergency: str = ""

    def __post_init__(self) -> None:
        if self.cursor is None:
            self.cursor = _CursorStub()


def _down(t: float, reason: str = "FIRST_CLICK") -> _FrameStub:
    return _FrameStub(t=t, button_event="LEFT_DOWN", double_click_reason=reason)


def _up(t: float, travel: float = 0.0, snapped: bool = False) -> _FrameStub:
    return _FrameStub(t=t, button_event="LEFT_UP", drag_distance_points=travel, snapped=snapped)


def test_double_click_rate_counts_rejections_as_attempts():
    m = SessionMetrics()
    m.observe(_down(0.0, "FIRST_CLICK"))
    m.observe(_up(0.1))
    m.observe(_down(0.2, "PROMOTED"))
    m.observe(_up(0.3))
    m.observe(_down(1.0, "FIRST_CLICK"))
    m.observe(_up(1.1))
    m.observe(_down(2.0, "REJECTED_TIME"))
    m.observe(_up(2.1))

    assert m.double_click_attempts == 2
    assert m.double_clicks == 1
    assert m.double_click_success_rate == pytest.approx(0.5)


def test_rate_is_zero_when_there_were_no_attempts():
    m = SessionMetrics()
    m.observe(_down(0.0, "FIRST_CLICK"))
    m.observe(_up(0.1))
    assert m.double_click_attempts == 0
    assert m.double_click_success_rate == 0.0


def test_pinch_cycle_measures_up_to_next_down_not_up_to_up():
    m = SessionMetrics()
    m.observe(_up(0.0))
    m.observe(_down(0.3))  # 300 ms gap: up -> down
    assert m.pinch_cycle_ms == pytest.approx([300.0])


def test_pinch_cycle_ignores_long_gaps():
    m = SessionMetrics()
    m.observe(_up(0.0))
    m.observe(_down(30.0))  # 30 s gap: a separate later click, not a cycle
    assert m.pinch_cycle_ms == []


def test_click_travel_is_recorded_on_left_up():
    m = SessionMetrics()
    m.observe(_up(0.0, travel=3.5))
    m.observe(_up(1.0, travel=40.0))
    assert m.click_travel_points == pytest.approx([3.5, 40.0])


def test_drag_detected_when_travel_exceeds_the_clean_threshold():
    from holocontrol import config

    m = SessionMetrics()
    m.observe(_up(0.0, travel=config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS - 1.0))
    m.observe(_up(1.0, travel=config.CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS + 1.0))
    assert m.drags == 1


def test_summary_says_no_data_instead_of_zero_when_nothing_happened():
    m = SessionMetrics()
    m.observe(_FrameStub(t=0.0))
    lines = "\n".join(m.summary_lines())
    assert "double-click        no data" in lines
    assert "pinch cycle         no data" in lines
    assert "click travel        no data" in lines


def test_summary_flags_emergency_releases():
    m = SessionMetrics()
    m.observe(_FrameStub(t=0.0, emergency="hand lost"))
    lines = "\n".join(m.summary_lines())
    assert "emergency releases  1" in lines
    assert "hand was lost" in lines


def test_summary_omits_emergency_explanation_when_there_were_none():
    m = SessionMetrics()
    m.observe(_FrameStub(t=0.0))
    lines = "\n".join(m.summary_lines())
    assert "emergency releases  0" in lines
    assert "hand was lost" not in lines


def test_observe_is_pure_accumulation():
    frame = _up(0.0, travel=5.0)
    m1 = SessionMetrics()
    m1.observe(frame)
    m2 = SessionMetrics()
    m2.observe(frame)
    m2.observe(frame)
    assert m2.frames == 2 * m1.frames
    assert m2.click_travel_points == m1.click_travel_points * 2


def test_duration_uses_frame_timestamps_not_an_assumed_frame_rate():
    m = SessionMetrics()
    m.observe(_FrameStub(t=10.0))
    m.observe(_FrameStub(t=10.0))
    m.observe(_FrameStub(t=10.0))
    m.observe(_FrameStub(t=22.5))
    # 4 frames at an assumed fixed 30 fps would report ~0.13 s; the real
    # span between the first and last frame is 12.5 s.
    assert m.duration_seconds == pytest.approx(12.5)


def test_hand_present_uses_cursor_active_not_frame_count():
    m = SessionMetrics()
    m.observe(_FrameStub(t=0.0, cursor=_CursorStub(active=True)))
    m.observe(_FrameStub(t=1.0, cursor=_CursorStub(active=False)))
    m.observe(_FrameStub(t=2.0, cursor=_CursorStub(active=False)))
    m.observe(_FrameStub(t=3.0, cursor=_CursorStub(active=False)))
    assert m.hand_present_frames == 1
    lines = "\n".join(m.summary_lines())
    assert "hand present        25% of frames" in lines


def test_outlier_and_switch_counts_take_the_latest_cumulative_value():
    m = SessionMetrics()
    m.observe(_FrameStub(t=0.0, cursor=_CursorStub(outlier_count=1, hand_switch_count=0)))
    m.observe(_FrameStub(t=1.0, cursor=_CursorStub(outlier_count=1, hand_switch_count=1)))
    m.observe(_FrameStub(t=2.0, cursor=_CursorStub(outlier_count=3, hand_switch_count=1)))
    # A naive "increment whenever movement_state says so" scheme could easily
    # double-count a switch that spans several frames; reading the
    # controller's own running totals cannot.
    assert m.outlier_rejections == 3
    assert m.hand_switches == 1


def test_snaps_are_counted():
    m = SessionMetrics()
    m.observe(_up(0.0, snapped=True))
    m.observe(_up(1.0, snapped=False))
    assert m.snaps == 1
