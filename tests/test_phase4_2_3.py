"""Phase 4.2.3 — Gesture-aware double-click compensation (T07 enriched).

Tests the pure ClickSequenceTracker (clickState 1 vs 2 with reason / age /
distance).  No real cursor is moved/clicked; everything is a fake backend or
pure state.
"""

import pytest

from holocontrol.platform import ClickSequenceTracker, DoubleClickReason


def _tracker(window=0.8, dist=20.0):
    return ClickSequenceTracker(window_seconds=window, max_distance_points=dist)


# ------------------------------------------------------------------ #
# SINGLE CLICK (no second within window)
# ------------------------------------------------------------------ #

def test_single_click_is_click_state_1():
    t = _tracker()
    d = t.begin_down(0.0, (100.0, 100.0))
    assert d.click_state == 1
    assert d.reason is DoubleClickReason.FIRST_CLICK


def test_second_click_outside_window_is_state_1():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))         # first (would be 1)
    t.complete_clean_click(0.1, (100.0, 100.0))  # clean first click recorded
    d = t.begin_down(1.0, (100.0, 100.0))
    assert d.click_state == 1
    assert d.reason is DoubleClickReason.REJECTED_TIME


def test_second_click_too_far_is_state_1():
    t = _tracker(dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.3, (150.0, 100.0))
    assert d.click_state == 1
    assert d.reason is DoubleClickReason.REJECTED_DISTANCE


# ------------------------------------------------------------------ #
# DOUBLE CLICK
# ------------------------------------------------------------------ #

def test_qualified_second_click_is_state_2():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.4, (102.0, 100.0))
    assert d.click_state == 2
    assert d.reason is DoubleClickReason.PROMOTED


def test_time_boundary_is_deterministic():
    t = _tracker(window=0.8)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.9, (100.0, 100.0))  # 0.9 - 0.1 = 0.8 <= 0.8
    assert d.click_state == 2
    assert d.reason is DoubleClickReason.PROMOTED

    t2 = _tracker(window=0.8)
    t2.begin_down(0.0, (100.0, 100.0))
    t2.complete_clean_click(0.1, (100.0, 100.0))
    d2 = t2.begin_down(0.91, (100.0, 100.0))  # > window
    assert d2.click_state == 1
    assert d2.reason is DoubleClickReason.REJECTED_TIME


def test_distance_boundary_is_deterministic():
    t = _tracker(dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.3, (120.0, 100.0))  # 20.0 <= 20.0
    assert d.click_state == 2
    assert d.reason is DoubleClickReason.PROMOTED

    t2 = _tracker(dist=20.0)
    t2.begin_down(0.0, (100.0, 100.0))
    t2.complete_clean_click(0.1, (100.0, 100.0))
    d2 = t2.begin_down(0.3, (120.1, (100.0)))  # > 20.0
    assert d2.click_state == 1
    assert d2.reason is DoubleClickReason.REJECTED_DISTANCE


# ------------------------------------------------------------------ #
# CLEAN-CLICK QUALIFICATION
# ------------------------------------------------------------------ #

def test_invalidate_clears_pending():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.has_pending is True
    t.invalidate()
    assert t.has_pending is False
    d = t.begin_down(0.4, (100.0, 100.0))
    assert d.click_state == 1
    # After invalidate, the tracker's remembered reason is the default CLEARED_ABORT
    # (no specific reason was supplied at invalidate time).
    assert d.reason is DoubleClickReason.CLEARED_ABORT


def test_after_completed_double_click_history_resets():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.begin_down(0.4, (100.0, 100.0)).click_state == 2
    d = t.begin_down(0.6, (100.0, 100.0))
    # After a promoted double, begin_down consumed the history AND remembered
    # CLEARED_AFTER_DOUBLE so a third down surfaces that as its reason (FIRST is
    # only the very first down of the whole session).
    assert d.reason is DoubleClickReason.CLEARED_AFTER_DOUBLE
    assert d.click_state == 1


def test_begin_down_consumes_pending_even_if_unqualified():
    t = _tracker(window=0.8, dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.3, (500.0, 100.0))
    assert d.click_state == 1
    assert d.reason is DoubleClickReason.REJECTED_DISTANCE
    assert t.has_pending is False


def test_no_position_qualifies_as_state_1():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.4, None)
    assert d.click_state == 1
    assert d.reason is DoubleClickReason.REJECTED_NO_POSITION


def test_age_since_last_clean_click_is_ms():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.25, (100.0, 100.0))
    assert t.age_since_last_ms(0.75) == pytest.approx(500.0)


# ------------------------------------------------------------------ #
# Phase 4.2.3 / 4.2.1 T07: reason richness
# ------------------------------------------------------------------ #

def test_reason_first_click_when_no_history():
    t = _tracker()
    d = t.begin_down(0.0, (100.0, 100.0))
    assert d.reason is DoubleClickReason.FIRST_CLICK
    assert d.click_state == 1


def test_reason_rejected_time_reports_the_gap():
    t = _tracker(window=0.5)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(1.1, (100.0, 100.0))
    assert d.reason is DoubleClickReason.REJECTED_TIME
    # Gap should be 1.1 - 0.1 = 1.0 seconds = 1000 ms.
    assert d.age_ms == pytest.approx(1000.0)


def test_reason_rejected_distance_reports_the_distance():
    t = _tracker(dist=10.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    d = t.begin_down(0.3, (200.0, 100.0))
    assert d.reason is DoubleClickReason.REJECTED_DISTANCE
    assert d.distance_points == pytest.approx(100.0)


def test_reason_cleared_drag_after_a_dragging_interaction():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Caller decides the previous click was a drag; it invalidates with CLEARED_DRAG.
    t.invalidate(DoubleClickReason.CLEARED_DRAG)
    d = t.begin_down(0.4, (100.0, 100.0))
    # The tracker remembers the cancel reason and surfaces it.
    assert d.reason is DoubleClickReason.CLEARED_DRAG
    assert d.click_state == 1


def test_reason_cleared_abort_after_invalidate():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    t.invalidate(DoubleClickReason.CLEARED_ABORT)
    d = t.begin_down(0.4, (100.0, 100.0))
    assert d.reason is DoubleClickReason.CLEARED_ABORT


def test_promoted_decision_carries_first_position():
    t = _tracker()
    t.begin_down(0.0, (200.0, 300.0))
    t.complete_clean_click(0.1, (200.0, 300.0))
    d = t.begin_down(0.4, (203.0, 301.0))
    assert d.reason is DoubleClickReason.PROMOTED
    assert d.first_position == (200.0, 300.0)


def test_reason_cleared_after_double_prevents_triple():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.begin_down(0.4, (100.0, 100.0)).click_state == 2
    # After a promoted double, the tracker resets; the next down surfaces
    # CLEARED_AFTER_DOUBLE so a third click is clickState=1 with a clear reason
    # (no triple-click is silently promoted).
    d = t.begin_down(0.6, (100.0, 100.0))
    assert d.reason is DoubleClickReason.CLEARED_AFTER_DOUBLE
    assert d.click_state == 1


def test_pending_within_window_expires():
    """The overlay's DBL WINDOW open/closed reads this (moved from the removed
    priming tests: the window itself outlived the priming it once drove)."""
    from holocontrol.platform import ClickSequenceTracker

    t = ClickSequenceTracker(window_seconds=0.5, max_distance_points=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.pending_within_window(0.4) is True
    assert t.has_pending is True
    assert t.pending_within_window(0.8) is False
