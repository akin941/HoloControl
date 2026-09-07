"""Phase 4.2.3 — Gesture-aware double-click compensation.

Tests the pure ClickSequenceTracker (clickState 1 vs 2 based on a gesture
window + spatial tolerance + clean-click qualification).  No real cursor is
moved/clicked; everything is a fake backend or pure state.
"""

import pytest

from holocontrol.platform import ClickSequenceTracker


def _tracker(window=0.8, dist=20.0):
    return ClickSequenceTracker(window_seconds=window, max_distance_points=dist)


# ------------------------------------------------------------------ #
# SINGLE CLICK (no second within window)
# ------------------------------------------------------------------ #

def test_single_click_is_click_state_1():
    t = _tracker()
    # First down: no prior -> state 1.
    assert t.begin_down(0.0, (100.0, 100.0)) == 1


def test_second_click_outside_window_is_state_1():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))         # first (would be 1)
    t.complete_clean_click(0.1, (100.0, 100.0))  # clean first click recorded
    # Second down 1.0 s later (window 0.8) -> state 1.
    assert t.begin_down(1.0, (100.0, 100.0)) == 1


def test_second_click_too_far_is_state_1():
    t = _tracker(dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Second down 0.2 s later but 50 pt away -> state 1.
    assert t.begin_down(0.3, (150.0, 100.0)) == 1


# ------------------------------------------------------------------ #
# DOUBLE CLICK
# ------------------------------------------------------------------ #

def test_qualified_second_click_is_state_2():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Within window (0.8) and distance -> state 2.
    assert t.begin_down(0.4, (102.0, 100.0)) == 2


def test_time_boundary_is_deterministic():
    t = _tracker(window=0.8)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Exactly at the window boundary (not >) -> qualifies (state 2).
    assert t.begin_down(0.9, (100.0, 100.0)) == 2  # 0.9 - 0.1 = 0.8 <= 0.8
    # Reset happens on consume, so re-arm manually:
    t2 = _tracker(window=0.8)
    t2.begin_down(0.0, (100.0, 100.0))
    t2.complete_clean_click(0.1, (100.0, 100.0))
    assert t2.begin_down(0.91, (100.0, 100.0)) == 1  # > window


def test_distance_boundary_is_deterministic():
    t = _tracker(dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Exactly 20 pt away -> <= threshold -> qualifies.
    t2 = _tracker(dist=20.0)
    t2.begin_down(0.0, (100.0, 100.0))
    t2.complete_clean_click(0.1, (100.0, 100.0))
    assert t2.begin_down(0.3, (120.0, 100.0)) == 2  # 20.0 <= 20.0
    t3 = _tracker(dist=20.0)
    t3.begin_down(0.0, (100.0, 100.0))
    t3.complete_clean_click(0.1, (100.0, 100.0))
    assert t3.begin_down(0.3, (120.1, 100.0)) == 1  # > 20.0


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
    # A later down cannot be a double-click now.
    assert t.begin_down(0.4, (100.0, 100.0)) == 1


def test_after_completed_double_click_history_resets():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.begin_down(0.4, (100.0, 100.0)) == 2  # double-click consumed
    # Since begin_down consumed the history, a third click is state 1.
    assert t.begin_down(0.6, (100.0, 100.0)) == 1


def test_begin_down_consumes_pending_even_if_unqualified():
    t = _tracker(window=0.8, dist=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Unqualified (too far) -> state 1, but pending must be consumed.
    assert t.begin_down(0.3, (500.0, 100.0)) == 1
    assert t.has_pending is False


def test_no_position_qualifies_as_state_1():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    # Second down with no position (missing) -> cannot be double.
    assert t.begin_down(0.4, None) == 1


def test_age_since_last_clean_click_is_ms():
    t = _tracker()
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.25, (100.0, 100.0))
    assert t.age_since_last_ms(0.75) == pytest.approx(500.0)
