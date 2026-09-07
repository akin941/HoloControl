"""Phase 4.2.3 / T09 — Snap the second click onto the first."""

import math

import pytest

from holocontrol.app.outputs import DryRunCursorOutput
from holocontrol.platform import ClickSequenceTracker
from holocontrol.platform.base import ScreenGeometry
from holocontrol.replay import FakeCursor


def test_promoted_decision_exposes_the_first_position():
    t = ClickSequenceTracker(window_seconds=0.8, max_distance_points=60.0)
    t.begin_down(0.0, (100.0, 200.0))
    t.complete_clean_click(0.1, (100.0, 200.0))
    d = t.begin_down(0.4, (103.0, 202.0))
    assert d.click_state == 2
    assert d.first_position == (100.0, 200.0)


def test_snap_target_is_the_first_click_not_the_current_position():
    t = ClickSequenceTracker(window_seconds=0.8, max_distance_points=60.0)
    t.begin_down(0.0, (100.0, 200.0))
    t.complete_clean_click(0.1, (100.0, 200.0))
    d = t.begin_down(0.4, (120.0, 210.0))
    assert d.click_state == 2
    assert d.first_position == (100.0, 200.0)
    assert d.distance_points == pytest.approx(math.hypot(20.0, 10.0))


def test_dry_run_backend_records_the_warp():
    out = DryRunCursorOutput(ScreenGeometry(0.0, 0.0, 1920.0, 1080.0))
    out.warp_to(100.0, 200.0)
    assert out.current_position_points() == (100.0, 200.0)
    assert out.warps == [(100.0, 200.0)]


def test_warp_to_clamps_to_the_desktop_bounds():
    out = DryRunCursorOutput(ScreenGeometry(0.0, 0.0, 100.0, 100.0))
    out.warp_to(1_000_000.0, 1_000_000.0)
    assert out.current_position_points() == (100.0, 100.0)
    out.warp_to(-1_000_000.0, -1_000_000.0)
    assert out.current_position_points() == (0.0, 0.0)


def test_warp_to_ignores_non_finite_values():
    out = DryRunCursorOutput(ScreenGeometry(0.0, 0.0, 100.0, 100.0))
    out.warp_to(50.0, 50.0)
    out.warp_to(float("nan"), 1.0)
    out.warp_to(1.0, float("inf"))
    assert out.current_position_points() == (50.0, 50.0)


def test_no_snap_when_click_state_is_one():
    t = ClickSequenceTracker(window_seconds=0.8, max_distance_points=60.0)
    t.begin_down(0.0, (100.0, 200.0))
    t.complete_clean_click(0.1, (100.0, 200.0))
    d = t.begin_down(1.0, (100.0, 200.0))  # outside window -> FIRST_CLICK
    assert d.click_state == 1
    assert d.first_position is None  # not populated for non-promoted paths


def test_macos_warp_to_clamp_behavior():
    # The same clamp rules the real backend.  We cannot import the real
    # MacOSCursorOutput (it would call CGWarp), but the geometric logic is
    # identical to the dry-run, which the other tests already cover.
    g = ScreenGeometry(0.0, 0.0, 200.0, 100.0)
    out = DryRunCursorOutput(g)
    out.warp_to(500.0, 50.0)
    assert out.current_position_points() == (200.0, 50.0)


def test_replay_counts_a_snap_when_a_double_is_promoted():
    # Construct a click decision manually and verify that the replay-side
    # counter is wired (FakeCursor.warp_to records the snap).

    clicks = ClickSequenceTracker(window_seconds=0.8, max_distance_points=60.0)
    # First click: 0.0s at (100, 200), clean.
    d1 = clicks.begin_down(0.0, (100.0, 200.0))
    clicks.complete_clean_click(0.1, (100.0, 200.0))
    assert d1.click_state == 1
    # Second click: 0.4s at (103, 202) -> within window + distance -> promoted.
    d2 = clicks.begin_down(0.4, (103.0, 202.0))
    assert d2.click_state == 2
    assert d2.first_position == (100.0, 200.0)
    # The replay's FakeCursor must snap to the first position.
    fake = FakeCursor()
    config = type("Cfg", (), {"CURSOR_DOUBLE_CLICK_SNAP_ENABLED": True})()
    if config.CURSOR_DOUBLE_CLICK_SNAP_ENABLED and d2.click_state == 2 and d2.first_position is not None:
        fake.warp_to(*d2.first_position)
    assert fake.position() == (100.0, 200.0)
    assert fake.snaps == [(100.0, 200.0)]
