"""Unit tests for holocontrol.stats (pure, no camera required)."""

import pytest

from holocontrol.stats import LatencyMeter, RateTracker


class TestRateTracker:
    def test_no_samples_is_zero(self):
        assert RateTracker().fps == 0.0

    def test_single_sample_is_zero(self):
        tracker = RateTracker()
        tracker.update(100.0)
        assert tracker.fps == 0.0

    def test_constant_interval(self):
        tracker = RateTracker(window_seconds=1.0)
        for i in range(31):  # 30 fps for 1 second
            tracker.update(i / 30.0)
        assert tracker.fps == pytest.approx(30.0)

    def test_old_samples_leave_window(self):
        tracker = RateTracker(window_seconds=1.0)
        tracker.update(0.0)
        tracker.update(10.0)
        tracker.update(10.5)
        # Only the last two samples are inside the window.
        assert tracker.fps == pytest.approx(2.0)

    def test_duplicate_timestamp_is_zero(self):
        tracker = RateTracker()
        tracker.update(5.0)
        tracker.update(5.0)
        assert tracker.fps == 0.0

    def test_invalid_window_rejected(self):
        with pytest.raises(ValueError):
            RateTracker(window_seconds=0)


class TestLatencyMeter:
    def test_initial_average_is_zero(self):
        assert LatencyMeter().avg_ms == 0.0

    def test_first_sample_becomes_average(self):
        meter = LatencyMeter()
        result = meter.update(12.0)
        assert result == pytest.approx(12.0)
        assert meter.avg_ms == pytest.approx(12.0)

    def test_exponential_weighting(self):
        meter = LatencyMeter(alpha=0.1)
        meter.update(10.0)
        result = meter.update(20.0)
        assert result == pytest.approx(0.1 * 20.0 + 0.9 * 10.0)

    def test_alpha_one_takes_last_value(self):
        meter = LatencyMeter(alpha=1.0)
        meter.update(10.0)
        assert meter.update(50.0) == pytest.approx(50.0)

    def test_negative_duration_rejected(self):
        with pytest.raises(ValueError):
            LatencyMeter().update(-1.0)

    def test_invalid_alpha_rejected(self):
        with pytest.raises(ValueError):
            LatencyMeter(alpha=0.0)
        with pytest.raises(ValueError):
            LatencyMeter(alpha=1.5)
