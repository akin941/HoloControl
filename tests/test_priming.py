"""Phase 4.2.3 / T10 — Primed pinch confirmation."""


import holocontrol.config as config
from holocontrol.gestures.state_machine import _PinchStateMachine
from holocontrol.gestures.types import Pose


def _drive_to_far(sm, n=3):
    """Send a few frames above EXIT so the state machine reaches FAR_ARMED."""
    for _ in range(n):
        sm.update(0.60, 0.0, Pose.POINT, 0.0)


def _drive_to_far(sm, n=1):
    sm.update(0.60, 0.0, Pose.POINT, 0.0)
    for _ in range(n - 1):
        sm.update(0.60, 0.0, Pose.POINT, 0.0)


def test_primed_pinch_starts_in_fewer_frames():
    sm = _PinchStateMachine()
    _drive_to_far(sm)
    frames = 0
    while sm.state not in ("STARTING", "PINCHED") and frames < 200:
        sm.update(0.10, 0.0, Pose.POINT, 0.0)
        frames += 1
    unprimed_frames = frames
    assert sm.state in ("STARTING", "PINCHED")

    sm2 = _PinchStateMachine()
    _drive_to_far(sm2)
    sm2.set_primed(True)
    frames = 0
    while sm2.state not in ("STARTING", "PINCHED") and frames < 200:
        sm2.update(0.10, 0.0, Pose.POINT, 0.0)
        frames += 1
    primed_frames = frames
    assert sm2.state in ("STARTING", "PINCHED")
    assert primed_frames < unprimed_frames


def test_priming_does_not_change_the_release_edge():
    sm = _PinchStateMachine()
    sm.set_primed(True)
    _drive_to_far(sm)
    for _ in range(2 * config.PINCH_ACTION_CONFIRM_FRAMES):
        sm.update(0.10, 0.0, Pose.POINT, 0.0)
    for _ in range(2 * config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
        sm.update(0.10, 0.0, Pose.POINT, 0.0)
    primed_release = 0
    for _ in range(200):
        sm.update(0.60, 0.0, Pose.OPEN_PALM, 0.0)
        primed_release += 1
        if sm.state == "RELEASING":
            break
    assert sm.state == "RELEASING"

    sm2 = _PinchStateMachine()
    _drive_to_far(sm2)
    for _ in range(2 * config.PINCH_ACTION_CONFIRM_FRAMES):
        sm2.update(0.10, 0.0, Pose.POINT, 0.0)
    for _ in range(2 * config.PINCH_HOLD_EXIT_CONFIRM_FRAMES):
        sm2.update(0.10, 0.0, Pose.POINT, 0.0)
    unprimed_release = 0
    for _ in range(200):
        sm2.update(0.60, 0.0, Pose.OPEN_PALM, 0.0)
        unprimed_release += 1
        if sm2.state == "RELEASING":
            break
    assert primed_release == unprimed_release


def test_priming_can_be_disabled_by_config(monkeypatch):
    monkeypatch.setattr(config, "PINCH_PRIMING_ENABLED", False)
    sm = _PinchStateMachine()
    sm.set_primed(True)
    _drive_to_far(sm)
    frames = 0
    while sm.state not in ("STARTING", "PINCHED") and frames < 200:
        sm.update(0.10, 0.0, Pose.POINT, 0.0)
        frames += 1
    # Even with set_primed(True), the config switch reverts to the full count.
    # Total = 1 (FAR seed) + 2 * ACTION_CONFIRM = 7, minus 1 because the
    # last frame reaches PINCHED just before the next iteration.
    assert frames + 1 == 1 + 2 * config.PINCH_ACTION_CONFIRM_FRAMES


def test_unarmed_safety_still_holds_when_primed():
    sm = _PinchStateMachine()
    sm.set_primed(True)
    for _ in range(5):
        sm.update(0.10, 0.0, Pose.POINT, 0.0)
    assert sm.state == "UNARMED"


def test_fist_still_blocks_arming_when_primed():
    sm = _PinchStateMachine()
    sm.set_primed(True)
    for _ in range(2 * config.PINCH_ACTION_CONFIRM_FRAMES + 5):
        sm.update(0.10, 1.0, Pose.FIST, 0.0)
    assert sm.state != "STARTING"


def test_engine_primes_hands_added_after_the_flag_was_set():
    from holocontrol.gestures.state_machine import GestureEngine

    eng = GestureEngine()
    eng.set_primed(True)
    from holocontrol.vision.landmarks import Hand
    from tests.hand_factory import make_points

    hand = Hand(make_points(), "RIGHT", 0.9)
    eng.update([hand])
    tracker = eng._trackers["RIGHT"]
    assert tracker._pinch_sm._primed is True


def test_pending_within_window_expires():
    from holocontrol.platform import ClickSequenceTracker

    t = ClickSequenceTracker(window_seconds=0.5, max_distance_points=20.0)
    t.begin_down(0.0, (100.0, 100.0))
    t.complete_clean_click(0.1, (100.0, 100.0))
    assert t.pending_within_window(0.4) is True
    assert t.has_pending is True
    assert t.pending_within_window(0.8) is False
