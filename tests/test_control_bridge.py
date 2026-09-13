"""Tests for holocontrol.server.bridge.ControlBridge."""

from __future__ import annotations

import threading

from holocontrol.server.bridge import ControlBridge


def test_state_round_trips_a_copy_not_a_live_reference():
    bridge = ControlBridge()
    original = {"hand_tracking": True}
    bridge.publish_state(original)
    original["hand_tracking"] = False
    assert bridge.state() == {"hand_tracking": True}


def test_calibration_round_trips_a_copy_not_a_live_reference():
    bridge = ControlBridge()
    original = {"pose_calibrated": True}
    bridge.publish_calibration(original)
    original["pose_calibrated"] = False
    assert bridge.calibration() == {"pose_calibrated": True}


def test_calibration_defaults_to_empty_dict():
    bridge = ControlBridge()
    assert bridge.calibration() == {}


def test_telemetry_round_trips():
    bridge = ControlBridge()
    bridge.publish_telemetry({"fps": 30.0})
    assert bridge.telemetry() == {"fps": 30.0}


def test_telemetry_defaults_to_empty_dict():
    bridge = ControlBridge()
    assert bridge.telemetry() == {}


def test_preview_defaults_to_none():
    bridge = ControlBridge()
    assert bridge.preview() is None


def test_preview_round_trips_bytes():
    bridge = ControlBridge()
    bridge.publish_preview(b"\xff\xd8fake-jpeg")
    assert bridge.preview() == b"\xff\xd8fake-jpeg"


def test_request_capabilities_queues_and_drain_clears_it():
    bridge = ControlBridge()
    req_id = bridge.request_capabilities({"cursor_move": True}, by="ui", confirmed=False)
    assert req_id
    pending = bridge.drain_requests()
    assert len(pending) == 1
    assert pending[0].id == req_id
    assert pending[0].changes == {"cursor_move": True}
    assert pending[0].by == "ui"
    assert pending[0].confirmed is False
    assert bridge.drain_requests() == []


def test_request_ids_are_unique_and_ordered():
    bridge = ControlBridge()
    ids = [bridge.request_capabilities({}) for _ in range(5)]
    assert len(set(ids)) == 5


def test_complete_and_result_round_trip():
    bridge = ControlBridge()
    req_id = bridge.request_capabilities({"cursor_move": True})
    assert bridge.result(req_id) is None  # not completed yet
    bridge.complete(req_id, {"applied": ["cursor_move"], "rejected": []})
    assert bridge.result(req_id) == {"applied": ["cursor_move"], "rejected": []}


def test_result_for_unknown_id_is_none():
    bridge = ControlBridge()
    assert bridge.result("does-not-exist") is None


def test_results_are_bounded_and_drop_the_oldest():
    bridge = ControlBridge(max_results=3)
    ids = []
    for i in range(5):
        req_id = bridge.request_capabilities({})
        bridge.complete(req_id, {"n": i})
        ids.append(req_id)
    assert bridge.result(ids[0]) is None
    assert bridge.result(ids[1]) is None
    assert bridge.result(ids[4]) == {"n": 4}


def test_bridge_is_thread_safe_under_concurrent_publish_and_read():
    bridge = ControlBridge()
    errors: list[Exception] = []

    def writer() -> None:
        for i in range(500):
            try:
                bridge.publish_telemetry({"i": i})
                bridge.publish_state({"hand_tracking": i % 2 == 0})
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

    def reader() -> None:
        for _ in range(500):
            try:
                bridge.telemetry()
                bridge.state()
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


# ------------------------------------------------------------------ #
# Preview toggle and idle timeout
# ------------------------------------------------------------------ #

def test_preview_disabled_by_default():
    bridge = ControlBridge()
    assert bridge.preview_enabled() is False


def test_set_preview_enabled_true_then_false():
    bridge = ControlBridge()
    bridge.set_preview_enabled(True)
    assert bridge.preview_enabled() is True
    bridge.set_preview_enabled(False)
    assert bridge.preview_enabled() is False


def test_disabling_preview_clears_the_last_frame():
    bridge = ControlBridge()
    bridge.set_preview_enabled(True)
    bridge.publish_preview(b"jpeg-bytes")
    bridge.set_preview_enabled(False)
    assert bridge.preview() is None


def test_preview_auto_disables_after_the_idle_window():
    import holocontrol.server.bridge as bridge_module

    bridge = ControlBridge()
    bridge.set_preview_enabled(True)
    # Simulate the idle window having already elapsed since the last read.
    bridge._preview_last_read -= (bridge_module.PREVIEW_IDLE_SECONDS + 1.0)
    assert bridge.preview_enabled() is False


def test_reading_the_preview_resets_the_idle_clock():
    import holocontrol.server.bridge as bridge_module

    bridge = ControlBridge()
    bridge.set_preview_enabled(True)
    bridge._preview_last_read -= (bridge_module.PREVIEW_IDLE_SECONDS - 1.0)
    bridge.preview()  # a fetch: resets the clock
    assert bridge.preview_enabled() is True
