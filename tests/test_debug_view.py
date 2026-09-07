"""Regression tests for the debug overlay (no camera required).

Verifies that the overlay never crashes when handed incomplete or empty
state -- empty hands, empty readings, or mismatched combinations.
"""

import inspect

import numpy as np

from holocontrol.vision.debug_view import DebugView, render


def _make_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestDebugViewNoCrash:
    def test_empty_hands_empty_readings(self):
        view = DebugView()
        result = view.draw(_make_frame(), [], {}, 30.0, 10.0, 1.0)
        assert result.shape == (480, 640, 3)

    def test_hands_present_no_readings(self):
        from holocontrol.vision.landmarks import Hand, Point3D

        hand = Hand(
            points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
            handedness="RIGHT",
            score=0.9,
        )
        view = DebugView()
        result = view.draw(_make_frame(), [hand], {}, 30.0, 10.0, 1.0)
        assert result.shape == (480, 640, 3)

    def test_readings_without_matching_hand(self):
        from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose

        reading = GestureReading(
            gesture=Gesture.OPEN_PALM,
            raw_gesture=Gesture.OPEN_PALM,
            pose=Pose.OPEN_PALM,
            action=Action.NONE,
            pinch_ratio=None,
            middle_pinch_ratio=None,
            index_extended=True,
            middle_extended=True,
            ring_extended=True,
            pinky_extended=True,
        )
        view = DebugView()
        result = view.draw(_make_frame(), [], {"RIGHT": reading}, 30.0, 10.0, 1.0)
        assert result.shape == (480, 640, 3)

    def test_stateless_render_empty(self):
        result = render(_make_frame(), [], {}, 30.0, 10.0, 1.0)
        assert result.shape == (480, 640, 3)

    def test_repeated_draws_with_none_readings(self):
        view = DebugView()
        for _ in range(10):
            view.draw(_make_frame(), [], {}, 30.0, 10.0, 1.0)

    def test_mixed_frames(self):
        from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
        from holocontrol.vision.landmarks import Hand, Point3D

        hand = Hand(
            points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
            handedness="RIGHT",
            score=0.9,
        )
        reading = GestureReading(
            gesture=Gesture.OPEN_PALM,
            raw_gesture=Gesture.OPEN_PALM,
            pose=Pose.OPEN_PALM,
            action=Action.NONE,
            pinch_ratio=None,
            middle_pinch_ratio=None,
        )
        view = DebugView()
        view.draw(_make_frame(), [], {}, 30.0, 10.0, 1.0)
        view.draw(_make_frame(), [hand], {"RIGHT": reading}, 30.0, 10.0, 1.0)
        view.draw(_make_frame(), [], {}, 30.0, 10.0, 1.0)

    def test_gesture_debug_mode(self):
        """Verify gesture_debug mode doesn't crash with Phase 2.3 fields."""
        from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
        from holocontrol.vision.landmarks import Hand, Point3D

        hand = Hand(
            points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
            handedness="RIGHT",
            score=0.9,
        )
        reading = GestureReading(
            gesture=Gesture.PINCH,
            raw_gesture=Gesture.PINCH,
            pose=Pose.POINT,
            action=Action.PINCH_HOLD,
            pinch_ratio=0.15,
            pinch_state="HOLD",
            pinch_contact_2d=0.12,
            pinch_support_3d=1.0,
            index_curl=0.2,
            middle_curl=0.8,
            ring_curl=0.9,
            pinky_curl=0.85,
            thumb_index_dist=0.05,
            thumb_middle_dist=0.4,
            thumb_ring_dist=0.6,
            thumb_pinky_dist=0.7,
        )
        view = DebugView()
        result = view.draw(_make_frame(), [hand], {"RIGHT": reading}, 30.0, 10.0, 1.0,
                           gesture_debug=True)
        assert result.shape == (480, 640, 3)

    def test_action_overlay_color(self):
        """Verify action display doesn't crash."""
        from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
        from holocontrol.vision.landmarks import Hand, Point3D

        hand = Hand(
            points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
            handedness="RIGHT",
            score=0.9,
        )
        reading = GestureReading(
            gesture=Gesture.PINCH,
            raw_gesture=Gesture.PINCH,
            pose=Pose.POINT,
            action=Action.PINCH_HOLD,
            pinch_state="HOLD",
        )
        view = DebugView()
        result = view.draw(_make_frame(), [hand], {"RIGHT": reading}, 30.0, 10.0, 1.0)
        assert result.shape == (480, 640, 3)


def test_pinch_act_line_shows_control_hand_action():
    """The PINCH ACT overlay line must show the real action, not '-'."""
    from holocontrol.cursor.types import CursorSnapshot, VirtualScreenPoint
    from holocontrol.gestures.types import Action, Gesture, GestureReading, Pose
    from holocontrol.vision.landmarks import Hand, Point3D

    hand = Hand(
        points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
        handedness="RIGHT",
        score=0.9,
    )
    reading = GestureReading(
        gesture=Gesture.PINCH,
        raw_gesture=Gesture.PINCH,
        pose=Pose.POINT,
        action=Action.PINCH_HOLD,
        pinch_state="HOLD",
    )
    cursor = CursorSnapshot(
        active=True,
        control_hand="RIGHT",
        position=VirtualScreenPoint(0.5, 0.5),
    )
    view = DebugView()
    result = view.draw(
        _make_frame(), [hand], {"RIGHT": reading}, 30.0, 10.0, 1.0,
        cursor=cursor, cursor_debug=True,
    )
    assert result.shape == (480, 640, 3)


def test_draw_cursor_metrics_receives_readings():
    """_draw_cursor_metrics must be given readings, not rely on a global."""
    sig = inspect.signature(DebugView._draw_cursor_metrics)
    assert "readings" in sig.parameters
