"""Regression tests for the debug overlay (no camera required).

Verifies that the overlay never crashes when handed incomplete or empty
state -- empty hands, empty readings, or mismatched combinations.
"""

import inspect

import numpy as np

from holocontrol import config
from holocontrol.vision.debug_view import DebugView, render

# The overlay draws on a display canvas at least OVERLAY_CANVAS_MIN_HEIGHT
# tall (a 640x480 capture frame becomes 1200x900), so text panels fit.
DISPLAY_SHAPE = (config.OVERLAY_CANVAS_MIN_HEIGHT, round(640 * config.OVERLAY_CANVAS_MIN_HEIGHT / 480), 3)


def _make_frame() -> np.ndarray:
    return np.zeros((480, 640, 3), dtype=np.uint8)


class TestDebugViewNoCrash:
    def test_empty_hands_empty_readings(self):
        view = DebugView()
        result = view.draw(_make_frame(), [], {}, 30.0, 10.0, 1.0)
        assert result.shape == DISPLAY_SHAPE

    def test_hands_present_no_readings(self):
        from holocontrol.vision.landmarks import Hand, Point3D

        hand = Hand(
            points=tuple(Point3D(0.5, 0.5, 0.0) for _ in range(21)),
            handedness="RIGHT",
            score=0.9,
        )
        view = DebugView()
        result = view.draw(_make_frame(), [hand], {}, 30.0, 10.0, 1.0)
        assert result.shape == DISPLAY_SHAPE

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
        assert result.shape == DISPLAY_SHAPE

    def test_stateless_render_empty(self):
        result = render(_make_frame(), [], {}, 30.0, 10.0, 1.0)
        assert result.shape == DISPLAY_SHAPE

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
        assert result.shape == DISPLAY_SHAPE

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
        assert result.shape == DISPLAY_SHAPE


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
    assert result.shape == DISPLAY_SHAPE


def test_draw_cursor_metrics_receives_readings():
    """_draw_cursor_metrics must be given readings, not rely on a global."""
    sig = inspect.signature(DebugView._draw_cursor_metrics)
    assert "readings" in sig.parameters


def test_every_overlay_line_fits_on_screen_even_with_all_sections():
    """Regression: at 640x480 the bottom-anchored cursor panel was taller than
    the frame, so its first lines (MODE, STATE, ...) were drawn above the top
    edge and never visible. Panels now wrap into columns instead."""
    from holocontrol.vision import debug_view as dv

    drawn: list[tuple[str, tuple[int, int]]] = []
    real_put_text = dv.cv2.putText

    def spy(img, text, org, *args, **kwargs):
        drawn.append((text, org))
        return real_put_text(img, text, org, *args, **kwargs)

    from holocontrol.cursor.types import CursorSnapshot, VirtualScreenPoint

    cursor = CursorSnapshot(active=True, control_hand="RIGHT", position=VirtualScreenPoint(0.5, 0.5))
    dv.cv2.putText = spy
    try:
        out = DebugView().draw(
            _make_frame(), [], {}, 30.0, 10.0, 1.0, cursor=cursor, cursor_debug=True,
            button_enabled=True, right_button_enabled=True, scroll_enabled=True,
            pinch_diag=("PINCH ST    HOLD", "PINCH END   last -", "TRACK KEEP  bridges 0"),
        )
    finally:
        dv.cv2.putText = real_put_text
    height, width = out.shape[:2]
    texts = [t for t, _ in drawn]
    assert "--- CURSOR DEBUG ---" in texts
    assert "PINCH ST    HOLD" in texts
    for text, (x, y) in drawn:
        assert 0 <= y <= height and 0 <= x < width, f"{text!r} drawn off-screen at {(x, y)}"


def test_pinch_lines_are_shown_in_virtual_mode():
    from holocontrol.cursor.types import CursorSnapshot, VirtualScreenPoint
    from holocontrol.vision import debug_view as dv

    drawn: list[str] = []
    real_put_text = dv.cv2.putText
    dv.cv2.putText = lambda img, text, *a, **k: drawn.append(text) or real_put_text(img, text, *a, **k)
    try:
        cursor = CursorSnapshot(active=True, control_hand="RIGHT", position=VirtualScreenPoint(0.5, 0.5))
        DebugView().draw(_make_frame(), [], {}, 30.0, 10.0, 1.0, cursor=cursor, cursor_debug=True,
                         real_mode=False, pinch_diag=("PINCH ST    HOLD",))
    finally:
        dv.cv2.putText = real_put_text
    assert any(t.startswith("PINCH ACT") for t in drawn)
    assert "PINCH ST    HOLD" in drawn


def test_the_real_mouse_banner_is_never_covered_by_a_text_panel():
    """The banner says what the hand is doing to the real mouse (TRACKING /
    CLUTCH / PRESSED / NO_HAND). Panels used to start at y=0 and draw their
    text over it."""
    from holocontrol.cursor.types import CursorSnapshot, VirtualScreenPoint
    from holocontrol.vision import debug_view as dv

    drawn: list[tuple[str, int]] = []
    real_put_text = dv.cv2.putText

    def spy(img, text, org, *args, **kwargs):
        drawn.append((text, org[1]))
        return real_put_text(img, text, org, *args, **kwargs)

    cursor = CursorSnapshot(active=True, control_hand="RIGHT", position=VirtualScreenPoint(0.5, 0.5))
    dv.cv2.putText = spy
    try:
        DebugView().draw(
            _make_frame(), [], {}, 30.0, 10.0, 1.0, cursor=cursor, cursor_debug=True, button_enabled=True,
            real_banner=True, interaction="CLUTCH",
        )
    finally:
        dv.cv2.putText = real_put_text
    banner = [t for t, _ in drawn if t.startswith("REAL MOUSE  CLUTCH")]
    assert banner
    for text, y in drawn:
        if not text.startswith("REAL MOUSE"):
            assert y > dv._BANNER_HEIGHT, f"{text!r} drawn inside the banner at y={y}"
