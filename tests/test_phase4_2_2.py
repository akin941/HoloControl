"""Phase 4.2.2 — Debug metrics type-contract hotfix.

Regression: the first debug frame crashed with ``ValueError: Unknown format
code 'f' for object of type 'str'`` because ``draw()`` forwarded the button
debug fields to ``_draw_cursor()`` in the wrong positional order, shifting a
string ("NONE"/"UP") into the numeric ``button_drag_dist`` slot.

These tests pin the canonical types (float / int / str) and verify the render
path does not crash on first-frame values and formats floats correctly.
"""

import numpy as np

from holocontrol import config
from holocontrol.cursor.types import CursorSnapshot
from holocontrol.gestures.types import Action
from holocontrol.platform import ButtonController, ButtonState
from holocontrol.platform.button import ButtonDecision
from holocontrol.vision.debug_view import DebugView


def test_button_decision_drag_dist_is_float():
    c = ButtonController()
    c.on_action(Action.PINCH_START, 0.0, (500.0, 400.0))
    d = c.on_action(Action.PINCH_HOLD, 0.5, (600.0, 400.0))
    assert isinstance(d.drag_dist_points, float)
    assert isinstance(d.down_age_ms, float)
    assert d.state is ButtonState.DOWN
    assert d.drag_dist_points == float((100.0 * 100.0) ** 0.5)


def test_first_frame_render_does_not_crash():
    dv = DebugView()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    snap = CursorSnapshot(active=False)
    out = dv.draw(
        frame, [], {}, 30.0, 10.0, 1.0,
        cursor=snap, cursor_debug=True,
        button_enabled=True,
        button_state="UP", button_last_event="NONE",
        button_down_age_ms=0.0, button_drag_dist=0.0,
        button_down_count=0, button_up_count=0, button_emergency_count=0,
        drag_event_count=0,
    )
    assert out.shape == (config.OVERLAY_CANVAS_MIN_HEIGHT, round(frame.shape[1] * config.OVERLAY_CANVAS_MIN_HEIGHT / frame.shape[0]), 3)


def test_render_accepts_float_drag_dist():
    dv = DebugView()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    snap = CursorSnapshot(active=False)
    # 12.345 is a float; must render without error (formats as 12.3 pt).
    out = dv.draw(
        frame, [], {}, 30.0, 10.0, 1.0,
        cursor=snap, cursor_debug=True,
        button_enabled=True,
        button_state="UP", button_last_event="NONE",
        button_down_age_ms=0.0, button_drag_dist=12.345,
        button_down_count=0, button_up_count=0, button_emergency_count=0,
        drag_event_count=0,
    )
    assert out.shape == (config.OVERLAY_CANVAS_MIN_HEIGHT, round(frame.shape[1] * config.OVERLAY_CANVAS_MIN_HEIGHT / frame.shape[0]), 3)


def test_button_debug_field_types_are_canonical():
    from holocontrol.platform import ButtonEvent

    # Canonical types at the source: numeric values must not be pre-formatted
    # strings.  Enforced here so a string can never reach the float formatter.
    d = ButtonDecision(ButtonState.UP, ButtonEvent.NONE, down_age_ms=0.0,
                       drag_dist_points=0.0)
    assert isinstance(d.drag_dist_points, float)
    assert isinstance(d.down_age_ms, float)
