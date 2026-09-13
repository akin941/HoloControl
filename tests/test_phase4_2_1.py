"""Phase 4.2.1 — True macOS DRAG event output.

Verifies that movement while the button is DOWN is routed as a left-button
DRAG (kCGEventLeftMouseDragged), not a cursor warp (which generates no
events).  Tests only exercise pure/dry-run surfaces and source-level
assertions; the real macOS backend is never invoked and the real cursor is
never moved/clicked/dragged during pytest.
"""



from holocontrol.app.outputs import DryRunButtonOutput, DryRunCursorOutput
from holocontrol.platform.macos_cursor import MacOSCursorOutput


def test_macos_movement_backend_signature_supports_dragged():
    import inspect

    sig = inspect.signature(MacOSCursorOutput.move_by)
    params = list(sig.parameters)
    assert "dragged" in params
    assert "dx_points" in params and "dy_points" in params


def test_macos_backend_uses_left_dragged_constant():
    import holocontrol.platform.macos_cursor as mc

    with open(mc.__file__) as f:
        src = f.read()
    assert "kCGEventLeftMouseDragged" in src
    # T19 added right down/up; T20 added scroll (CGEventCreateScrollWheelEvent,
    # not a kCGEvent* constant). Still no right-drag or keyboard.
    assert "kCGEventRightMouseDragged" not in src


def _geom(w=1920.0, h=1080.0):
    from holocontrol.platform import ScreenGeometry

    return ScreenGeometry(0.0, 0.0, w, h)


def test_dry_run_move_up_records_warp_not_drag():
    out = DryRunCursorOutput(_geom())
    out.move_by(10.0, 0.0, dragged=False)
    assert out.moves == [(10.0, 0.0)]
    assert out.drag_events == []


def test_dry_run_move_down_records_drag_target_not_warp():
    out = DryRunCursorOutput(_geom())
    out.move_by(10.0, 5.0, dragged=True)
    assert out.drag_events != []
    assert out.moves == []
    # drag event recorded at the clamped absolute target position.
    x, y = out.drag_events[-1]
    assert (x, y) == (970.0, 545.0)  # center (960,540) + (10,5)


def test_dry_run_zero_drag_delta_records_nothing():
    out = DryRunCursorOutput(_geom())
    out.move_by(0.0, 0.0, dragged=True)
    assert out.drag_events == []
    assert out.moves == []


def test_dry_run_drag_clamps_to_bounds():
    out = DryRunCursorOutput(_geom())
    out.move_by(5000.0, 5000.0, dragged=True)
    x, y = out.drag_events[-1]
    assert (x, y) == (1920.0, 1080.0)


def test_dry_run_button_backend_records_down_up():
    fb = DryRunButtonOutput()
    fb.left_down()      # click_state defaults to 1
    fb.left_up()        # click_state defaults to 1
    assert fb.events == ["LEFT_DOWN(1)", "LEFT_UP(1)"]


def test_dry_run_button_backend_records_click_state_2():
    fb = DryRunButtonOutput()
    fb.left_down(click_state=2)
    fb.left_up(click_state=2)
    assert fb.events == ["LEFT_DOWN(2)", "LEFT_UP(2)"]


def test_macos_backend_has_no_right_or_other_drag():
    """T20's scroll event is not a drag: this only guards against a right or
    third-button drag ever being added (see test_no_right_drag_event_is_
    ever_created / test_scroll.py for the exact scroll event vocabulary)."""
    import holocontrol.platform.macos_cursor as mc

    with open(mc.__file__) as f:
        src = f.read()
    assert "kCGEventRightMouseDragged" not in src
    assert "kCGEventOtherMouseDragged" not in src


def test_negative_drag_delta_preserved_in_dry_run():
    out = DryRunCursorOutput(_geom())
    out.move_by(-10.0, 0.0, dragged=True)
    x, _y = out.drag_events[-1]
    assert x == 950.0  # 960 - 10
