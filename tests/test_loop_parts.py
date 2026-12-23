"""The parts the live loop is made of."""

from __future__ import annotations

import logging

import pytest

from holocontrol.app import output_setup
from holocontrol.app.button_panel import ButtonPanel
from holocontrol.app.control_link import open_control_link
from holocontrol.app.face_switch import FaceSwitch
from holocontrol.app.output_setup import OutputWishes, build_outputs
from holocontrol.app.outputs import DryRunButtonOutput
from holocontrol.app.session import Session
from holocontrol.capabilities import Capability, CapabilitySet
from holocontrol.platform import ScreenGeometry, macos_cursor
from holocontrol.synthetic import make_hand_3d
from holocontrol.virtual_owner import PROFILE

SCREEN = ScreenGeometry(0.0, 0.0, 1440.0, 900.0)


@pytest.fixture
def no_backend(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("a dry run must not build the real one")

    monkeypatch.setattr(macos_cursor, "read_screen_geometry", lambda: SCREEN)
    for name in ("create_output", "MacOSLeftButtonOutput", "MacOSRightButtonOutput", "MacOSScrollOutput"):
        monkeypatch.setattr(macos_cursor, name, forbidden)


def test_nothing_is_built_that_was_not_asked_for(no_backend):
    built = build_outputs(OutputWishes(left_button=True, scroll=True), CapabilitySet())
    assert (built.driver, built.cursor, built.geometry, built.drag_gate) == (None,) * 4
    assert not built.left_button_works and built.real._real_button is None
    assert built.real._real_scroll is None


def test_a_dry_run_builds_no_real_backend(no_backend):
    wishes = OutputWishes(cursor=True, dry_run=True, left_button=True, right_button=True, scroll=True)
    built = build_outputs(wishes, CapabilitySet())
    assert built.driver is not None and built.cursor is None and built.geometry == SCREEN
    assert built.left_button_works and isinstance(built.real._real_button, DryRunButtonOutput)


def test_what_cannot_be_had_is_left_out_and_the_rest_goes_on(monkeypatch, capsys):
    def broken(dry_run):
        raise RuntimeError("no permission")

    monkeypatch.setattr(macos_cursor, "read_screen_geometry", lambda: SCREEN)
    monkeypatch.setattr(output_setup, "_left_button", broken)
    built = build_outputs(OutputWishes(dry_run=True, left_button=True, right_button=True), CapabilitySet())
    assert not built.left_button_works and built.real._real_button is None
    assert built.real._real_right_button is not None and built.driver is not None
    assert "real button unavailable, button output DISABLED: no permission" in capsys.readouterr().err


def test_the_panel_counts_what_happened():
    session, panel = Session(profile=PROFILE, button_enabled=True), ButtonPanel(left=True, right=False, dry_run=True)
    shapes = ["open_pinch"] * 10 + ["pinch"] * 6 + ["open_pinch"] * 8
    seen = []
    for i, shape in enumerate(shapes):
        t = i / 30.0
        sf = session.step([make_hand_3d(shape)], t, 1 / 30.0, i, cursor_position=(5.0, 5.0))
        panel.update(sf, session, t, t, gate_engaged=False, suppressed=0)
        seen.append(panel.overlay()["button_last_event"])
        assert panel.for_trace()["state"] == sf.button_state
    assert panel.presses == 1
    assert list(dict.fromkeys(seen)) == ["NONE", "WOULD_DOWN", "WOULD_UP"]
    assert panel.overlay()["button_up_count"] == 1 and "right_button_state" in panel.overlay()


def test_no_control_page_is_no_reason_to_stop(monkeypatch, capsys):
    import holocontrol.server

    def broken(**kwargs):
        raise OSError("no sockets today")

    before = list(logging.getLogger().handlers)
    monkeypatch.setattr(holocontrol.server, "create_server", broken)
    assert open_control_link(0, None) is None
    assert "no sockets today" in capsys.readouterr().err
    assert logging.getLogger().handlers == before


def test_a_face_model_that_does_not_load_turns_its_switch_off(monkeypatch, capsys):
    from holocontrol.vision import face_tracker

    def broken(**kwargs):
        raise RuntimeError("no model")

    monkeypatch.setattr(face_tracker, "FaceTracker", broken)
    capabilities = CapabilitySet()
    face = FaceSwitch(capabilities, often=False)
    face.follow()
    assert not face.active and capsys.readouterr().err == ""
    capabilities.request({Capability.FACE_TRACKING: True}, confirmed=True)
    face.follow()
    assert not face.active and not capabilities.is_enabled(Capability.FACE_TRACKING)
    assert "no model" in capsys.readouterr().err and face.look(None, 0) is None  # type: ignore[arg-type]
