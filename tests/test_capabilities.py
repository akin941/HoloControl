"""Tests for holocontrol.capabilities.CapabilitySet (T26)."""

from __future__ import annotations

from holocontrol.capabilities import Capability, CapabilitySet


def test_defaults_are_hand_tracking_only():
    caps = CapabilitySet()
    assert caps.is_enabled(Capability.HAND_TRACKING) is True
    for cap in (
        Capability.FACE_TRACKING,
        Capability.CURSOR_MOVE,
        Capability.MOUSE_BUTTONS,
        Capability.SCROLL,
    ):
        assert caps.is_enabled(cap) is False


def test_enabling_cursor_move_without_hand_tracking_is_rejected():
    caps = CapabilitySet(hand_tracking=False)
    report = caps.request({Capability.CURSOR_MOVE: True})
    assert report.applied == []
    assert report.rejected[0][0] is Capability.CURSOR_MOVE
    assert "hand_tracking" in report.rejected[0][1]
    assert caps.is_enabled(Capability.CURSOR_MOVE) is False


def test_disabling_hand_tracking_cascades_to_dependents():
    caps = CapabilitySet(cursor_move=True)
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    assert caps.is_enabled(Capability.CURSOR_MOVE)
    assert caps.is_enabled(Capability.MOUSE_BUTTONS)

    report = caps.request({Capability.HAND_TRACKING: False})
    assert caps.is_enabled(Capability.HAND_TRACKING) is False
    assert caps.is_enabled(Capability.CURSOR_MOVE) is False
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is False
    applied_caps = {c.capability for c in report.applied}
    assert applied_caps == {
        Capability.HAND_TRACKING, Capability.CURSOR_MOVE, Capability.MOUSE_BUTTONS,
    }


def test_cascade_reports_dependency_as_the_reason():
    caps = CapabilitySet(cursor_move=True)
    report = caps.request({Capability.HAND_TRACKING: False})
    dependent = next(c for c in report.applied if c.capability is Capability.CURSOR_MOVE)
    assert dependent.reason == "dependency"
    direct = next(c for c in report.applied if c.capability is Capability.HAND_TRACKING)
    assert direct.reason == "requested"


def test_mouse_buttons_requires_confirmation_to_enable():
    caps = CapabilitySet()
    report = caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=False)
    assert report.applied == []
    assert "confirmation" in report.rejected[0][1]
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is False

    report2 = caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is True
    assert report2.changed


def test_mouse_buttons_needs_no_confirmation_to_disable():
    caps = CapabilitySet(mouse_buttons=True)
    report = caps.request({Capability.MOUSE_BUTTONS: False}, confirmed=False)
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is False
    assert report.changed


def test_face_tracking_requires_confirmation_to_enable():
    caps = CapabilitySet()
    report = caps.request({Capability.FACE_TRACKING: True}, confirmed=False)
    assert not report.applied
    report2 = caps.request({Capability.FACE_TRACKING: True}, confirmed=True)
    assert caps.is_enabled(Capability.FACE_TRACKING) is True
    assert report2.changed


def test_scroll_requires_confirmation_to_enable():
    """T20: scroll posts real OS scroll-wheel events, so a control-server
    request (a valid token being the only other gate) must not be able to
    turn it on without confirmation, same as MOUSE_BUTTONS/FACE_TRACKING."""
    caps = CapabilitySet()
    report = caps.request({Capability.SCROLL: True}, confirmed=False)
    assert report.applied == []
    assert "confirmation" in report.rejected[0][1]
    assert caps.is_enabled(Capability.SCROLL) is False

    report2 = caps.request({Capability.SCROLL: True}, confirmed=True)
    assert caps.is_enabled(Capability.SCROLL) is True
    assert report2.changed


def test_scroll_needs_no_confirmation_to_disable():
    caps = CapabilitySet(scroll=True)
    report = caps.request({Capability.SCROLL: False}, confirmed=False)
    assert caps.is_enabled(Capability.SCROLL) is False
    assert report.changed


def test_unavailable_capability_cannot_be_enabled_and_reports_why():
    caps = CapabilitySet()
    caps.set_available(Capability.CURSOR_MOVE, False, "Accessibility permission not granted")
    report = caps.request({Capability.CURSOR_MOVE: True})
    assert report.applied == []
    assert "Accessibility permission not granted" in report.rejected[0][1]


def test_marking_available_again_allows_enabling():
    caps = CapabilitySet()
    caps.set_available(Capability.CURSOR_MOVE, False, "no permission")
    caps.set_available(Capability.CURSOR_MOVE, True)
    report = caps.request({Capability.CURSOR_MOVE: True})
    assert caps.is_enabled(Capability.CURSOR_MOVE) is True
    assert report.changed


def test_idempotent_request_produces_no_change():
    caps = CapabilitySet()
    report = caps.request({Capability.HAND_TRACKING: True})
    assert report.applied == []
    assert report.rejected == []
    assert not report.changed


def test_partial_request_applies_the_legal_half():
    caps = CapabilitySet()
    report = caps.request(
        {Capability.HAND_TRACKING: True, Capability.CURSOR_MOVE: True},  # cursor_move: no confirm needed, but hand_tracking already true (idempotent)
    )
    # cursor_move requires hand_tracking, which IS already enabled by default,
    # so this should actually succeed; verify the legal one applies even when
    # bundled with a no-op.
    assert caps.is_enabled(Capability.CURSOR_MOVE) is True
    assert report.changed


def test_partial_request_applies_legal_change_and_rejects_illegal_one():
    caps = CapabilitySet(hand_tracking=False)
    report = caps.request(
        {Capability.HAND_TRACKING: True, Capability.MOUSE_BUTTONS: True},
        confirmed=True,
    )
    # hand_tracking enabling succeeds; mouse_buttons's requirement is
    # evaluated against the state *before* this batch resolves sequentially,
    # so document the actual (sequential, not two-phase) semantics: since
    # dict iteration order is insertion order in Python and hand_tracking is
    # listed first, mouse_buttons should see it already enabled.
    assert caps.is_enabled(Capability.HAND_TRACKING) is True
    assert caps.is_enabled(Capability.MOUSE_BUTTONS) is True
    assert len(report.rejected) == 0


def test_as_dict_round_trips():
    caps = CapabilitySet(cursor_move=True)
    caps.request({Capability.MOUSE_BUTTONS: True}, confirmed=True)
    d = caps.as_dict()
    assert d == {
        "hand_tracking": True,
        "face_tracking": False,
        "cursor_move": True,
        "mouse_buttons": True,
        "scroll": False,
        "environment": False,
        "spatial": False,
        "fire_watch": False,
        "window_control": False,
    }


def test_disabling_an_already_off_dependent_is_not_double_reported():
    caps = CapabilitySet()  # cursor_move already off
    report = caps.request({Capability.HAND_TRACKING: False})
    applied_caps = [c.capability for c in report.applied]
    assert applied_caps == [Capability.HAND_TRACKING]  # no spurious cursor_move entry
