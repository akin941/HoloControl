"""A camera that freezes in the middle of a drag must not leave the mouse button down."""

from __future__ import annotations

import time

import numpy as np

from holocontrol import config
from holocontrol.app import loop, output_setup, outputs, paths
from holocontrol.vision import sources
from tests.hand_factory import FingerStates, make_hand

FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


def _run(monkeypatch, tmp_path, *, frozen, ends, closed_from=0.4, opens_at=99.0):
    """The camera freezes from ``frozen[0]`` to ``frozen[1]``. What the button was told."""
    # From the first picture on: until then the program may take its time, as on a Mac.
    clock, told = [], []

    def now():
        if not clock:
            clock.append(time.monotonic())
        return time.monotonic() - clock[0]

    class Freezes:
        def __init__(self, *args, **kwargs):
            pass

        def latest(self):
            t = now()
            if frozen[0] < t < frozen[1]:
                t = frozen[0]
            i = int(t * 30)
            return FRAME, clock[0] + i / 30, i

        @property
        def exhausted(self):
            return now() > ends

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class Tracker:
        def detect(self, frame, t_ms):
            closed = closed_from < now() < opens_at
            fingers = FingerStates(True, False, False, False)
            return [make_hand(fingers, thumb_gap=0.04) if closed else make_hand(thumb_gap=0.7)]

        def close(self):
            pass

    class Button(outputs.DryRunButtonOutput):
        def left_down(self, click_state=1):
            told.append(("down", now()))

        def left_up(self, click_state=1):
            told.append(("up", now()))

    monkeypatch.setattr(sources, "CameraSource", Freezes)
    monkeypatch.setattr(loop, "Camera", lambda **kwargs: None)
    monkeypatch.setattr(loop, "HandTracker", Tracker)
    monkeypatch.setattr(output_setup, "DryRunButtonOutput", Button)
    monkeypatch.setattr(paths, "support_dir", lambda: tmp_path)
    loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        real_cursor_dry_run=True, real_left_click=True,
    )
    return told


def test_the_real_button_is_released_although_no_frame_comes(monkeypatch, tmp_path):
    told = _run(monkeypatch, tmp_path, frozen=(1.0, 99.0), ends=2.0)
    assert [what for what, _ in told] == ["down", "up"] and told[0][1] < 1.0
    # Not only when the program ends.
    assert 1.0 < told[1][1] < 1.0 + config.CAMERA_SILENT_SECONDS + 0.4


def test_it_is_released_once_and_not_pressed_again_when_the_pictures_return(monkeypatch, tmp_path):
    told = _run(monkeypatch, tmp_path, frozen=(1.0, 1.8), ends=2.6)
    assert [what for what, _ in told] == ["down", "up"] and told[1][1] < 1.8


def test_after_opening_the_hand_one_can_press_again(monkeypatch, tmp_path):
    told = _run(monkeypatch, tmp_path, frozen=(0.9, 1.5), ends=2.4, closed_from=1.9)
    assert [what for what, _ in told] == ["down", "up"] and told[0][1] > 1.9


def test_at_the_end_the_button_comes_first(monkeypatch, tmp_path):
    """Before anything that takes time: a second Ctrl-C would skip it."""
    order = []
    close = outputs.RealOutput.close
    monkeypatch.setattr(outputs.RealOutput, "close", lambda self: (order.append("button"), close(self))[1])
    before = loop.signal.signal
    monkeypatch.setattr(loop.signal, "signal", lambda *a: (order.append("signal"), before(*a))[1])
    _run(monkeypatch, tmp_path, frozen=(99.0, 99.0), ends=0.3)
    assert order[-3:] == ["button", "signal", "signal"]
