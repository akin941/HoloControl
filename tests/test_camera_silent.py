"""A camera that freezes in the middle of a drag must not leave the mouse button down."""

from __future__ import annotations

import time

import numpy as np

from holocontrol import config
from holocontrol.app import loop, outputs, paths
from holocontrol.vision import sources
from tests.hand_factory import FingerStates, make_hand

FRAME = np.zeros((120, 160, 3), dtype=np.uint8)


def test_the_real_button_is_released_although_no_frame_comes(monkeypatch, tmp_path):
    began, ups = time.monotonic(), []
    froze_at = 1.0

    class Freezes:
        def __init__(self, *args, **kwargs):
            pass

        def latest(self):
            i = int(min(time.monotonic() - began, froze_at) * 30)
            return FRAME, began + i / 30, i

        @property
        def exhausted(self):
            return time.monotonic() - began > froze_at + 1.2

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class Tracker:
        def detect(self, frame, t_ms):
            closed = time.monotonic() - began > 0.4
            fingers = FingerStates(True, False, False, False)
            return [make_hand(fingers, thumb_gap=0.04) if closed else make_hand(thumb_gap=0.7)]

        def close(self):
            pass

    class Button(outputs.DryRunButtonOutput):
        def left_down(self, click_state=1):
            ups.append(("down", time.monotonic() - began))

        def left_up(self, click_state=1):
            ups.append(("up", time.monotonic() - began))

    monkeypatch.setattr(sources, "CameraSource", Freezes)
    monkeypatch.setattr(loop, "Camera", lambda **kwargs: None)
    monkeypatch.setattr(loop, "HandTracker", Tracker)
    monkeypatch.setattr(loop, "DryRunButtonOutput", Button)
    monkeypatch.setattr(paths, "support_dir", lambda: tmp_path)
    loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=True, hud=False,
        real_cursor_dry_run=True, real_left_click=True,
    )
    assert ups[0][0] == "down" and ups[0][1] < froze_at
    released = next(t for what, t in ups if what == "up")
    # Not only when the program ends.
    assert froze_at < released < froze_at + config.CAMERA_SILENT_SECONDS + 0.4
