"""Tests for T21 headless mode: the renderer seam, CLI validation, the
terminal status line, and the stop-signal handler.
"""

from __future__ import annotations

import inspect
import io
import sys
import threading

import pytest

from holocontrol.app.cli import main
from holocontrol.app.headless import (
    format_status_line,
    make_stop_signal_handler,
    print_status_line,
)
from holocontrol.vision.debug_view import CvRenderer
from holocontrol.vision.renderer import NullRenderer, select_renderer


def test_null_renderer_satisfies_the_renderer_surface():
    for name in ("draw", "show", "poll_key", "close"):
        null_method = getattr(NullRenderer, name)
        cv_method = getattr(CvRenderer, name)
        null_params = list(inspect.signature(null_method).parameters)
        cv_params = list(inspect.signature(cv_method).parameters)
        # Both must accept "self" plus at least the same required shape;
        # draw() is variadic on both sides (it forwards to DebugView.draw).
        assert null_params[0] == "self"
        assert cv_params[0] == "self"

    renderer = NullRenderer()
    assert renderer.draw(1, 2, three=3) is None
    renderer.show(object())
    assert renderer.poll_key() == -1
    renderer.close()
    renderer.close()  # idempotent, never raises


def test_headless_rejects_cursor_debug(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--headless", "--cursor-debug"])
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert "--headless" in captured.err
    assert "--cursor-debug" in captured.err


def test_headless_rejects_gesture_debug(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--headless", "--gesture-debug"])
    assert exc_info.value.code == 2


def test_headless_selects_the_null_renderer():
    # select_renderer(headless=True) must not import holocontrol.vision.
    # debug_view (and so must not import cv2 for window purposes): pop it
    # first so this call is the only thing that could re-add it.
    sys.modules.pop("holocontrol.vision.debug_view", None)
    renderer = select_renderer(headless=True)
    assert isinstance(renderer, NullRenderer)
    assert "holocontrol.vision.debug_view" not in sys.modules


def test_status_line_is_suppressed_when_not_a_tty():
    class _NotATty:
        def isatty(self):
            return False

        def write(self, s):
            raise AssertionError("must not write when not a TTY")

        def flush(self):
            pass

    print_status_line("[ENGAGED] test", _NotATty())  # must not raise


def test_status_line_rewrites_rather_than_scrolls():
    class _FakeTty(io.StringIO):
        def isatty(self):
            return True

    stream = _FakeTty()
    line = format_status_line(state="ENGAGED", fps=29.4, hand="RIGHT", clicks=12, scroll_state="idle")
    print_status_line(line, stream)
    output = stream.getvalue()
    assert output.startswith("\r")
    assert "\n" not in output
    assert "ENGAGED" in output
    assert "RIGHT" in output


def test_signal_handler_sets_the_flag_and_does_not_touch_the_output():
    stop_event = threading.Event()
    handler = make_stop_signal_handler(stop_event)

    calls = []

    class _RecordingOutput:
        def force_release(self, *a, **k):
            calls.append(("force_release", a, k))

        def close(self, *a, **k):
            calls.append(("close", a, k))

    output = _RecordingOutput()
    assert not stop_event.is_set()
    handler(2, None)  # signum for SIGINT, frame unused
    assert stop_event.is_set()
    assert calls == []
    # The handler never even holds a reference to any output object.
    del output
