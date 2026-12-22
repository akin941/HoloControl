"""The depth model's own process: answers, errors and endings."""

from __future__ import annotations

import os
import signal
import time

import numpy as np
import pytest

from holocontrol.vision import depth_process
from holocontrol.vision.depth_process import DepthProcess

FRAME = np.full((4, 6, 3), 7, dtype=np.uint8)


class _Model:
    def estimate(self, frame):
        if frame[0, 0, 0] == 1:
            raise ValueError("bad frame")
        if frame[0, 0, 0] == 2:
            os._exit(3)
        return np.full((2, 3), float(os.getpid()))


def _broken():
    raise RuntimeError("no model here")


def test_it_runs_elsewhere_survives_a_bad_frame_and_ends_when_closed():
    model = DepthProcess(_Model)
    depth = model.estimate(FRAME)
    assert depth.shape == (2, 3) and depth[0, 0] != os.getpid()
    with pytest.raises(RuntimeError, match="bad frame"):
        model.estimate(np.full_like(FRAME, 1))
    assert model.estimate(FRAME).shape == (2, 3)
    model.close()
    assert not model._process.is_alive()


def test_a_model_that_cannot_be_built_says_why():
    with pytest.raises(RuntimeError, match="no model here"):
        DepthProcess(_broken)


def test_a_crash_is_an_error_not_a_hang():
    model = DepthProcess(_Model)
    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        model.estimate(np.full_like(FRAME, 2))
    model.close()


def test_a_stuck_child_is_killed_even_while_a_frame_is_being_sent(monkeypatch):
    model = DepthProcess(_Model)
    monkeypatch.setattr(depth_process, "_ESTIMATE_SECONDS", 0.5)
    os.kill(model._process.pid, signal.SIGSTOP)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="ended unexpectedly"):
        model.estimate(np.zeros((2000, 2000, 3), dtype=np.uint8))
    assert time.monotonic() - started < 5
    model.close()
