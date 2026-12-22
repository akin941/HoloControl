"""The depth model in a process of its own.

Building the ONNX session holds Python's global lock for about 0.3 s (measured
on 4 cloud CPU cores). In the main process that would freeze the frame loop,
which is what releases a held mouse button, so a thread is not enough here.

Frames travel over an anonymous pipe, in memory only. The process ends when it
is closed, when this one exits, or when the pipe breaks.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import signal
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any, Protocol

import numpy as np

_START_SECONDS = 60.0
_ESTIMATE_SECONDS = 20.0


class _Estimator(Protocol):
    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray: ...


def _default_estimator() -> _Estimator:
    from holocontrol.vision.depth_estimator import DepthEstimator

    return DepthEstimator()


def _serve(connection: Connection, factory: Callable[[], _Estimator]) -> None:
    """The child: build once, then answer frames until told to stop."""
    # Ctrl-C reaches the whole process group; the parent decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with contextlib.suppress(EOFError, OSError):
        try:
            estimator = factory()
        except Exception as exc:
            connection.send(("error", str(exc)))
            return
        connection.send(("ready", None))
        while (frame := connection.recv()) is not None:
            try:
                connection.send(("depth", estimator.estimate(frame)))
            except Exception as exc:
                connection.send(("error", str(exc)))


class DepthProcess:
    """Same interface as ``DepthEstimator``. Used by one thread at a time."""

    def __init__(self, factory: Callable[[], _Estimator] = _default_estimator) -> None:
        """``factory`` must be importable: the child process imports it."""
        context = multiprocessing.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(child, factory), name="holocontrol-depth", daemon=True
        )
        self._process.start()
        child.close()
        try:
            self._receive(_START_SECONDS)
        except Exception:
            self.close()
            raise

    def _exchange(self, frame_bgr: np.ndarray) -> Any:
        # Sending has no time limit of its own, so a stuck child is killed; the
        # broken pipe then ends whichever call was waiting.
        watchdog = threading.Timer(_ESTIMATE_SECONDS, self._process.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            self._connection.send(frame_bgr)
            return self._receive(_ESTIMATE_SECONDS + 5.0)
        except OSError as exc:
            raise RuntimeError("the depth process ended unexpectedly") from exc
        finally:
            watchdog.cancel()

    def _receive(self, seconds: float) -> Any:
        try:
            if not self._connection.poll(seconds):
                raise RuntimeError(f"the depth process did not answer within {seconds:.0f} s")
            kind, value = self._connection.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError("the depth process ended unexpectedly") from exc
        if kind == "error":
            raise RuntimeError(value)
        return value

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        return np.asarray(self._exchange(frame_bgr))

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._connection.send(None)
        self._process.join(timeout=1.0)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        self._connection.close()
