"""Runs a slow model beside the frame loop, never inside it.

A model run can outlast a camera frame, and the first one may have to download
the model. The frame loop is what releases a held mouse button, so it must not
wait for either. Loading and processing therefore happen on a worker thread,
and no method the loop calls waits for them or raises.

One stall remains: while a model is being built, native code can hold Python's
global lock. For the MediaPipe object detector, measured on 4 cloud CPU cores,
that pauses the loop once per switch-on for 47-72 ms, about two frames. The
depth model would hold it for 0.3 s, so it runs in its own process
(``vision/depth_process.py``).

Nothing queues: a frame offered while the worker is busy is skipped.

``synchronous=True`` is for file sources. They run as fast as they can, so a
thread would skip a different set of frames on every run; processing inline
makes the same clip always give the same result. It does block the loop, so
``run_inline`` rules it out whenever real mouse output is on.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

OFF = "off"
LOADING = "loading"
RUNNING = "running"
FAILED = "failed"


def run_inline(source_kind: str, *, real_output: bool) -> bool:
    """Whether ``synchronous`` is safe: a file source with no real mouse output."""
    return source_kind != "camera" and not real_output


class Processor[ResultT](Protocol):
    """Built, used and closed by the worker alone."""

    def process(self, frame_bgr: np.ndarray | None, t: float) -> ResultT:
        """``None``: time passes but there is no new frame."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class BackgroundView[ResultT]:
    status: str = OFF
    results: tuple[ResultT, ...] = ()
    """New since the previous ``poll``, oldest first."""
    error: str = ""
    process_ms: float = 0.0


class BackgroundRuntime[ResultT]:
    """An on/off switch around one worker."""

    def __init__(
        self,
        label: str,
        factory: Callable[[Callable[[], bool]], Processor[ResultT]],
        *,
        interval: float,
        prepare: Callable[[], None] | None = None,
        synchronous: bool = False,
    ) -> None:
        """``label`` starts every error message. ``prepare`` does the slow part
        of loading (the download), so that a switch turned off meanwhile never
        goes on to build the model. ``factory`` is given a function that says
        whether it has been switched off meanwhile; it may then raise anything.
        ``interval`` is seconds between runs."""
        self._label = label
        self._factory = factory
        self._interval = interval
        self._prepare = prepare or (lambda: None)
        self._synchronous = synchronous
        self._worker: _Worker[ResultT] | None = None
        self._start_error = ""
        self._previous: threading.Thread | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if not enabled:
            self._start_error = ""
        if enabled and self._worker is None and not self._start_error:
            try:
                self._worker = _Worker(
                    self._label, self._prepare, self._factory,
                    interval=self._interval, synchronous=self._synchronous,
                    previous=self._previous,
                )
                self._previous = self._worker.thread
            except Exception as exc:  # e.g. the system is out of threads
                self._start_error = f"{self._label} could not start: {exc}"
                logger.error(self._start_error, exc_info=exc)
        elif not enabled and self._worker is not None:
            # Not joined: a run may still be in progress. The worker closes its
            # own processor when it ends, and its result goes nowhere.
            self._worker.stop()
            self._worker = None

    def submit(self, frame_bgr: np.ndarray | None, t: float) -> None:
        if self._worker is not None:
            self._worker.submit(frame_bgr, t)

    def poll(self) -> BackgroundView[ResultT]:
        if self._start_error:
            return BackgroundView(FAILED, error=self._start_error)
        return self._worker.poll() if self._worker is not None else BackgroundView()

    def close(self) -> None:
        """Stop at program exit; the only place that waits, and briefly."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.stop()
            worker.join(timeout=2.0)


class _Worker[ResultT]:
    """One on-period: one processor, one thread."""

    def __init__(
        self,
        label: str,
        prepare: Callable[[], None],
        factory: Callable[[Callable[[], bool]], Processor[ResultT]],
        *,
        interval: float,
        synchronous: bool,
        previous: threading.Thread | None,
    ) -> None:
        self._previous = previous
        self._label = label
        self._prepare = prepare
        self._factory = factory
        self._interval = interval
        self._synchronous = synchronous
        self._cond = threading.Condition()
        # Everything below is guarded by _cond.
        self._status = LOADING
        self._error = ""
        self._results: list[ResultT] = []
        self._process_ms = 0.0
        self._pending: tuple[np.ndarray | None, float] | None = None
        self._busy = False
        self._stopped = False
        self._last_t: float | None = None
        # Used only by whichever thread does the processing.
        self._processor: Processor[ResultT] | None = None
        self.thread: threading.Thread | None = None
        if synchronous:
            self._load()
        else:
            self.thread = threading.Thread(
                target=self._run, name=f"holocontrol-{label.replace(' ', '-')}", daemon=True
            )
            self.thread.start()

    # -- called by the frame loop ------------------------------------------

    def submit(self, frame_bgr: np.ndarray | None, t: float) -> None:
        try:
            self._offer(frame_bgr, t)
        except Exception as exc:  # e.g. no memory for the copy
            self._fail("stopped", exc)
            return
        if self._synchronous and not self._process_pending():
            self._close_processor()

    def _offer(self, frame_bgr: np.ndarray | None, t: float) -> None:
        with self._cond:
            if self._status != RUNNING or self._stopped:
                return
            if self._busy or self._pending is not None:
                return
            # A negative gap means the source restarted; accept that frame.
            if self._last_t is not None and 0.0 <= t - self._last_t < self._interval - 1e-6:
                return
            self._last_t = t
            # Copied because the overlay may draw on the original meanwhile.
            self._pending = (None if frame_bgr is None else frame_bgr.copy(), t)
            self._cond.notify()

    def poll(self) -> BackgroundView[ResultT]:
        with self._cond:
            results, self._results = tuple(self._results), []
            return BackgroundView(self._status, results, self._error, self._process_ms)

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._pending = None
            self._cond.notify()
        if self._synchronous:
            self._close_processor()

    def join(self, timeout: float) -> None:
        if self.thread is not None:
            self.thread.join(timeout)

    # -- the processing side -----------------------------------------------

    def _run(self) -> None:
        try:
            if not self._load():
                return
            while True:
                with self._cond:
                    while self._pending is None and not self._stopped:
                        self._cond.wait()
                    if self._stopped:
                        return
                if not self._process_pending():
                    return
        finally:
            self._close_processor()

    def _load(self) -> bool:
        try:
            if self._previous is not None:
                # Switched off and on again: the earlier worker may still hold
                # a camera or sensor that this one is about to open.
                self._previous.join(timeout=30.0)
                self._previous = None
            if self._is_stopped():
                return False
            self._prepare()
            if self._is_stopped():
                return False
            self._processor = self._factory(self._is_stopped)
        except Exception as exc:
            if self._is_stopped():
                return False
            self._fail("could not start", exc)
            return False
        with self._cond:
            self._status = RUNNING
        return True

    def _is_stopped(self) -> bool:
        with self._cond:
            return self._stopped

    def _process_pending(self) -> bool:
        """Process one frame; False when that failed."""
        with self._cond:
            if self._pending is None or self._processor is None:
                return True
            frame, t = self._pending
            self._pending = None
            self._busy = True
        try:
            started = time.perf_counter()
            result = self._processor.process(frame, t)
            process_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:
            self._fail("stopped", exc)
            return False
        with self._cond:
            self._busy = False
            self._results.append(result)
            self._process_ms = process_ms
        return True

    def _fail(self, what: str, exc: Exception) -> None:
        message = f"{self._label} {what}: {exc}"
        logger.error(message, exc_info=exc)
        with self._cond:
            self._status = FAILED
            self._error = message
            self._results.clear()
            self._busy = False

    def _close_processor(self) -> None:
        processor, self._processor = self._processor, None
        if processor is not None:
            with contextlib.suppress(Exception):
                processor.close()
