"""Runs environment detection beside the frame loop, never inside it.

One detection takes longer than a camera frame, and the first one may have to
download the model. The frame loop is what releases a held mouse button, so it
must not wait for either. Loading and detecting therefore happen on a worker
thread, and every method the loop calls returns at once.

Nothing queues: a frame offered while the detector is busy is skipped.

``synchronous=True`` is for file sources. They run as fast as they can, so a
thread would skip a different set of frames on every run; detecting inline
makes the same clip always give the same result, and nobody is holding a real
mouse button meanwhile.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from holocontrol import config
from holocontrol.environment import (
    ENTERED,
    Detection,
    EnvironmentEvent,
    EnvironmentSnapshot,
    EnvironmentTracker,
)

logger = logging.getLogger(__name__)

OFF = "off"
LOADING = "loading"
RUNNING = "running"
FAILED = "failed"


class Detector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class EnvironmentView:
    """What the loop sees on one frame."""

    status: str = OFF
    snapshot: EnvironmentSnapshot = field(default_factory=EnvironmentSnapshot)
    events: tuple[EnvironmentEvent, ...] = ()
    """New since the previous ``poll``."""
    error: str = ""
    detect_ms: float = 0.0

    @property
    def active(self) -> bool:
        """True while a model is loaded or being loaded."""
        return self.status in (LOADING, RUNNING)


def describe_event(event: EnvironmentEvent) -> str:
    """One line for the log, the overlay and the page."""
    text = f"{event.label} #{event.id} {event.kind}"
    return text if event.kind == ENTERED else f"{text} after {event.duration_seconds:.0f} s"


def environment_telemetry(
    view: EnvironmentView, recent: Iterable[EnvironmentEvent], t: float
) -> dict[str, Any]:
    """The control page's data. No boxes: the page has no use for positions."""
    return {
        "status": view.status,
        "error": view.error,
        "detect_ms": round(view.detect_ms, 1),
        "counts": view.snapshot.counts,
        "objects": [
            {
                "id": o.id,
                "label": o.label,
                "group": o.group,
                "score": round(o.score, 2),
                "seconds": round(o.age_seconds, 1),
            }
            for o in view.snapshot.objects
        ],
        "events": [
            {"text": describe_event(e), "seconds_ago": round(max(0.0, t - e.t), 1)}
            for e in recent
        ],
    }


def _load_default_detector() -> Detector:
    from holocontrol.vision.object_detector import ObjectDetector

    return ObjectDetector()


class EnvironmentRuntime:
    """The frame loop's only contact with environment perception."""

    def __init__(
        self,
        detector_factory: Callable[[], Detector] | None = None,
        *,
        synchronous: bool = False,
    ) -> None:
        self._factory = detector_factory or _load_default_detector
        self._synchronous = synchronous
        self._worker: _Worker | None = None

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if enabled and self._worker is None:
            self._worker = _Worker(self._factory, synchronous=self._synchronous)
        elif not enabled and self._worker is not None:
            # Not joined: a detection may still be running. The worker closes
            # its own detector when it ends, and its result goes nowhere.
            self._worker.stop()
            self._worker = None

    def submit(self, frame_bgr: np.ndarray, t: float) -> None:
        if self._worker is not None:
            self._worker.submit(frame_bgr, t)

    def poll(self) -> EnvironmentView:
        return self._worker.poll() if self._worker is not None else EnvironmentView()

    def close(self) -> None:
        """Stop at program exit; the only place that waits, and briefly."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.stop()
            worker.join(timeout=2.0)


class _Worker:
    """One on-period: one detector, one tracker, one thread."""

    def __init__(self, factory: Callable[[], Detector], *, synchronous: bool) -> None:
        self._factory = factory
        self._synchronous = synchronous
        self._cond = threading.Condition()
        # Everything below is guarded by _cond.
        self._status = LOADING
        self._error = ""
        self._snapshot = EnvironmentSnapshot()
        self._events: list[EnvironmentEvent] = []
        self._detect_ms = 0.0
        self._pending: tuple[np.ndarray, float] | None = None
        self._busy = False
        self._stopped = False
        self._last_t: float | None = None
        # Used only by whichever thread runs detection.
        self._detector: Detector | None = None
        self._tracker = EnvironmentTracker()
        self._thread: threading.Thread | None = None
        if synchronous:
            self._load()
        else:
            self._thread = threading.Thread(
                target=self._run, name="holocontrol-environment", daemon=True
            )
            self._thread.start()

    # -- called by the frame loop ------------------------------------------

    def submit(self, frame_bgr: np.ndarray, t: float) -> None:
        with self._cond:
            if self._status != RUNNING or self._stopped:
                return
            if self._busy or self._pending is not None:
                return
            # A negative gap means the source restarted; accept that frame.
            if (
                self._last_t is not None
                and 0.0 <= t - self._last_t < config.ENVIRONMENT_DETECT_INTERVAL_SECONDS - 1e-6
            ):
                return
            self._last_t = t
            # Copied because the overlay may draw on the original meanwhile.
            self._pending = (frame_bgr.copy(), t)
            self._cond.notify()
        if self._synchronous and not self._detect_pending():
            self._close_detector()

    def poll(self) -> EnvironmentView:
        with self._cond:
            events, self._events = tuple(self._events), []
            return EnvironmentView(
                self._status, self._snapshot, events, self._error, self._detect_ms
            )

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._pending = None
            self._cond.notify()
        if self._synchronous:
            self._close_detector()

    def join(self, timeout: float) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- the detection side ------------------------------------------------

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
                if not self._detect_pending():
                    return
        finally:
            self._close_detector()

    def _load(self) -> bool:
        try:
            self._detector = self._factory()
        except Exception as exc:
            self._fail("could not start", exc)
            return False
        with self._cond:
            self._status = RUNNING
        return True

    def _detect_pending(self) -> bool:
        """Run one detection; False when the detector failed."""
        with self._cond:
            if self._pending is None or self._detector is None:
                return True
            frame, t = self._pending
            self._pending = None
            self._busy = True
        try:
            started = time.perf_counter()
            detections = self._detector.detect(frame)
            detect_ms = (time.perf_counter() - started) * 1000.0
            snapshot, events = self._tracker.update(detections, t)
        except Exception as exc:
            self._fail("stopped", exc)
            return False
        with self._cond:
            self._busy = False
            self._snapshot = snapshot
            self._events.extend(events)
            self._detect_ms = detect_ms
        return True

    def _fail(self, what: str, exc: Exception) -> None:
        logger.error("environment perception %s", what, exc_info=exc)
        with self._cond:
            self._status = FAILED
            self._error = f"environment perception {what}: {exc}"
            self._snapshot = EnvironmentSnapshot()
            self._busy = False

    def _close_detector(self) -> None:
        detector, self._detector = self._detector, None
        if detector is not None:
            with contextlib.suppress(Exception):
                detector.close()
