"""Finds and tracks people, animals and vehicles beside the frame loop."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from holocontrol import config
from holocontrol.app.background import LOADING, OFF, RUNNING, BackgroundRuntime
from holocontrol.environment import (
    ENTERED,
    Detection,
    EnvironmentEvent,
    EnvironmentSnapshot,
    EnvironmentTracker,
)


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
    view: EnvironmentView,
    recent: Iterable[EnvironmentEvent],
    t: float,
    *,
    error: str = "",
    distances: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """The control page's data. No boxes: the page has no use for positions.

    ``error`` is why it last switched itself off, kept after the view is gone.
    ``distances`` are metres by object number, where known.
    """
    return {
        "status": view.status,
        "error": view.error or error,
        "detect_ms": round(view.detect_ms, 1),
        "counts": view.snapshot.counts,
        "objects": [
            {
                "id": o.id,
                "label": o.label,
                "group": o.group,
                "score": round(o.score, 2),
                "seconds": round(o.age_seconds, 1),
                "distance": round(distances[o.id], 1) if distances and o.id in distances else None,
            }
            for o in view.snapshot.objects
        ],
        "events": [
            {"text": describe_event(e), "seconds_ago": round(max(0.0, t - e.t), 1)}
            for e in recent
        ],
    }


def _fetch_default_model() -> None:
    from holocontrol.vision import model_store

    model_store.ensure_model(model_store.OBJECT_DETECTOR)


def _load_default_detector() -> Detector:
    from holocontrol.vision.object_detector import ObjectDetector

    return ObjectDetector()


class _TrackedDetector:
    """A detector and its tracker, for one on-period."""

    def __init__(self, detector: Detector) -> None:
        self._detector = detector
        self._tracker = EnvironmentTracker()

    def process(
        self, frame_bgr: np.ndarray | None, t: float
    ) -> tuple[EnvironmentSnapshot, list[EnvironmentEvent]]:
        assert frame_bgr is not None, "environment perception always submits a frame"
        return self._tracker.update(self._detector.detect(frame_bgr), t)

    def close(self) -> None:
        self._detector.close()


class EnvironmentRuntime:
    """The frame loop's only contact with environment perception.

    See ``background`` for the threading rules.
    """

    def __init__(
        self,
        detector_factory: Callable[[], Detector] | None = None,
        *,
        prepare: Callable[[], None] | None = None,
        synchronous: bool = False,
    ) -> None:
        if detector_factory is None:
            detector_factory = _load_default_detector
            prepare = prepare or _fetch_default_model
        factory = detector_factory
        self._background = BackgroundRuntime(
            "environment perception",
            lambda cancelled: _TrackedDetector(factory()),
            interval=config.ENVIRONMENT_DETECT_INTERVAL_SECONDS,
            prepare=prepare,
            synchronous=synchronous,
        )
        self._snapshot = EnvironmentSnapshot()

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if not enabled:
            self._snapshot = EnvironmentSnapshot()
        self._background.set_enabled(enabled)

    def submit(self, frame_bgr: np.ndarray, t: float) -> None:
        self._background.submit(frame_bgr, t)

    def poll(self) -> EnvironmentView:
        view = self._background.poll()
        events: list[EnvironmentEvent] = []
        for self._snapshot, new in view.results:
            events.extend(new)
        if view.status != RUNNING:
            self._snapshot = EnvironmentSnapshot()
        return EnvironmentView(
            view.status, self._snapshot, tuple(events), view.error, view.process_ms
        )

    def close(self) -> None:
        self._background.close()
