"""Watches for fire and smoke beside the frame loop. See ``background``."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from holocontrol import config
from holocontrol.app.background import LOADING, OFF, RUNNING, BackgroundRuntime
from holocontrol.fire import UNKNOWN, WARNING, FireEvent, FireLook, FireState, FireWatch


class Classifier(Protocol):
    def look(self, frame_bgr: np.ndarray) -> FireLook: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class FireView:
    """What the loop sees on one frame."""

    status: str = OFF
    states: tuple[FireState, ...] = ()
    events: tuple[FireEvent, ...] = ()
    """New since the previous ``poll``."""
    error: str = ""
    look_ms: float = 0.0

    @property
    def active(self) -> bool:
        return self.status in (LOADING, RUNNING)

    @property
    def looking(self) -> bool:
        """Whether there was a look recently: not while loading or stuck."""
        return any(s.state != UNKNOWN for s in self.states)

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(s.kind for s in self.states if s.state == WARNING)


def describe_fire_event(event: FireEvent) -> str:
    return f"POSSIBLE {event.kind.upper()}" if event.warning else f"no more signs of {event.kind}"


def describe_fire_state(state: FireState) -> str:
    text = f"{state.kind} {state.state}"
    return f"{text} for {state.seconds:.0f} s" if state.state == WARNING else text


def fire_telemetry(
    view: FireView, recent: Iterable[FireEvent], t: float, *, error: str = ""
) -> dict[str, Any]:
    return {
        "status": view.status,
        "error": view.error or error,
        "look_ms": round(view.look_ms, 1),
        "states": [
            {"kind": s.kind, "state": s.state, "score": round(s.score, 2),
             "seconds": round(s.seconds, 1)}
            for s in view.states
        ],
        "events": [
            {"text": describe_fire_event(e), "seconds_ago": round(max(0.0, t - e.t), 1)}
            for e in recent
        ],
    }


def _fetch_default_model() -> None:
    from holocontrol.vision import model_store

    model_store.ensure_model(model_store.IMAGE_EMBEDDER)


def _load_default_classifier() -> Classifier:
    from holocontrol.vision.fire_classifier import FireClassifier

    return FireClassifier()


class _Looker:
    def __init__(self, classifier: Classifier) -> None:
        self._classifier = classifier

    def process(self, frame_bgr: np.ndarray | None, t: float) -> tuple[FireLook, float]:
        assert frame_bgr is not None, "the fire watch always submits a frame"
        return self._classifier.look(frame_bgr), t

    def close(self) -> None:
        self._classifier.close()


class FireRuntime:
    """The frame loop's only contact with the fire watch."""

    def __init__(
        self, classifier_factory: Callable[[], Classifier] | None = None, *, synchronous: bool = False
    ) -> None:
        fetch = _fetch_default_model if classifier_factory is None else None
        factory = classifier_factory or _load_default_classifier
        self._background: BackgroundRuntime[tuple[FireLook, float]] = BackgroundRuntime(
            "fire watch",
            lambda cancelled: _Looker(factory()),
            interval=config.FIRE_LOOK_INTERVAL_SECONDS,
            prepare=fetch,
            synchronous=synchronous,
        )
        self._watch = FireWatch()

    def set_enabled(self, enabled: bool) -> None:
        """Start or stop. Safe to call on every frame with the wanted state."""
        if not enabled:
            self._watch = FireWatch()
        self._background.set_enabled(enabled)

    def submit(self, frame_bgr: np.ndarray, t: float) -> None:
        self._background.submit(frame_bgr, t)

    def poll(self, t: float) -> FireView:
        view = self._background.poll()
        if view.status not in (LOADING, RUNNING):
            self._watch = FireWatch()
            return FireView(view.status, error=view.error)
        events: list[FireEvent] = []
        for look, looked_at in view.results:
            events += self._watch.update(look, looked_at)
        return FireView(
            view.status, self._watch.states(t), tuple(events), "", view.process_ms
        )

    def close(self) -> None:
        self._background.close()
