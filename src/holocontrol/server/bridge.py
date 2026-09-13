"""Thread-safe hand-off between the control server and the frame loop.

The server thread only ever writes *intent* and reads *published state*.
Applying a capability change happens on the frame-loop thread, on its own
schedule: a CGEvent posted from a random HTTP thread would race the
pipeline that is holding the mouse button, and CapabilitySet itself is not
thread-safe (a concurrent read during a multi-key cascade update could see
an inconsistent combination, e.g. cursor_move still true after
hand_tracking just went false).

Every method takes a lock and returns a copy, never a live reference.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

#: A preview nobody has fetched in this long auto-disables, so a forgotten
#: browser tab does not keep the camera encoding and publishing frames
#: indefinitely.  Enforced lazily in preview_enabled() rather than by a
#: background timer: the loop already calls it once per frame.
PREVIEW_IDLE_SECONDS = 120.0


@dataclass(frozen=True)
class PendingRequest:
    id: str
    changes: dict[str, bool]
    confirmed: bool
    by: str


class ControlBridge:
    def __init__(self, *, max_results: int = 200) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {}
        self._calibration: dict[str, Any] = {}
        self._telemetry: dict[str, Any] = {}
        self._preview: bytes | None = None
        self._preview_enabled = False
        self._preview_last_read: float = 0.0
        self._queue: list[PendingRequest] = []
        self._results: dict[str, dict[str, Any]] = {}
        self._result_order: list[str] = []
        self._max_results = max_results
        self._next_id = 1

    # -- written by the frame loop, read by the server -------------------

    def publish_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state = dict(state)

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def publish_calibration(self, snapshot: dict[str, Any]) -> None:
        """Static-ish snapshot of what the loaded profile has calibrated.

        Published once at startup (the profile never changes at runtime),
        kept separate from ``state()`` (capabilities) so the page's
        "every key is a capability toggle" rendering of ``/api/state``
        never has to special-case a non-capability key.
        """
        with self._lock:
            self._calibration = dict(snapshot)

    def calibration(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._calibration)

    def publish_telemetry(self, snapshot: dict[str, Any]) -> None:
        with self._lock:
            self._telemetry = dict(snapshot)

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._telemetry)

    def publish_preview(self, jpeg: bytes | None) -> None:
        with self._lock:
            self._preview = jpeg

    def preview(self) -> bytes | None:
        """Read the latest preview frame.  Marks it as just-fetched, which
        is what keeps ``preview_enabled()`` from timing out while a page is
        actually polling for frames."""
        with self._lock:
            self._preview_last_read = time.monotonic()
            return self._preview

    def set_preview_enabled(self, enabled: bool) -> None:
        """Toggle preview encoding.  Safe to call from the HTTP thread: it
        only flips a flag the loop reads, and starts (or stops) no camera
        work itself."""
        with self._lock:
            self._preview_enabled = bool(enabled)
            if enabled:
                self._preview_last_read = time.monotonic()
            else:
                self._preview = None

    def preview_enabled(self) -> bool:
        """Called once per frame by the loop.  Auto-disables and returns
        False once nothing has fetched a frame for PREVIEW_IDLE_SECONDS."""
        with self._lock:
            if not self._preview_enabled:
                return False
            if time.monotonic() - self._preview_last_read > PREVIEW_IDLE_SECONDS:
                self._preview_enabled = False
                self._preview = None
                return False
            return True

    # -- written by the server, drained by the frame loop -----------------

    def request_capabilities(
        self, changes: dict[str, bool], *, by: str = "ui", confirmed: bool = False
    ) -> str:
        """Queue a capability change.  Returns a request id to poll."""
        with self._lock:
            req_id = str(self._next_id)
            self._next_id += 1
            self._queue.append(PendingRequest(req_id, dict(changes), confirmed, by))
        return req_id

    def drain_requests(self) -> list[PendingRequest]:
        """Called once per frame by the loop.  Returns and clears the queue."""
        with self._lock:
            reqs = self._queue
            self._queue = []
        return reqs

    def complete(self, request_id: str, result: dict[str, Any]) -> None:
        """Record the outcome of a drained request, for the server to read."""
        with self._lock:
            self._results[request_id] = result
            self._result_order.append(request_id)
            while len(self._result_order) > self._max_results:
                oldest = self._result_order.pop(0)
                self._results.pop(oldest, None)

    def result(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._results.get(request_id)
            return dict(r) if r is not None else None
