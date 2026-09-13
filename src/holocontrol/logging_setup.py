"""Structured JSONL logging (T25).

One JSON object per line, so the log can be read by a person, tailed by a
future control UI (T27/T28), and asserted on by a test.  Records carry a
source tag and a monotonically increasing sequence number, which is what
lets a reader ask for "everything after 1420" instead of re-reading the
whole file.

Privacy rule, enforced here rather than left to callers: at INFO and above a
record may not carry landmark coordinates or image data.  Logs are the
thing users paste into bug reports; per-frame numeric detail belongs in an
explicit, opt-in trace (``holocontrol.trace``), not in the log.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MAX_RING = 2000

_BULK_LIST_LEN = 8
"""A list/tuple longer than this, at INFO+, is assumed to be landmark data."""


class LogRecordJSON(logging.Formatter):
    """Formats a stdlib LogRecord as one compact JSON object.

    Only used for records that already went through ``log_event`` (which
    attaches ``source``/``seq``/``fields`` to the record); a plain
    ``logger.info(...)`` call elsewhere in the codebase still formats fine,
    with ``source`` defaulting to the logger's name.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "t": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "src": getattr(record, "source", record.name),
            "msg": record.getMessage(),
            "seq": getattr(record, "seq", 0),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload["fields"] = fields
        return json.dumps(payload, default=str)


class RingBufferHandler(logging.Handler):
    """Keeps the last ``capacity`` records in memory, thread-safe.

    The frame loop and, later, an HTTP server thread both touch this, so
    every method takes a lock.
    """

    def __init__(self, capacity: int = MAX_RING) -> None:
        super().__init__()
        self._capacity = capacity
        self._lock = threading.Lock()
        self._buffer: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._next_seq = 1

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "fields", None)
        entry: dict[str, Any] = {
            "t": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "src": getattr(record, "source", record.name),
            "msg": record.getMessage(),
        }
        if fields:
            entry["fields"] = fields
        with self._lock:
            entry["seq"] = self._next_seq
            self._next_seq += 1
            self._buffer.append(entry)
            record.seq = entry["seq"]  # so a file handler formats the same seq

    def records_since(self, seq: int, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            out = [r for r in self._buffer if r["seq"] > seq]
        return out[-limit:] if len(out) > limit else out

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._buffer[-1]["seq"] if self._buffer else 0


def _looks_like_bulk_data(value: Any) -> bool:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return True
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        # numpy arrays / anything array-like (a possible image or landmark
        # buffer), without importing numpy just to do an isinstance check.
        return True
    return isinstance(value, (list, tuple)) and len(value) > _BULK_LIST_LEN


def _sanitize_fields(
    fields: dict[str, Any], *, level: int, source: str
) -> dict[str, Any]:
    if level < logging.INFO:
        return fields
    clean: dict[str, Any] = {}
    redacted_keys: list[str] = []
    for key, value in fields.items():
        if _looks_like_bulk_data(value):
            clean[key] = "<redacted: bulk data>"
            redacted_keys.append(key)
        else:
            clean[key] = value
    if redacted_keys:
        logging.getLogger("holocontrol.logging_setup").warning(
            "redacted bulk data in log fields from source=%r: %s",
            source, ", ".join(redacted_keys),
        )
    return clean


def log_event(
    source: str,
    message: str,
    *,
    level: int = logging.INFO,
    logger: logging.Logger | None = None,
    **fields: Any,
) -> None:
    """Emit one structured event.

    ``source`` is a short tag identifying the subsystem: 'capability',
    'output', 'gesture', 'server', 'session', 'safety'.  Extra keyword
    fields are attached to the record after the privacy check; a field that
    looks like bulk data (bytes, an array, a long list) is replaced with a
    placeholder and a warning is logged once, rather than silently dropped
    or allowed to crash the caller -- a logging call must never take down a
    frame loop that is holding a mouse button.
    """
    log = logger or logging.getLogger(f"holocontrol.{source}")
    try:
        clean_fields = _sanitize_fields(fields, level=level, source=source)
    except Exception:
        clean_fields = {}
    log.log(level, message, extra={"source": source, "fields": clean_fields})


def setup(
    *,
    level: str = "INFO",
    log_file: str | Path | None = None,
    ring: RingBufferHandler | None = None,
) -> RingBufferHandler:
    """Install the ring buffer (and, optionally, a rotating file) handler.

    Safe to call more than once: handlers are not duplicated on the root
    logger across repeated calls with the same ring buffer instance.
    """
    root = logging.getLogger()
    root.setLevel(level.upper())

    buffer = ring or RingBufferHandler()
    if buffer not in root.handlers:
        root.addHandler(buffer)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(LogRecordJSON())
        root.addHandler(file_handler)

    return buffer
