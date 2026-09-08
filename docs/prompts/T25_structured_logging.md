# TASK T25 — Structured logging

## Goal

Replace ad-hoc `print` and `logger.info` calls with structured JSONL logging
that a person can read, a web UI can display, and a test can assert on.

This is the first of four tasks that build the control plane
(see `docs/analysis/CONTROL_PLANE.md`).

## Step 1 — The module

Create `src/holocontrol/logging_setup.py`:

```python
"""Structured JSONL logging.

One JSON object per line, so the log can be read by a person, tailed by the
control UI and asserted on by a test.  Records carry a source tag and a
sequence number, which is what lets the UI ask for "everything after 1420"
instead of re-reading the file.

Privacy rule, enforced here rather than left to callers: at INFO and above a
record may not contain landmark coordinates or image data.  Logs are the
thing users paste into bug reports.  Per-frame numeric detail belongs in a
trace file, which is explicit, separate and opt-in.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

MAX_RING = 2000


class LogRecordJSON(logging.Formatter):
    """Formats a record as one compact JSON object."""

    def format(self, record: logging.LogRecord) -> str: ...


class RingBufferHandler(logging.Handler):
    """Keeps the last MAX_RING records in memory for the control UI.

    Thread-safe: the frame loop and the HTTP thread both touch it.
    """

    def __init__(self, capacity: int = MAX_RING) -> None: ...

    def records_since(self, seq: int, limit: int = 500) -> list[dict[str, Any]]: ...

    @property
    def last_seq(self) -> int: ...


def log_event(
    source: str,
    message: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit one structured event.

    ``source`` is a short tag: 'capability', 'output', 'gesture', 'server',
    'session', 'safety'.  Extra keyword fields are merged into the record
    after being checked against the privacy rule.
    """


def setup(
    *,
    level: str = "INFO",
    log_file: Path | None = None,
    ring: RingBufferHandler | None = None,
) -> RingBufferHandler:
    """Install the handlers.  Safe to call once per process."""
```

### The privacy check

`log_event` must reject a field whose value looks like landmark or image
data when the level is INFO or above. Implement a small guard:

- a list or tuple longer than eight numbers
- any value with a `shape` attribute
- `bytes`

On a violation, do not silently drop it and do not crash the application:
replace the value with `"<redacted: bulk data>"` and emit a WARNING once,
naming the field and the caller's source tag. A logging call must never take
down a program that is holding a mouse button.

### Rotation

Write to `log_file` with `logging.handlers.RotatingFileHandler`, five files of
five megabytes. Default path is `<support dir>/logs/holocontrol.jsonl` once
T14 exists; until then accept an explicit `--log-file` and default to no file.

## Step 2 — Replace the ad-hoc calls

Find every `print(` in `src/holocontrol/app/` and `src/holocontrol/` that is
not part of a CLI report (calibration output, `--show-config`, the replay
report and the metrics summary are user-facing reports and stay as prints).

Convert the rest to `log_event` with an appropriate source tag. In
particular:

- real cursor and button init, failure and disable messages -> `output`
- trace start and stop -> `session`
- emergency releases -> `safety`, at WARNING
- camera and tracker init failures -> `session`, at ERROR

Keep the messages readable; a log line is prose plus fields, not a field dump.

## Step 3 — CLI

```
--log-level DEBUG|INFO|WARNING|ERROR   (default INFO)
--log-file PATH                        (default: none until T14 lands)
```

Print one line at startup naming the effective level and the file, so a user
who wonders where the logs went can see it.

## Step 4 — Tests

Create `tests/test_logging.py`:

1. `test_record_is_valid_json_with_the_expected_keys` — `t`, `level`, `src`,
   `msg`, `seq`.
2. `test_sequence_numbers_increase_monotonically`
3. `test_ring_buffer_drops_the_oldest_beyond_capacity`
4. `test_records_since_returns_only_newer_records`
5. `test_records_since_respects_the_limit`
6. `test_landmark_list_is_redacted_at_info` — a field holding twenty floats
   becomes the redaction marker.
7. `test_numpy_array_is_redacted` — anything with `shape`.
8. `test_bytes_are_redacted`
9. `test_short_numeric_field_is_kept` — a list of three floats is fine; the
   guard must not redact ordinary data.
10. `test_redaction_emits_one_warning_and_does_not_raise`
11. `test_debug_level_allows_bulk_fields` — the rule applies at INFO and
    above only.
12. `test_ring_buffer_is_thread_safe` — two threads appending concurrently
    produce the expected total with no exception.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol --log-level DEBUG --log-file /tmp/holo.jsonl --help
grep -rn "print(" src/holocontrol/app/loop.py src/holocontrol/app/outputs.py
```

The last command should show nothing outside user-facing reports; list what
remains and why in your report.

## DONE WHEN

- [ ] Every non-report message goes through `log_event`
- [ ] The privacy guard redacts bulk data at INFO and above without raising
- [ ] The ring buffer is thread-safe and supports `records_since`
- [ ] Twelve tests pass, full suite passes

## FORBIDDEN

- Do not log landmark coordinates or image data at INFO or above.
- Do not let a logging failure propagate into the frame loop.
- Do not add a logging dependency; the standard library is enough.

## Commit

```bash
git add -A
git commit -m "feat: structured JSONL logging with a privacy guard

One JSON object per line with a source tag and a sequence number, a
thread-safe ring buffer the control UI can tail, and rotation on disk. The
privacy rule is enforced in the logger rather than left to callers: at INFO
and above, landmark arrays and image data are redacted rather than written,
because logs are what users paste into bug reports. Per-frame numeric detail
still belongs in an explicit trace."
```
