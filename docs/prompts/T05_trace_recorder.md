# TASK T05 — Session trace recorder (`--trace`)

## Goal

Record every frame of a session as one JSON line so a gesture problem can be
analysed and replayed offline instead of guessed at. Numbers only — no image
data may ever reach the file.

This is the foundation for fixing the double-click problem. Get it exactly
right.

## Step 1 — Create `src/holocontrol/trace.py`

Write this file exactly as given. Read the docstring: the privacy guard is
not optional decoration, it is the mechanism that makes recording safe.

```python
"""JSONL session trace recorder.

One line per camera frame, holding only numbers derived from hand landmarks
plus the decisions each pipeline stage made.  A trace is enough to replay a
session offline (see holocontrol.replay), which is how gesture bugs get
diagnosed instead of guessed at.

Privacy: camera images must never reach this module.  ``_assert_json_safe``
rejects bytes and array-like objects, so an attempt to log a frame fails
loudly at the first write instead of silently producing a file full of pixels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

TRACE_VERSION = 1

# Values are rounded before writing: five decimals is far below landmark
# noise and roughly halves the file size.
_ROUND = 5

# A long session must not fill the disk.  At ~3 KB per frame and 30 fps a
# trace grows about 5 MB per minute, so 200 MB is roughly 40 minutes.
DEFAULT_MAX_MB = 200.0


class TraceError(RuntimeError):
    """Raised when a value that is not plain JSON data is written."""


def _assert_json_safe(value: Any, path: str = "record") -> None:
    """Reject anything that is not plain JSON data.

    Explicitly rejects bytes and objects with a ``shape`` attribute (numpy
    arrays, OpenCV frames), which is how an accidental image write is caught.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise TraceError(f"{path}: binary data must never be written to a trace")
    if hasattr(value, "shape"):
        raise TraceError(f"{path}: array-like data (possible image) rejected")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TraceError(f"{path}: dict keys must be strings")
            _assert_json_safe(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{i}]")
        return
    raise TraceError(f"{path}: unsupported type {type(value).__name__}")


def _round_floats(value: Any) -> Any:
    """Recursively round floats so traces stay small and diffable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, _ROUND)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    return value


def points_to_list(points) -> list[list[float]]:
    """Serialize a tuple of Point3D into a plain nested list."""
    return [[float(p.x), float(p.y), float(p.z)] for p in points]


class TraceWriter:
    """Append-only JSONL writer with a size cap and a privacy guard."""

    def __init__(
        self,
        path: str | Path,
        *,
        header: dict[str, Any] | None = None,
        max_mb: float = DEFAULT_MAX_MB,
    ) -> None:
        self.path = Path(path)
        self._fh = self.path.open("w", encoding="utf-8")
        self._max_bytes = int(max_mb * 1024 * 1024)
        self._bytes_written = 0
        self._frames_written = 0
        self.stopped_reason: str | None = None

        record: dict[str, Any] = {
            "v": TRACE_VERSION,
            "type": "header",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if header:
            record.update(header)
        self._write_record(record)

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def write_frame(self, record: dict[str, Any]) -> None:
        """Write one frame record.  Silently stops once the cap is reached."""
        if self.stopped_reason is not None:
            return
        payload = dict(record)
        payload["v"] = TRACE_VERSION
        payload["type"] = "frame"
        self._write_record(payload)
        self._frames_written += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals -------------------------------------------------------

    def _write_record(self, record: dict[str, Any]) -> None:
        _assert_json_safe(record)
        line = json.dumps(_round_floats(record), separators=(",", ":"))
        encoded = len(line) + 1
        if self._bytes_written + encoded > self._max_bytes:
            self.stopped_reason = "size cap reached"
            return
        self._fh.write(line + "\n")
        self._bytes_written += encoded
```

## Step 2 — Build the frame record

Add this function to the same file. It is pure, so it is easy to test.

```python
def build_frame_record(
    *,
    seq: int,
    t: float,
    dt: float,
    fps: float,
    hands,
    readings,
    cursor,
    real_frame=None,
    button=None,
) -> dict[str, Any]:
    """Assemble one frame record from the pipeline objects.

    ``hands`` are the RAW (unmirrored) hands as fed to the gesture engine;
    the header records whether the preview was mirrored, so a replay can
    reproduce the cursor path exactly.
    """
    hand_records = [
        {
            "handedness": h.handedness,
            "score": float(h.score),
            "points": points_to_list(h.points),
            "world": points_to_list(h.world_landmarks) if h.world_landmarks else None,
        }
        for h in hands
    ]

    gesture_records = {
        label: {
            "pose": r.pose.value,
            "action": r.action.value,
            "pinch_state": r.pinch_state,
            "contact_2d": float(r.pinch_contact_2d),
            "local_gap": float(r.thumb_index_local_gap),
            "support_3d": float(r.pinch_support_3d),
            "fist_veto": bool(r.fist_veto),
        }
        for label, r in readings.items()
    }

    cursor_record = {
        "control_hand": cursor.control_hand,
        "movement_state": cursor.movement_state,
        "suppress_reason": cursor.suppress_reason,
        "cursor_dx": float(cursor.cursor_dx),
        "cursor_dy": float(cursor.cursor_dy),
        "hand_dx": float(cursor.hand_dx),
        "hand_dy": float(cursor.hand_dy),
        "gain": float(cursor.gain),
        "velocity": float(cursor.velocity),
        "position": [cursor.position.x, cursor.position.y] if cursor.position else None,
        "clutch_state": cursor.clutch_state,
        "outlier_count": int(cursor.outlier_count),
        "hand_switch_count": int(cursor.hand_switch_count),
    }

    record: dict[str, Any] = {
        "seq": int(seq),
        "t": float(t),
        "dt": float(dt),
        "fps": float(fps),
        "hands": hand_records,
        "gestures": gesture_records,
        "cursor": cursor_record,
    }

    if real_frame is not None:
        record["output"] = {
            "state": real_frame.output_state.value,
            "armed": bool(real_frame.armed),
            "emit": bool(real_frame.emit),
            "delta_points": list(real_frame.delta_points),
            "position_points": list(real_frame.position_points),
        }
    if button is not None:
        record["button"] = button

    return record
```

Before writing this, open `src/holocontrol/cursor/types.py` and confirm every
`cursor.*` attribute above exists on `CursorSnapshot`. Open
`src/holocontrol/gestures/types.py` and confirm every `r.*` attribute exists
on `GestureReading`. Quote what you found. If any name is different, use the
real name and say so in your report.

## Step 3 — Wire it into the application

In `src/holocontrol/main.py`:

1. Add the CLI flag next to the other flags in `main()`:

```python
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        metavar="PATH.jsonl",
        help="record a numeric session trace (landmarks and pipeline decisions, "
        "never images) for offline analysis and replay",
    )
```

2. Pass `trace_path=args.trace` through to `run_loop` and add the parameter
   `trace_path: str | None = None` to its signature.

3. Near the top of `run_loop`, after the debug objects are created:

```python
    trace_writer = None
    if trace_path:
        from holocontrol.trace import TraceWriter

        trace_writer = TraceWriter(
            trace_path,
            header={
                "mirror": mirror_preview,
                "profile": (
                    {
                        "contact_enter_2d": profile.contact_enter_2d,
                        "contact_exit_2d": profile.contact_exit_2d,
                        "local_gap_enter": profile.local_gap_enter,
                    }
                    if profile is not None
                    else None
                ),
                "config": {
                    name: getattr(config, name)
                    for name in (
                        "CURSOR_BASE_GAIN",
                        "CURSOR_MIN_GAIN",
                        "CURSOR_MAX_GAIN",
                        "CURSOR_RELATIVE_SCALE",
                        "CURSOR_DEAD_ZONE",
                        "CURSOR_REAL_POINTS_PER_UNIT",
                        "CURSOR_ANCHOR_MODE",
                        "PINCH_ACTION_CONFIRM_FRAMES",
                        "PINCH_HOLD_EXIT_CONFIRM_FRAMES",
                        "CURSOR_DOUBLE_CLICK_WINDOW_SECONDS",
                        "CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS",
                        "CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS",
                    )
                },
                "real_cursor": bool(real_cursor),
                "real_left_button": bool(real_left_click),
            },
        )
        print(f"TRACE RECORDING -> {trace_path} (numbers only, no images)")
```

4. Inside the frame loop, immediately **before** the `debug_view.draw(...)`
   call, add:

```python
            if trace_writer is not None:
                from holocontrol.trace import build_frame_record

                trace_writer.write_frame(
                    build_frame_record(
                        seq=sequence,
                        t=t,
                        dt=dt,
                        fps=fps_tracker.fps,
                        hands=hands,
                        readings=readings,
                        cursor=cursor_snapshot,
                        real_frame=real_frame,
                        button=(
                            {
                                "state": button_state_label,
                                "event": button_frame.event.value if button_frame else "NONE",
                                "click_state": current_click_state,
                                "down_age_ms": button_down_age_ms,
                                "drag_dist": button_drag_dist,
                                "emergency_count": button_emergency_count,
                            }
                            if button_controller is not None
                            else None
                        ),
                    )
                )
```

Note it passes `hands`, not `display_hands`: the trace stores raw landmarks
and the header records the mirror flag.

5. In the `finally:` block, after the button release and before
   `camera.close()`:

```python
        if trace_writer is not None:
            trace_writer.close()
            print(
                f"trace: {trace_writer.frames_written} frames -> {trace_path}"
                + (f" (stopped: {trace_writer.stopped_reason})" if trace_writer.stopped_reason else "")
            )
```

## Step 4 — Tests

Create `tests/test_trace.py` with these tests. Use `tmp_path` (a pytest
fixture) for file paths — never write into the repository.

1. `test_header_is_first_line` — create a writer, close it, read the file,
   assert the first line parses as JSON with `type == "header"` and `v == 1`.
2. `test_write_frame_appends_one_line_per_frame` — write three frames,
   assert the file has four lines and each frame line has `type == "frame"`.
3. `test_rejects_numpy_array` — build a record containing
   `numpy.zeros((2, 2))` and assert `TraceError` is raised. This is the
   privacy guard; the test must fail if the guard is removed.
4. `test_rejects_bytes` — same with `b"\x00\x01"`.
5. `test_floats_are_rounded` — write a frame containing `0.123456789` and
   assert the file contains `0.12346`.
6. `test_size_cap_stops_writing` — create a writer with `max_mb=0.001`, write
   many frames, assert `stopped_reason` is set and the file stayed small.
7. `test_build_frame_record_shape` — build a synthetic `Hand` with
   `tests/hand_factory.py`, run it through `GestureEngine` and
   `CursorController`, call `build_frame_record`, and assert the result has
   the keys `seq`, `t`, `dt`, `hands`, `gestures`, `cursor`, that
   `record["hands"][0]["points"]` has 21 entries of 3 floats, and that
   `_assert_json_safe(record)` does not raise.

## Verify

```bash
uv run pytest tests/test_trace.py -q
uv run pytest -q
uv run ruff check src tests
uv run mypy
```

Then a real end-to-end check that does not touch the mouse:

```bash
uv run holocontrol --cursor-debug --real-cursor-dry-run --real-left-button \
  --pinch-profile pinch_profile_mp01021.json --trace /tmp/holo_smoke.jsonl
```

You cannot run this yourself (it needs the camera and a window). Instead,
tell the user to run it for about ten seconds, then verify for them:

```bash
head -c 400 /tmp/holo_smoke.jsonl
wc -l /tmp/holo_smoke.jsonl
python3 -c "import json,sys; [json.loads(l) for l in open('/tmp/holo_smoke.jsonl')]; print('all lines valid JSON')"
```

## DONE WHEN

- [ ] `src/holocontrol/trace.py` exists with the privacy guard
- [ ] `--trace PATH` records one line per frame plus a header
- [ ] Seven tests pass, including both privacy-guard tests
- [ ] Lint, types and the full suite pass
- [ ] The trace closes cleanly on `q`, on Ctrl-C, and on an exception

## FORBIDDEN

- Do not write anything derived from pixels into the trace.
- Do not make tracing the default; it must stay behind the flag.
- Do not buffer the whole session in memory; write line by line.

## Commit

```bash
git add -A
git commit -m "feat: numeric session trace recording (--trace)

Records one JSON line per frame: raw landmarks, gesture features and state,
cursor decisions, real-output state and button events. A privacy guard
rejects bytes and array-like values, so an accidental image write fails at
the first frame rather than producing a file of pixels. Traces make gesture
bugs reproducible offline instead of guessed at."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --cursor-debug --real-cursor-dry-run --real-left-button \
  --pinch-profile pinch_profile_mp01021.json --trace ~/holo_dbl_before.jsonl
```

Kamerada **10 kez üst üste çift pinch** yap (dosya açar gibi), sonra `q` ile
çık. Bu dosyayı sakla: T07'de "çift tık neden olmuyor" sorusunu bu kayıtla
cevaplayacağız. Kaç tanesinin çift tık olarak algılandığını da not al.
