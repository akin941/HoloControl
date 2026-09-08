# TASK T23 — Run the whole application from a video or an image folder

## Goal

Make the camera one of several frame sources, so the entire pipeline —
MediaPipe included — can run deterministically from a file with no camera and
no hands. This is the foundation of camera-free testing; see
`docs/analysis/DIGITAL_TESTING.md`.

## Step 1 — The source seam

Create `src/holocontrol/vision/sources.py`:

```python
"""Frame sources: camera, video file, image directory.

The pipeline only needs three things from a source: the newest frame, a
timestamp, and a sequence number.  Making that a protocol means the whole
application, MediaPipe included, can be driven from a file, which is what
turns "does the double-click work" into a repeatable test instead of a
question you can only answer by waving at a webcam.

Timestamps matter.  MediaPipe's VIDEO running mode requires strictly
increasing timestamps and raises otherwise, so file-backed sources synthesize
them from the frame index and a declared frame rate rather than using the
wall clock.  That also makes a run reproducible: the same file produces the
same timestamps every time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class FrameSource(Protocol):
    def latest(self) -> tuple[np.ndarray | None, float, int]:
        """Return (frame, timestamp_seconds, sequence).

        ``sequence`` increases by one per distinct frame; callers compare it
        against their last-seen value to detect a new frame.
        """

    @property
    def exhausted(self) -> bool:
        """True when a finite source has no frames left."""

    def close(self) -> None: ...
```

Then three implementations:

**`CameraSource`** — a thin adapter over the existing `Camera` class. Do not
rewrite `camera.py`; wrap it. `exhausted` is always `False`.

**`VideoFileSource`** — `cv2.VideoCapture(path)`. Reads the file's own frame
rate, falling back to a declared one when the file does not report it.
Timestamps are `sequence / fps`. Supports `loop=True`, which continues the
sequence counter and the timestamps across the loop boundary rather than
resetting them, so MediaPipe never sees a backwards timestamp.

**`ImageDirSource`** — every `.png` and `.jpg` in a directory, sorted by
filename with a natural sort so `frame_9.png` comes before `frame_10.png`.
Timestamps from a declared fps. This is the format a scenario corpus uses.

All three must return the same frame repeatedly when asked twice without a
new one being available, exactly as `Camera.latest` does today.

## Step 2 — Pacing

Add a `pace` parameter: `realtime` sleeps to match the declared frame rate,
`fast` returns frames as quickly as the consumer asks. `fast` is the default
for file sources because a test should not take as long as the recording.

Under `fast`, the frame rate meter will report nonsense; make the meter
report `n/a` rather than a misleading number when the source is not paced in
real time.

## Step 3 — CLI

```
--source camera|video|frames     default camera
--source-path PATH               the video file or the image directory
--source-fps N                   declared frame rate for file sources (default 30)
--source-loop                    loop a finite source forever
--pace realtime|fast             default realtime for camera, fast for files
```

Validation: `--source video` and `--source frames` require `--source-path`,
and the path must exist. `--source camera` rejects `--source-path`. Report
the error clearly and exit with status 2.

## Step 4 — A fake output and a timeline report

Add `--fake-output`, which forces the dry-run cursor and button backends even
when real flags are present, and prints an event timeline at exit in exactly
the format `holocontrol-replay` uses:

```
[   142]     4.733  LEFT_DOWN  clickState=1 reason=FIRST_CLICK
[   157]     5.233  LEFT_UP    clickState=1 drag=3.2pt clean
```

The shared format is the point: a scenario, a video run and a live session
must produce comparable output. Extract the formatter into one function used
by both `replay.py` and the loop rather than writing it twice.

`--fake-output` together with `--source video` or `frames` is the camera-free
end-to-end test path, and it must never post a real event. Assert that in a
test: with `--fake-output`, the real backends are never constructed.

## Step 5 — Headless implication

A file source with `--pace fast` and no preview window is the natural CI
mode. It must work without a display. If T21 has landed, reuse `--headless`;
if not, make sure the OpenCV window is only opened when the source is a
camera or the user asked for it, and say which you did.

## Step 6 — Tests

Create `tests/test_sources.py`:

1. `test_image_dir_source_sorts_naturally` — `frame_2`, `frame_10`,
   `frame_100` come out in numeric order.
2. `test_image_dir_timestamps_follow_the_declared_fps`
3. `test_video_source_timestamps_strictly_increase` — including across a loop
   boundary with `loop=True`. This is the MediaPipe constraint; the test must
   fail if the implementation resets.
4. `test_finite_source_reports_exhausted`
5. `test_looping_source_never_reports_exhausted`
6. `test_latest_returns_the_same_frame_until_a_new_one_arrives`
7. `test_sequence_increases_by_one_per_frame`
8. `test_camera_source_adapts_the_existing_camera` — with a fake `Camera`.
9. `test_cli_rejects_video_without_a_path`
10. `test_cli_rejects_a_missing_path`
11. `test_fake_output_never_constructs_a_real_backend` — monkeypatch the
    macOS backend constructors to raise, run a short file-source session, and
    assert it completes.

Generate the test images with numpy and `cv2.imwrite` into `tmp_path`. Those
are test fixtures written to a temporary directory, not camera frames, so
they do not violate the no-image-writing rule; note that in a comment.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
```

Then a real end-to-end check. Ask the user for a short screen or camera
recording, or generate a synthetic clip, and run:

```bash
uv run holocontrol --source video --source-path /tmp/clip.mp4 \
  --pace fast --fake-output --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json
```

It must complete without a camera, without moving the mouse, and print a
timeline. Paste the output.

## DONE WHEN

- [ ] Three sources behind one protocol, camera unchanged underneath
- [ ] File-source timestamps strictly increase, including across a loop
- [ ] `--fake-output` provably never constructs a real backend
- [ ] The timeline formatter is shared with `replay.py`, not duplicated
- [ ] Eleven tests pass, full suite passes

## FORBIDDEN

- Do not rewrite `camera.py`; wrap it.
- Do not use the wall clock for file-source timestamps.
- Do not write images anywhere outside a test temporary directory.

## Commit

```bash
git add -A
git commit -m "feat: run the pipeline from a video file or an image folder

The camera becomes one implementation of a frame-source protocol, so the
whole application including MediaPipe can be driven from a file with no
hardware. File sources synthesize strictly increasing timestamps from the
frame index, which both satisfies MediaPipe's VIDEO-mode constraint and makes
a run reproducible. With --fake-output the same run produces an event
timeline in the format the replay tool already prints, so a recorded clip and
a live session can be compared line by line."
```
