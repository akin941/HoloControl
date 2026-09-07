# HoloControl

Camera-based gesture control platform for macOS (Apple Silicon), built with
privacy as a first-class constraint.

**Status: Phase 2 — Gesture Calibration (Phase 2.6 security remediation complete); Phase 3 — Virtual Cursor (in-window, no OS input).**
Phase 1 opens the MacBook camera, detects hands in real time with MediaPipe,
renders the 21 hand landmarks and a debug overlay (handedness, confidence,
FPS, latency), and nothing more. Phase 2/2.5 added a validated pinch-gesture
calibration pipeline and a local fingertip-gap contact signal; Phase 2.6
removed Google telemetry by pinning `mediapipe==0.10.21` (verified clean).
Phase 3 adds a **fully local virtual cursor**: palm-center anchor -> active
camera region -> One Euro filter -> velocity shaping -> an on-screen cursor
with pinch visual state, click-target precision panel, and a virtual drag
demo — all rendered *inside* the HoloControl window. **It still never touches
the real macOS mouse cursor.** No mouse control yet (Phase 4).

## Goal & Architecture

Long-term target architecture:

```
Camera
  -> Vision / Hand Tracking
  -> Landmarks
  -> Gesture Engine
  -> Platform-independent Action Protocol
       |                |                  |
  macOS Mouse      3D Interface      ROS2 / Robotics
```

Phase 1 implements the first three stages plus a debug renderer:

```
MacBook Camera
  -> OpenCV capture (latest-frame-only threaded reader)
  -> MediaPipe Hand Landmarker (VIDEO mode)
  -> 21 landmarks per hand (up to 2 hands)
  -> landmark/skeleton visualization + debug overlay
```

Planned future packages (not implemented yet): `gestures/`, `filters/`,
`protocol/`, `platform/macos/`, `ui/`.

## Reference Attribution

The third-party repository [`gokulmc/tactyle-touch`](https://github.com/tactyle)
(Apache License 2.0) was reviewed **strictly as an architectural reference**
during design and lives read-only under `reference/tactyle-touch/`. It is
excluded from this repository via `.gitignore`, is never executed or built,
and no source code was copied from it. HoloControl is an independent
implementation; only high-level architectural ideas (latest-frame capture,
pure gesture state machine, isolated event-injection backend) were used as
inspiration.

## Requirements

- Apple Silicon Mac (arm64), macOS 13+
- [uv](https://docs.astral.sh/uv/) (manages Python 3.12 and the lock file)
- A working webcam (built-in MacBook camera is fine)

Python 3.12 is pinned deliberately (`requires-python = ">=3.12,<3.13"`)
because MediaPipe does not yet publish wheels for newer CPython versions.

## Setup

```bash
uv sync --extra dev     # creates .venv from uv.lock, installs exact locked versions
uv run pytest           # run unit tests (no camera needed)
```

Dependency integrity: all runtime dependencies are resolved once into
`uv.lock` with hashes; installs reproduce that file exactly.

## Run

```bash
uv run holocontrol            # mirrored selfie-view preview
uv run holocontrol --no-mirror
uv run holocontrol --device 1 # pick another camera index
```

Quit with `q` in the debug window or Ctrl-C.

### Phase 3: virtual cursor debug

The virtual cursor runs by default. Enable the richer diagnostics with
`--cursor-debug` (metrics panel, raw `+` marker, cursor trail):

```bash
uv run holocontrol --cursor-debug --pinch-profile pinch_profile_mp01021.json
```

What you see:

- **Active-camera region** rectangle (default 20–80% horizontal, 15–85%
  vertical). The small inner region maps onto the entire window, so all four
  corners stay reachable with moderate hand motion.
- **Filtered cursor** (cyan dot) driven by the palm-center anchor
  (wrist + 4 MCPs centroid); with `--cursor-debug` the pre-filter **raw**
  marker is drawn as a grey `+` so you can judge smoothing/jitter.
- **Pinch visual state** — marker grows orange when PINCH_START/HOLD,
  returns to normal on PINCH_RELEASE. *Visual only; no OS click is sent.*
- **Click-target panel** — five squares (CENTER + four corners); a
  PINCH over one highlights it (still no OS event).
- **Virtual drag demo** — the green TARGET rectangle can be grabbed with a
  pinch, dragged while held, and dropped on release.  Entirely local.
- **FIST freeze** — making a FIST parks the cursor (a future "pause"); the
  pose layer itself is untouched.

Phase 3 performs **no real mouse control**: no Accessibility, Quartz,
CGEvent, `pyautogui`, and no real click/drag/scroll.

### Phase 4: real cursor movement + left mouse button (explicit opt-in)

Real macOS output is **opt-in only**.  Launching HoloControl normally never
moves the real cursor and never presses the button.  Three distinct modes:

```bash
# 1) SAFE VIRTUAL (default — zero OS input):
uv run holocontrol --cursor-debug \
  --pinch-profile pinch_profile_mp01021.json

# 2) REAL MOVEMENT ONLY (moves the real macOS cursor, nothing else):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --pinch-profile pinch_profile_mp01021.json

# 3) REAL MOVEMENT + LEFT BUTTON (native click / hold / drag):
uv run holocontrol --cursor-debug \
  --real-cursor \
  --real-left-button \
  --pinch-profile pinch_profile_mp01021.json
# (--real-left-click is kept as an alias for --real-left-button)
```

`--real-cursor-dry-run` runs the mapping/arming and button pipeline but posts
**no CGEvent** (movement or button).

The left button uses **real mouse semantics** — the OS interprets everything
natively:

- **short pinch** → `PINCH_START`/`RELEASE` = `DOWN` then `UP` = a normal click
- **two quick short pinches** → `DOWN UP DOWN UP` = a native macOS double-click
  (no special gesture or timing; macOS's own double-click rules apply)
- **pinch and move while held** → `DOWN` + cursor movement = a native drag;
  release = drop

No click-vs-drag classification or artificial release delay is imposed by
HoloControl.  `--real-left-button` requires `--real-cursor` (or its dry-run);
it is rejected otherwise.

Safety properties of real mode:

- Starts **UNARMED**; it never snaps the cursor on launch — the current real
  cursor position becomes the baseline, and only *after* a few stable hand
  frames does relative movement begin (no jump).
- Movement is a single `CGWarpMouseCursorPosition` per valid frame; dead-zone,
  FIST clutch, outlier, hand-loss and rebaseline frames post **no movement**.
- FIST clutch freezes the real cursor (arm 4 / release 2); release rebaselines
  with no jump.  A transient FIST during `PINCH_HOLD` does NOT drop the button
  (active pinch > FIST clutch).
- The button is explicitly managed: `LEFT_DOWN` on `PINCH_START`, `LEFT_UP` on
  `PINCH_RELEASE`, with no duplicate events.  Hand-loss / genuine ownership
  switch / mapping error / output disable / shutdown all force an immediate
  best-effort `LEFT_UP` (never a stuck button).
- Exit via `q` / `Esc` / Ctrl-C releases any held button first and leaves no
  persistent state; a CGEvent failure safely disables output (no retry storm).

Accessibility / TCC: cursor *movement* (`CGWarpMouseCursorPosition`) works
without Accessibility.  Button *posting* may require it.  If a button event
cannot be posted, movement continues and button output is disabled with a
clear message.  Grant **Accessibility** to your terminal/IDE app in
**System Settings → Privacy & Security → Accessibility** if clicks do not land.

### First run: model download

On first launch the app needs the MediaPipe hand-landmarker weights
(~7.8 MB). It downloads them **once**, over HTTPS, from the official Google
bucket:

    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Integrity is enforced, not optional:

- The expected **SHA256 is pinned in source code**
  (`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`),
  alongside the expected byte size.
- The downloaded file is verified against the pin **before** being placed in
  the cache (`~/.cache/holocontrol/models/`). On mismatch it is deleted and
  the app refuses to start.
- Every subsequent run re-verifies the cached copy's hash before use.

To pre-seed the cache offline, place a copy of the model at
`~/.cache/holocontrol/models/hand_landmarker.task`; it will be hash-verified
like any downloaded one.

### macOS Camera permission

The first run triggers the standard macOS prompt:
*"python would like to access the camera"* (or your terminal app's name).
Grant it once in **System Settings > Privacy & Security > Camera**.
If you previously denied access, quit the app, enable it there, and start
again. No other permission is requested — Phase 1 never touches
Accessibility, Screen Recording, Input Monitoring, or Microphone.

## Security Model

- **In-memory processing only.** Camera frames are never written to disk,
  never encoded into logs, and never sent anywhere by HoloControl code.
- **No first-party runtime network.** HoloControl's own code contains no HTTP
  client, no WebSocket, no telemetry, analytics, or crash reporting. The
  single exception in our code is the one-time, hash-pinned model download
  described above.
- **Third-party dependency (verified telemetry-free).** Phase 2.6 found that
  the then-pinned `mediapipe==0.10.35` wheel **bundled Google Clearcut/playlog
  telemetry** (`portable_clearcut_uploader.cc`, endpoint
  `https://play.googleapis.com/log`) with **no runtime opt-out API** (upstream
  remedy: build from source, or block the host). It was reproduced emitting
  `E0000 ... Failed to send to clearcut` at shutdown. Remediation: the
  project now pins **`mediapipe==0.10.21`**, which was verified by static
  string/symbol analysis of the installed wheel (0 Clearcut hits) and by
  runtime observation (no telemetry messages, no outbound sockets in a
  75 s + teardown session). *Policy:* a first-party "no runtime network"
  claim is only made against a dependency whose binaries and runtime behavior
  have been verified — re-verify whenever the pin changes. Full analysis:
  `PHASE_2_6_REPORT.md`.
- **No input injection (except explicit opt-in Phase 4).** Phases 1–3
  import no Quartz/CGEvent APIs and request no Accessibility permission; the
  Phase 3 virtual cursor lives entirely inside the debug window. Phase 4 adds
  an opt-in Quartz path behind `--real-cursor` / `--real-left-button` (via
  `pyobjc-framework-quartz==11.1`); it imports Quartz lazily and only ever
  calls cursor-move (`CGWarpMouseCursorPosition`) and the left button
  (`kCGEventLeftMouseDown`/`Up`).  No right-click, scroll, keyboard, or global
  hooks.  The button is explicitly DOWN/UP-managed so it is never stuck.
  `pyautogui` is not used.
- **Minimal logging.** Technical metrics only (FPS, latency, errors); no
  frame data or personally identifying information.
- **Pinned supply chain.** Exact dependency versions live in `uv.lock`;
  the model file has a pinned SHA256.

## Project Layout

```
src/holocontrol/
    main.py              entry point + frame loop + pinch calibration CLI
    config.py            tunables (single fixed profile for Phase 1)
    stats.py             FPS / latency measurement (pure)
    gestures/            pinch state machine + calibration pipeline (Phase 2/2.5)
    cursor/              virtual cursor pipeline, pure & platform-independent (Phase 3)
        anchor.py        palm-center anchor (wrist + 4 MCP centroid)
        mapping.py       active camera region -> virtual screen mapping
        filters.py       One Euro Filter + dead zone
        motion.py        linear / accelerated velocity gain shaping
        controller.py    hand selection, ownership, freeze, pipeline orchestration
        types.py         value types + click-target panel + virtual drag demo
    platform/            OS input layer (Phase 4: real cursor movement + left button)
        base.py          output interface + screen mapping + arming gate (pure)
        button.py        left-button Up/Down state machine, click/hold/drag (pure)
        macos_cursor.py  Quartz/CGEvent backend (move + left button, lazy import)
    vision/
        camera.py        latest-frame-only threaded capture
        hand_tracker.py  MediaPipe Hand Landmarker wrapper
        landmarks.py     data types + pure coordinate helpers
        debug_view.py    OpenCV overlay rendering (+ virtual cursor visuals)
        model_store.py   hash-pinned model cache/download
    pinch_profile.json   persisted pinch thresholds (ENTER/EXIT/LOCAL_GAP)
tests/                   pure-logic unit tests (no camera needed)
reference/               READ-ONLY third-party reference (gitignored)
```
