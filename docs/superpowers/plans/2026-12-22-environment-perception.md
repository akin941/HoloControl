# Environment Perception Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect, track and report people, animals and vehicles, without touching hand control.

**Architecture:** A pure tracker (`environment.py`) turns detections into objects and events. A MediaPipe wrapper (`vision/object_detector.py`) produces the detections. `app/environment_runtime.py` runs the detector on its own thread and is the only thing the frame loop talks to.

**Tech Stack:** Python 3.12, MediaPipe 0.10.21 Object Detector, EfficientDet-Lite0.

**Spec:** `docs/superpowers/specs/2026-12-22-environment-perception-design.md`

## Global Constraints

- No new dependency; `mediapipe` stays `0.10.21`.
- Off by default; enabling needs confirmation; turning off never does.
- No image is written anywhere. No environment field in the trace.
- `Session`, `gestures/`, `cursor/`, `platform/` never import environment code.
- `environment.py` holds no clock; time is passed in.
- All thresholds in `config.py`, each with its derivation.

## Review Focus

- The model download fails or the detector crashes: hand control continues, the switch goes off, the reason is visible (Task 2).
- The switch is turned off while a detection is running: the loop does not wait, and no late result appears (Task 2).
- One object flickers between names or drops out briefly: one track, no false "left" (Task 1).
- The preview is mirrored: boxes sit on the objects, not opposite them (Tasks 1 and 3).
- A looped or restarted clip makes time go backwards: detection continues (Tasks 1 and 2).

---

### Task 1: Pure tracker

**Files:** Create `src/holocontrol/environment.py`, `tests/test_environment.py`; modify `config.py`.

**Produces:**
- `LABEL_GROUPS: dict[str, str]` (detector label -> `person` / `animal` / `vehicle`)
- `Box(x0, y0, x1, y1)` normalized, with `area`, `iou(other)`, `mirrored()`
- `Detection(label, score, box)`
- `EnvironmentObject(id, label, group, score, box, age_seconds)`
- `EnvironmentEvent(kind, id, label, group, t, duration_seconds)`, kind `entered` / `left`
- `EnvironmentSnapshot(objects)` with `counts`, `mirrored()`
- `EnvironmentTracker.update(detections, t) -> tuple[EnvironmentSnapshot, list[EnvironmentEvent]]`

- [ ] Write failing tests: confirmation, single-frame ghost, weak detection keeps but never starts a track, dropout bridged, left with duration, two people keep their numbers, label vote, duplicate boxes merged, unknown label ignored, time going backwards, mirroring, no clock, import ban.
- [ ] Run `uv run pytest tests/test_environment.py -q`; expect an import failure.
- [ ] Implement; rerun; expect all to pass. Commit.

### Task 2: Detector and runtime

**Files:** Create `vision/object_detector.py`, `app/environment_runtime.py`, `tests/test_environment_runtime.py`; modify `vision/model_store.py`.

**Consumes:** Task 1's types.
**Produces:**
- `ObjectDetector().detect(frame_bgr) -> list[Detection]`, `.close()`
- `EnvironmentRuntime(detector_factory=None, *, synchronous=False)` with `set_enabled(bool)`, `submit(frame, t)`, `poll() -> EnvironmentView`, `close()`
- `EnvironmentView(status, snapshot, events, error, detect_ms)`, status `off` / `loading` / `running` / `failed`

- [ ] Write failing tests: factory runs only when enabled and off the caller's thread; a busy detector never blocks `submit`; interval respected; failure on load and on detect; no late result after switching off; synchronous mode deterministic; frame copied; `close()` idempotent.
- [ ] Implement; tests pass. Commit.

### Task 3: Wiring

**Files:** Modify `capabilities.py`, `app/cli.py`, `app/loop.py`, `app/headless.py`, `vision/debug_view.py`, `platform/macos_hud.py`, `server/page.py`, `server/http_server.py` (doc); create `tests/test_environment_wiring.py`.

**Produces:** `Capability.ENVIRONMENT = "environment"`, `--environment`, telemetry key `environment`, `environment_active` arguments on the HUD and status line.

- [ ] Write failing tests: default off, confirmation needed, web page asks for it, overlay draws a box in the right half for a mirrored object, status line shows it, and a run on an image folder logs an "entered" event.
- [ ] Implement; full suite, ruff and mypy pass. Commit.

### Task 4: Documentation and review

- [ ] Update `README.md`, `CHANGELOG.md`, `CLAUDE.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`.
- [ ] Run the real model end to end on sample images.
- [ ] Review with `input-safety-reviewer`; fix findings; push.
