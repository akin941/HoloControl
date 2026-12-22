# Spatial Perception Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fuse any number of cameras, lidars and distance sensors into one obstacle picture; ship it with camera depth.

**Architecture:** `spatial/` is pure and sensor-neutral. `vision/depth_estimator.py` makes depth from an image. `app/spatial_runtime.py` runs cameras on a worker thread and merges readings for the frame loop.

**Tech Stack:** Python 3.12, NumPy, ONNX Runtime 1.27.0 (extra `spatial`), Depth Anything V2 Small.

**Spec:** `docs/superpowers/specs/2026-12-22-spatial-perception-design.md`

## Global Constraints

- `onnxruntime==1.27.0` only, as an extra; the base install works without it.
- Off by default; confirmation to enable; no image written; not in the trace.
- `Session`, `gestures/`, `cursor/`, `platform/`, `app/outputs.py` never import spatial code.
- `spatial/` holds no clock; thresholds live in `config.py` with their derivation.

## Review Focus

- A sensor stops sending: its directions become unknown, never clear (Task 1).
- A lidar reports 0 or NaN (too close, bad ray): not treated as clear (Task 1).
- The floor or ceiling is seen by a camera: not an obstacle (Task 1).
- No calibration yet: no metres shown, and the reason is visible (Task 3).
- One extra camera cannot be opened: the others keep working (Task 3).

### Task 1: Sensor-neutral core

**Files:** Create `src/holocontrol/spatial/{__init__,frames,readings,obstacles}.py`, `tests/test_spatial_core.py`; modify `config.py`.
**Produces:** `Mount`, `CameraView`, `RangeReading`, `from_depth_map`, `from_lidar_scan`, `from_point_cloud`, `from_distance`, `ObstacleMap.add(reading)`, `ObstacleMap.evaluate(t) -> ObstacleSnapshot`.

- [ ] Failing tests, implementation, passing tests, commit.

### Task 2: Rig file, sensor registry, replay, calibration maths

**Files:** Create `spatial/{rig,sensors,calibration}.py`, `tests/test_spatial_rig.py`, `examples/`.
**Produces:** `load_rig(path) -> Rig`, `RangeSensor` protocol (`poll(t)`, `close()`), `register_sensor_type`, `ReplaySensor`, `scale_from_samples`.

- [ ] Failing tests, implementation, passing tests, commit.

### Task 3: Depth model and runtime

**Files:** Create `vision/depth_estimator.py`, `app/background.py`, `app/spatial_runtime.py`, `tests/test_spatial_runtime.py`; modify `app/environment_runtime.py` (share the worker), `vision/model_store.py`, `pyproject.toml`, `uv.lock`, `scripts/cloud_setup.sh`.
**Produces:** `DepthEstimator.estimate(frame) -> ndarray`, `SpatialRuntime` with `set_enabled`, `submit`, `poll(t) -> SpatialView`, `distance_of(box)`, `close`.

- [ ] Failing tests, implementation, passing tests, commit.

### Task 4: Surfaces, calibration command, documentation

**Files:** Modify `capabilities.py`, `app/{cli,loop,headless}.py`, `vision/debug_view.py`, `platform/macos_hud.py`, `server/page.py`, guides; create `app/distance_calibration_cli.py`, `tests/test_spatial_wiring.py`.
**Produces:** `--spatial`, `--rig FILE`, `--distance-calibrate`, `Capability.SPATIAL`.

- [ ] Failing tests, implementation, passing tests, commit.
- [ ] Re-measure the shipped code on the ground-truth photos.
- [ ] `input-safety-reviewer`, fixes, push.
