"""``--distance-calibrate``: turn one camera's model depth into metres.

A person stands at two known distances; the object detector finds them and the
depth inside their box is compared with the truth. Prompts go to the terminal,
so nothing has to be drawn, and no image is kept.
"""

from __future__ import annotations

import contextlib
import statistics
import sys
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from holocontrol.app.paths import distance_calibration_path
from holocontrol.app.spatial_runtime import depth_in_box
from holocontrol.environment import PERSON, Detection
from holocontrol.spatial.calibration import (
    CalibrationError,
    CameraCalibration,
    save_calibration,
    scale_from_samples,
)
from holocontrol.spatial.rig import Rig

DISTANCES = (1.0, 2.0)
SECONDS_TO_WALK = 8
SAMPLES = 8
MIN_SAMPLES = 5
SECONDS_TO_SAMPLE = 20.0


class _Detector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]: ...


class _Estimator(Protocol):
    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray: ...


class _Camera(Protocol):
    def latest(self) -> tuple[np.ndarray | None, float, int]: ...


def person_depth(frame: np.ndarray, detector: _Detector, estimator: _Estimator) -> float | None:
    """Uncalibrated depth of the only person in view.

    With two people it would be a guess which one stands at the marked
    distance, so that frame is not used.
    """
    people = [d for d in detector.detect(frame) if d.label == PERSON and d.score >= 0.5]
    return depth_in_box(estimator.estimate(frame), people[0].box) if len(people) == 1 else None


def measure(
    camera: _Camera,
    detector: _Detector,
    estimator: _Estimator,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Median over several new frames; raises if too few show one person."""
    values: list[float] = []
    last = -1
    deadline = clock() + SECONDS_TO_SAMPLE
    while len(values) < SAMPLES and clock() < deadline:
        frame, _, sequence = camera.latest()
        if frame is None or sequence == last:
            sleep(0.01)
            continue
        last = sequence
        value = person_depth(frame, detector, estimator)
        if value is not None:
            values.append(value)
    if len(values) < MIN_SAMPLES:
        raise CalibrationError(
            "exactly one person must be clearly in view, head to knees if possible"
        )
    return statistics.median(values)


def run_distance_calibrate(rig: Rig, name: str, *, main_device: int) -> int:
    camera_config = next((c for c in rig.cameras if c.name == name or not name), None)
    if camera_config is None:
        names = ", ".join(c.name for c in rig.cameras) or "none"
        print(f"error: no camera named {name!r} in the rig (cameras: {names})", file=sys.stderr)
        return 2
    device = camera_config.device if camera_config.device is not None else main_device
    camera = detector = estimator = None
    try:
        from holocontrol.vision.camera import Camera
        from holocontrol.vision.depth_estimator import DepthEstimator
        from holocontrol.vision.object_detector import ObjectDetector

        print("Loading models (the first time downloads about 106 MB)...")
        estimator, detector = DepthEstimator(), ObjectDetector()
        camera = Camera(device=device)
        print(
            f"Calibrating camera {camera_config.name!r}. Measure from the camera to your "
            "chest with a tape measure, and stay alone in the picture."
        )
        samples = []
        for distance in DISTANCES:
            print(f"\nStand {distance:.0f} m from the camera, facing it.")
            for left in range(SECONDS_TO_WALK, 0, -1):
                print(f"  measuring in {left} s ", end="\r", flush=True)
                time.sleep(1.0)
            print("  hold still...            ")
            samples.append((distance, measure(camera, detector, estimator)))
            print("  done")
        result = scale_from_samples(samples)
        path = distance_calibration_path()
        moved = save_calibration(
            path, camera_config.name, CameraCalibration(result.scale, device)
        )
        if moved is not None:
            print(f"note: the old calibration file was damaged and is now {moved}; "
                  "other cameras need calibrating again")
        print(
            f"\nSaved: camera {camera_config.name!r} x {result.scale:.2f} "
            f"(the two distances agree within {result.disagreement:.0%}) -> {path}\n"
            "Now check it, because two wrong distances can agree with each other: run "
            "--environment --spatial, stand 1.5 m away and compare with the number on your box."
        )
        return 0
    except KeyboardInterrupt:
        print("\nCalibration stopped; nothing was saved.")
        return 1
    except Exception as exc:
        print(f"\nerror: calibration failed, nothing was saved: {exc}", file=sys.stderr)
        return 1
    finally:
        for device_or_model in (camera, detector, estimator):
            if device_or_model is not None:
                with contextlib.suppress(Exception):
                    device_or_model.close()
