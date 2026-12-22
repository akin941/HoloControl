"""One correction number per camera, so that model depth becomes real metres.

The depth model gets proportions right but not the overall scale, which also
depends on the lens. Someone stands at known distances; true distance divided
by reported distance is the correction.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from holocontrol import config
from holocontrol.spatial.rig import CameraConfig


class CalibrationError(ValueError):
    """The samples or the saved file cannot be trusted. The message says why."""


@dataclass(frozen=True)
class DistanceCalibration:
    scale: float
    """Multiply the model's depth by this."""
    disagreement: float
    """Relative spread between the samples; 0 is perfect."""


def scale_from_samples(samples: list[tuple[float, float]]) -> DistanceCalibration:
    """``samples`` are (true metres, metres the model reported)."""
    if len(samples) < 2:
        raise CalibrationError("two distances are needed, so that a mistake can be noticed")
    if any(not math.isfinite(v) or v <= 0 for pair in samples for v in pair):
        raise CalibrationError("a distance could not be measured")
    ratios = [true / reported for true, reported in samples]
    scale = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    disagreement = max(ratios) / min(ratios) - 1.0
    if disagreement > config.SPATIAL_CALIBRATION_MAX_DISAGREEMENT:
        raise CalibrationError(
            f"the measurements disagree by {disagreement:.0%}: check both distances and repeat"
        )
    _check(scale)
    return DistanceCalibration(scale, disagreement)


def _check(scale: float) -> None:
    low, high = config.SPATIAL_SCALE_RANGE
    if not low <= scale <= high:
        raise CalibrationError(f"a correction of {scale:.2f} is not plausible ({low} to {high})")


@dataclass(frozen=True)
class CameraCalibration:
    scale: float
    device: int
    """The camera index it was measured on; another camera needs its own."""


def load_calibrations(path: Path) -> dict[str, CameraCalibration]:
    """Saved corrections by camera name; empty if nothing was saved yet."""
    if not path.exists():
        return {}
    try:
        saved = {
            str(name): CameraCalibration(float(entry["scale"]), int(entry["device"]))
            for name, entry in json.loads(path.read_text())["cameras"].items()
        }
        for calibration in saved.values():
            _check(calibration.scale)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CalibrationError(f"{path} is damaged ({exc}); calibrate again") from exc
    return saved


def save_calibration(path: Path, camera: str, calibration: CameraCalibration) -> Path | None:
    """Save one camera's correction and keep the others.

    A damaged file is moved aside rather than overwritten; its new place is
    returned so that the user can be told.
    """
    moved = None
    try:
        saved = load_calibrations(path)
    except CalibrationError:
        saved, moved = {}, path.with_suffix(".damaged.json")
        os.replace(path, moved)
    saved[camera] = calibration
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    cameras = {n: {"scale": round(c.scale, 4), "device": c.device} for n, c in saved.items()}
    tmp.write_text(json.dumps({"cameras": cameras}, indent=2, sort_keys=True))
    os.replace(tmp, path)
    return moved


def usable_scales(
    cameras: Iterable[CameraConfig], saved: dict[str, CameraCalibration]
) -> tuple[dict[str, float], dict[str, str]]:
    """Scale by camera name, and why each other camera has none.

    A camera whose device is not known (a recording is playing) is trusted by
    name.
    """
    scales: dict[str, float] = {}
    reasons: dict[str, str] = {}
    for camera in cameras:
        found = saved.get(camera.name)
        command = f"run holocontrol --distance-calibrate {camera.name}"
        if found is None:
            reasons[camera.name] = command
        elif camera.device is not None and camera.device != found.device:
            reasons[camera.name] = (
                f"calibrated on camera {found.device}, now on {camera.device}: {command}"
            )
        else:
            scales[camera.name] = found.scale
    return scales, reasons
