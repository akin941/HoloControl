"""One correction number per camera, so that model depth becomes real metres.

The depth model gets proportions right but not the overall scale, which also
depends on the lens. Someone stands at known distances; true distance divided
by reported distance is the correction.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from holocontrol import config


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


def load_scales(path: Path) -> dict[str, float]:
    """Saved corrections by camera name; empty if nothing was saved yet."""
    if not path.exists():
        return {}
    try:
        scales = {str(k): float(v) for k, v in json.loads(path.read_text())["scales"].items()}
        for scale in scales.values():
            _check(scale)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise CalibrationError(f"{path} is damaged ({exc}); calibrate again") from exc
    return scales


def save_scale(path: Path, camera: str, scale: float) -> None:
    try:
        scales = load_scales(path)
    except CalibrationError:
        scales = {}
    scales[camera] = round(scale, 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"scales": scales}, indent=2, sort_keys=True))
    os.replace(tmp, path)
