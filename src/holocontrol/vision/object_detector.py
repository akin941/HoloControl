"""MediaPipe Object Detector wrapper -- optional, off by default.

Uses the detector already inside the pinned mediapipe wheel, so it adds no
dependency. Frames are read in memory only; what comes out is labels, scores
and boxes.

Detection runs on RAW (unmirrored) frames, like the hand tracker, and in
IMAGE mode: each frame stands alone (tracking is ``environment.py``'s job),
which also avoids VIDEO mode's demand for ever-increasing timestamps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from holocontrol import config
from holocontrol.environment import LABEL_GROUPS, Box, Detection
from holocontrol.vision import model_store

logger = logging.getLogger(__name__)


def detections_from_result(result: Any, *, width: int, height: int) -> list[Detection]:
    """Convert a MediaPipe result (pixel boxes) to normalized, clipped boxes."""
    detections = []
    for item in result.detections:
        if not item.categories:
            continue
        best = item.categories[0]
        b = item.bounding_box
        detections.append(
            Detection(
                str(best.category_name),
                float(best.score),
                Box(
                    _clip(b.origin_x / width),
                    _clip(b.origin_y / height),
                    _clip((b.origin_x + b.width) / width),
                    _clip((b.origin_y + b.height) / height),
                ),
            )
        )
    return detections


def _clip(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class ObjectDetector:
    def __init__(self, model_path: Path | None = None) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("mediapipe is not installed. Run: uv sync (see README)") from exc

        resolved_path = (
            model_store.ensure_model(model_store.OBJECT_DETECTOR)
            if model_path is None
            else model_path
        )
        self._mp = mp
        self._detector = mp.tasks.vision.ObjectDetector.create_from_options(
            mp.tasks.vision.ObjectDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                score_threshold=config.ENVIRONMENT_KEEP_SCORE,
                max_results=config.ENVIRONMENT_MAX_DETECTIONS,
                category_allowlist=list(LABEL_GROUPS),
            )
        )
        logger.info("object detector ready")

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        return detections_from_result(self._detector.detect(image), width=width, height=height)

    def close(self) -> None:
        self._detector.close()
