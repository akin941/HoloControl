"""MediaPipe Hand Landmarker wrapper.

MediaPipe is imported lazily inside __init__ so that importing this module
(and the whole holocontrol.vision package) works without the heavy CV stack
-- which keeps unit tests of pure modules fast and dependency-light.

Detection runs on RAW (unmirrored) frames: MediaPipe's handedness model is
trained on unmirrored images, and landmarks are mirrored at display time via
landmarks.mirror_x.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from holocontrol import config
from holocontrol.vision import model_store
from holocontrol.vision.landmarks import Hand, Point3D, normalize_handedness

logger = logging.getLogger(__name__)


class HandTracker:
    def __init__(
        self,
        num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        model_path: Path | None = None,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is not installed. Run: uv sync (see README)"
            ) from exc

        resolved_path = model_store.ensure_model() if model_path is None else model_path
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        logger.info("hand landmarker ready num_hands=%d", num_hands)

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> list[Hand]:
        """Run detection on one BGR frame; returns every detected hand."""
        import mediapipe as mp

        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, t_ms)

        hands: list[Hand] = []
        for i, lm_list in enumerate(result.hand_landmarks):
            points = tuple(Point3D(lm.x, lm.y, lm.z) for lm in lm_list)
            world_points: tuple[Point3D, ...] | None = None
            if (
                hasattr(result, "hand_world_landmarks")
                and result.hand_world_landmarks
                and i < len(result.hand_world_landmarks)
                and result.hand_world_landmarks[i]
            ):
                wlm = result.hand_world_landmarks[i]
                world_points = tuple(Point3D(wl.x, wl.y, wl.z) for wl in wlm)
            handedness_raw: str | None = None
            score = 0.0
            if i < len(result.handedness) and result.handedness[i]:
                category = result.handedness[i][0]
                handedness_raw = category.category_name
                score = float(category.score)
            label = normalize_handedness(handedness_raw)
            if label is None:
                logger.warning("unparseable handedness %r; skipping hand", handedness_raw)
                continue
            hands.append(Hand(points=points, handedness=label, score=score,
                              world_landmarks=world_points))
        return hands

    def close(self) -> None:
        self._landmarker.close()
