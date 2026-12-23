"""MediaPipe Face Landmarker wrapper (T29) -- optional, off by default.

Privacy rules for this module, enforced in code, not just promised:

1. Off by default. Callers only ever construct this class when the
   ``face_tracking`` capability is on, which itself requires explicit
   confirmation (T26's ``NEEDS_CONFIRMATION``).
2. Numbers only, never an image. ``FaceReading`` carries derived scalars;
   nothing here writes a frame to disk or a log.
3. Not persisted by default. Trace recording of face values requires a
   separate ``--trace-face`` flag on top of ``--trace`` (enforced in
   ``app/loop.py`` / ``trace.py``, not here).
4. Visible whenever active. Every surface that shows session state (the
   debug overlay, the HUD, the terminal status line, the web page) must show
   when this tracker is running; that wiring lives in ``app/loop.py``.
5. Never drives input. This module has no reference to ``Session``, the
   gesture engine, or the cursor/button/platform packages, and never will --
   the face reading only ever flows into ``SessionFrame.face`` for display,
   proven by a test that a ``Session`` given a face reading makes byte-
   identical decisions to one given ``None``.

Detection runs at a fraction of the camera rate (``FACE_DETECT_EVERY_N_FRAMES``):
expressions change over hundreds of milliseconds, so running a three-stage
face pipeline on every frame would cost the frame rate the hand path
actually needs for nothing.  On a skipped frame the tracker returns the
previous reading with ``stale_frames`` incremented; after
``FACE_MAX_STALE_FRAMES`` with no fresh detection, ``present`` goes False
rather than continuing to report a face that may no longer be there.

Deliberately does NOT store the 478 face landmarks anywhere: nothing
downstream needs per-vertex face geometry, and not keeping it is the
cheapest possible way to keep the privacy promise.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from holocontrol import config
from holocontrol.vision import model_store

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceReading:
    present: bool
    blendshapes: dict[str, float]
    """52 named ARKit-style coefficients, each 0..1. Never landmarks."""
    head_yaw: float
    """Degrees. See _matrix_to_euler_degrees for the assumed sign
    convention -- NOT yet verified against a real camera."""
    head_pitch: float
    head_roll: float
    eye_openness_left: float
    """Derived convenience: 1 - eyeBlinkLeft, so 1.0 = fully open."""
    eye_openness_right: float
    detection_score: float
    stale_frames: int
    """0 on a frame with a fresh detection; increments on frames the face
    model was skipped (rate limiting) or briefly lost the face."""
    head_at: tuple[float, float, float] | None = None
    """Where the head is, centimetres from the camera: right in the unmirrored picture,
    up, and away from it. Only for drawing (the holographic desktop); not in the trace.
    From MediaPipe's face geometry, which assumes a usual camera: about right, no more."""


_EMPTY_READING = FaceReading(
    present=False,
    blendshapes={},
    head_yaw=0.0,
    head_pitch=0.0,
    head_roll=0.0,
    eye_openness_left=0.0,
    eye_openness_right=0.0,
    detection_score=0.0,
    stale_frames=0,
)


class FaceRateLimiter:
    """Pure bookkeeping for T29's rate limiting and staleness, independent
    of MediaPipe so it is directly testable with no camera and no model.

    ``FaceTracker`` delegates to this; the mediapipe-touching branch of
    ``process()`` is skipped entirely when ``should_detect()`` is False, so
    that path needs no fake -- it never runs.
    """

    def __init__(
        self,
        detect_every_n_frames: int = config.FACE_DETECT_EVERY_N_FRAMES,
        max_stale_frames: int = config.FACE_MAX_STALE_FRAMES,
    ) -> None:
        self._detect_every_n = max(1, int(detect_every_n_frames))
        self._max_stale = max(0, int(max_stale_frames))
        self._frame_count = 0
        self._last_reading: FaceReading = _EMPTY_READING

    def should_detect(self) -> bool:
        """Advances the frame counter; True on every Nth call."""
        self._frame_count += 1
        return self._frame_count % self._detect_every_n == 0

    def skip(self) -> FaceReading:
        """Call when ``should_detect()`` was False: age the held reading."""
        self._last_reading = replace(
            self._last_reading, stale_frames=self._last_reading.stale_frames + 1
        )
        return self._age_out_if_stale()

    def no_face_detected(self) -> FaceReading:
        """Call when detection ran but found no face this frame."""
        return self.skip()

    def record_reading(self, reading: FaceReading) -> FaceReading:
        """Call with a fresh detection; resets staleness to 0."""
        self._last_reading = reading
        return reading

    def _age_out_if_stale(self) -> FaceReading:
        if self._last_reading.present and self._last_reading.stale_frames > self._max_stale:
            self._last_reading = replace(self._last_reading, present=False)
        return self._last_reading


def _matrix_to_euler_degrees(matrix: np.ndarray) -> tuple[float, float, float]:
    """Decompose a 4x4 (or 3x3) rotation into (pitch, yaw, roll) degrees.

    Assumes the rotation submatrix R satisfies R = Rz(roll) @ Ry(yaw) @
    Rx(pitch) applied to column vectors (v' = R @ v) -- the same per-axis,
    right-handed convention as ``holocontrol.synthetic``'s
    ``_rotate_x``/``_rotate_y``/``_rotate_z`` (X=pitch, Y=yaw, Z=roll).

    Sign convention as derived from that decomposition: this has NOT been
    verified against a real detected face turning left/right/up/down --
    only the math is tested (round-tripped against a synthetically built
    rotation matrix). Confirming which physical direction is positive needs
    the T29 camera checklist; do not trust the sign without that check.
    """
    r = np.asarray(matrix)[:3, :3]
    sy = max(-1.0, min(1.0, -float(r[2, 0])))
    yaw = math.degrees(math.asin(sy))
    pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
    roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return pitch, yaw, roll


def _matrix_to_place(matrix: np.ndarray) -> tuple[float, float, float] | None:
    """MediaPipe's metric space is right-handed, in centimetres, with the camera at the
    origin looking along -z. ``None`` for what cannot be somebody at a desk."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m[:3, 3]).all():
        return None
    x, y, z = (float(v) for v in m[:3, 3])
    return (x, y, -z) if 15.0 <= -z <= 300.0 else None


class FaceTracker:
    """Optional face-landmark/expression tracker.

    Constructing this class loads the face_landmarker model (a few hundred
    ms); callers should only do so once the ``face_tracking`` capability is
    confirmed on, and should log/show that load rather than block silently.
    """

    def __init__(
        self,
        min_detection_confidence: float = config.FACE_MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.FACE_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = config.FACE_MIN_TRACKING_CONFIDENCE,
        detect_every_n_frames: int = config.FACE_DETECT_EVERY_N_FRAMES,
        max_stale_frames: int = config.FACE_MAX_STALE_FRAMES,
        model_path: Path | None = None,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is not installed. Run: uv sync (see README)"
            ) from exc

        resolved_path = (
            model_store.ensure_model(model_store.FACE_LANDMARKER)
            if model_path is None
            else model_path
        )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._limiter = FaceRateLimiter(detect_every_n_frames, max_stale_frames)
        logger.info("face landmarker ready")

    @property
    def name(self) -> str:
        return "face"

    def process(self, frame_bgr: np.ndarray, t_ms: int) -> FaceReading:
        """Run detection every Nth call; otherwise return the held reading
        with ``stale_frames`` incremented (never None -- always a reading,
        possibly ``present=False``)."""
        if not self._limiter.should_detect():
            return self._limiter.skip()

        import mediapipe as mp

        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, t_ms)

        if not result.face_landmarks:
            return self._limiter.no_face_detected()

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                blendshapes[category.category_name] = float(category.score)

        head_yaw = head_pitch = head_roll = 0.0
        head_at = None
        if result.facial_transformation_matrixes:
            head_pitch, head_yaw, head_roll = _matrix_to_euler_degrees(
                result.facial_transformation_matrixes[0]
            )
            head_at = _matrix_to_place(result.facial_transformation_matrixes[0])

        eye_openness_left = 1.0 - blendshapes.get("eyeBlinkLeft", 0.0)
        eye_openness_right = 1.0 - blendshapes.get("eyeBlinkRight", 0.0)

        reading = FaceReading(
            present=True,
            blendshapes=blendshapes,
            head_yaw=head_yaw,
            head_pitch=head_pitch,
            head_roll=head_roll,
            eye_openness_left=eye_openness_left,
            eye_openness_right=eye_openness_right,
            detection_score=1.0,
            stale_frames=0,
            head_at=head_at,
        )
        return self._limiter.record_reading(reading)

    def close(self) -> None:
        self._landmarker.close()
