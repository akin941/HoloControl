"""JSONL session trace recorder.

One line per camera frame, holding only numbers derived from hand landmarks
plus the decisions each pipeline stage made.  A trace is enough to replay a
session offline (see holocontrol.replay), which is how gesture bugs get
diagnosed instead of guessed at.

Privacy: camera images must never reach this module.  ``_assert_json_safe``
rejects bytes and array-like objects, so an attempt to log a frame fails
loudly at the first write instead of silently producing a file full of pixels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.gestures.types import CalibrationProfile

TRACE_VERSION = 1

# Values are rounded before writing: five decimals is far below landmark
# noise and roughly halves the file size.
_ROUND = 5

# A long session must not fill the disk.  At ~3 KB per frame and 30 fps a
# trace grows about 5 MB per minute, so 200 MB is roughly 40 minutes.
DEFAULT_MAX_MB = 200.0


class TraceError(RuntimeError):
    """Raised when a value that is not plain JSON data is written."""


def _assert_json_safe(value: Any, path: str = "record") -> None:
    """Reject anything that is not plain JSON data.

    Explicitly rejects bytes and objects with a ``shape`` attribute (numpy
    arrays, OpenCV frames), which is how an accidental image write is caught.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise TraceError(f"{path}: binary data must never be written to a trace")
    if hasattr(value, "shape"):
        raise TraceError(f"{path}: array-like data (possible image) rejected")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TraceError(f"{path}: dict keys must be strings")
            _assert_json_safe(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{i}]")
        return
    raise TraceError(f"{path}: unsupported type {type(value).__name__}")


def _round_floats(value: Any) -> Any:
    """Recursively round floats so traces stay small and diffable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return round(value, _ROUND)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v) for v in value]
    return value


def points_to_list(points) -> list[list[float]]:
    """Serialize a tuple of Point3D into a plain nested list."""
    return [[float(p.x), float(p.y), float(p.z)] for p in points]


class TraceWriter:
    """Append-only JSONL writer with a size cap and a privacy guard."""

    def __init__(
        self,
        path: str | Path,
        *,
        header: dict[str, Any] | None = None,
        max_mb: float = DEFAULT_MAX_MB,
    ) -> None:
        self.path = Path(path)
        self._fh = self.path.open("w", encoding="utf-8")
        self._max_bytes = int(max_mb * 1024 * 1024)
        self._bytes_written = 0
        self._frames_written = 0
        self.stopped_reason: str | None = None

        record: dict[str, Any] = {
            "v": TRACE_VERSION,
            "type": "header",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if header:
            record.update(header)
        self._write_record(record)

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def write_frame(self, record: dict[str, Any]) -> None:
        """Write one frame record.  Silently stops once the cap is reached."""
        if self.stopped_reason is not None:
            return
        payload = dict(record)
        payload["v"] = TRACE_VERSION
        payload["type"] = "frame"
        self._write_record(payload)
        self._frames_written += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals -------------------------------------------------------

    def _write_record(self, record: dict[str, Any]) -> None:
        _assert_json_safe(record)
        line = json.dumps(_round_floats(record), separators=(",", ":"))
        encoded = len(line) + 1
        if self._bytes_written + encoded > self._max_bytes:
            self.stopped_reason = "size cap reached"
            return
        self._fh.write(line + "\n")
        self._bytes_written += encoded


def build_frame_record(
    *,
    seq: int,
    t: float,
    dt: float,
    fps: float,
    hands,
    readings,
    cursor,
    real_frame=None,
    button=None,
    interaction=None,
    face=None,
) -> dict[str, Any]:
    """Assemble one frame record from the pipeline objects.

    ``hands`` are the RAW (unmirrored) hands as fed to the gesture engine;
    the header records whether the preview was mirrored, so a replay can
    reproduce the cursor path exactly.
    """
    hand_records = [
        {
            "handedness": h.handedness,
            "score": float(h.score),
            "points": points_to_list(h.points),
            "world": points_to_list(h.world_landmarks) if h.world_landmarks else None,
        }
        for h in hands
    ]

    gesture_records = {
        label: {
            "pose": r.pose.value,
            "pose_instant": r.pose_instant.value,
            "fist_now": bool(r.fist_now),
            "tip_pinch": bool(r.tip_pinch),
            "action": r.action.value,
            "pinch_state": r.pinch_state,
            "contact_2d": float(r.pinch_contact_2d),
            "local_gap": float(r.thumb_index_local_gap),
            "support_3d": float(r.pinch_support_3d),
            "fist_veto": bool(r.fist_veto),
            "contact_3d": None if r.pinch_contact_3d is None else float(r.pinch_contact_3d),
            "reach_3d": None if r.index_reach_3d is None else float(r.index_reach_3d),
            "hold_rescued_3d": bool(r.pinch_hold_rescued_3d),
            "end_reason": r.pinch_end_reason,
        }
        for label, r in readings.items()
    }

    cursor_record = {
        "control_hand": cursor.control_hand,
        "movement_state": cursor.movement_state,
        "suppress_reason": cursor.suppress_reason,
        "cursor_dx": float(cursor.cursor_dx),
        "cursor_dy": float(cursor.cursor_dy),
        "hand_dx": float(cursor.hand_dx),
        "hand_dy": float(cursor.hand_dy),
        "gain": float(cursor.gain),
        "velocity": float(cursor.velocity),
        "position": [cursor.position.x, cursor.position.y] if cursor.position else None,
        "clutch_state": cursor.clutch_state,
        "outlier_count": int(cursor.outlier_count),
        "hand_switch_count": int(cursor.hand_switch_count),
    }

    record: dict[str, Any] = {
        "seq": int(seq),
        "t": float(t),
        "dt": float(dt),
        "fps": float(fps),
        "hands": hand_records,
        "gestures": gesture_records,
        "cursor": cursor_record,
    }

    if real_frame is not None:
        record["output"] = {
            "state": real_frame.output_state.value,
            "armed": bool(real_frame.armed),
            "emit": bool(real_frame.emit),
            "delta_points": list(real_frame.delta_points),
            "position_points": list(real_frame.position_points),
        }
    if button is not None:
        record["button"] = button
    if interaction is not None:
        record["interaction"] = interaction
    if face is not None:
        # T29: numbers only, and only ever reached when the caller has
        # BOTH --trace and --trace-face -- the default trace never calls
        # build_frame_record with a face argument at all, so there is no
        # "off" branch here to get wrong; the field is simply absent.
        record["face"] = {
            "present": bool(face.present),
            "blendshapes": {k: float(v) for k, v in face.blendshapes.items()},
            "head_yaw": float(face.head_yaw),
            "head_pitch": float(face.head_pitch),
            "head_roll": float(face.head_roll),
            "eye_openness_left": float(face.eye_openness_left),
            "eye_openness_right": float(face.eye_openness_right),
            "detection_score": float(face.detection_score),
            "stale_frames": int(face.stale_frames),
        }

    return record


_CONFIG_IN_HEADER = (
    "CURSOR_BASE_GAIN",
    "CURSOR_MIN_GAIN",
    "CURSOR_MAX_GAIN",
    "CURSOR_RELATIVE_SCALE",
    "CURSOR_DEAD_ZONE",
    "CURSOR_REAL_POINTS_PER_UNIT",
    "CURSOR_ANCHOR_MODE",
    "PINCH_ACTION_CONFIRM_FRAMES",
    "PINCH_HOLD_EXIT_CONFIRM_FRAMES",
    "PINCH_INDEX_ARM_FRAMES",
    "PINCH_INDEX_CONFIRM_FRAMES",
    "PINCH_INDEX_CLICK_EXIT_FRAMES",
    "PINCH_INDEX_CLICK_RELEASE_FRAMES",
    "CURSOR_FIST_CLUTCH_CONFIRM_FRAMES",
    "CURSOR_FIST_FAST_CONFIRM_FRAMES",
    "CURSOR_FIST_CLOSING_WINDOW_FRAMES",
    "CURSOR_DOUBLE_CLICK_WINDOW_SECONDS",
    "CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS",
    "CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS",
)


def trace_header(profile: CalibrationProfile | None, **flags: bool) -> dict[str, Any]:
    """What a replay has to know about the session: how the hand was read, and with which
    ``flags`` (``mirror``, ``two_hands``, ``real_cursor``, ...)."""
    return {
        **{name: bool(value) for name, value in flags.items()},
        "profile": None if profile is None else {
            "contact_enter_2d": profile.contact_enter_2d,
            "contact_exit_2d": profile.contact_exit_2d,
            "local_gap_enter": profile.local_gap_enter,
            # The pose thresholds decide FIST (the clutch) and pinch blocking, so replay
            # needs them to match.
            "min_pose_score": profile.min_pose_score,
            "pose_min_margin": profile.pose_min_margin,
        },
        "config": {name: getattr(config, name) for name in _CONFIG_IN_HEADER},
    }
