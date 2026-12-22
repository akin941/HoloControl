"""Depth from a single image: Depth Anything V2 Small, on ONNX Runtime.

The result is *not* metres until it is multiplied by the camera's calibration
(``spatial/calibration.py``); uncalibrated it reads about 1.6 times too far.

ONNX Runtime is an optional extra, pinned to a version without telemetry. Any
other version is refused, because newer official builds send usage data to
Microsoft by default and this project promises not to use the network.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from holocontrol import config
from holocontrol.vision import model_store

AUDITED_ONNXRUNTIME = "1.27.0"

_PATCH = 14  # the model takes multiples of this
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def check_runtime() -> None:
    """Raise a readable error unless the audited ONNX Runtime is installed."""
    from importlib.metadata import PackageNotFoundError, version

    install = "Run: uv sync --extra dev --extra spatial (needs macOS 14 or newer)"
    try:
        installed = version("onnxruntime")
    except PackageNotFoundError:
        raise RuntimeError(f"onnxruntime is not installed. {install}") from None
    if installed != AUDITED_ONNXRUNTIME:
        raise RuntimeError(
            f"onnxruntime {installed} has not been checked for telemetry; "
            f"{AUDITED_ONNXRUNTIME} has. {install}"
        )


def input_size(height: int, width: int) -> tuple[int, int]:
    """The model input for a frame: its shape, near the configured pixel count."""
    scale = math.sqrt(config.SPATIAL_DEPTH_INPUT_PIXELS / (height * width))
    return (
        max(_PATCH, round(height * scale / _PATCH) * _PATCH),
        max(_PATCH, round(width * scale / _PATCH) * _PATCH),
    )


class DepthEstimator:
    def __init__(self, model_path: Path | None = None) -> None:
        check_runtime()
        # Before the import: this is what stops the client in builds that have
        # one, should the version check above ever be loosened.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        import onnxruntime as ort

        if ort.__version__ != AUDITED_ONNXRUNTIME:  # another package under the same name
            raise RuntimeError(f"onnxruntime {ort.__version__} has not been checked for telemetry")

        path = model_path or model_store.ensure_model(model_store.DEPTH_INDOOR)
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.SPATIAL_DEPTH_THREADS
        # Idle threads must sleep, not spin: the hand tracker needs the cores.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Uncalibrated depth along the view axis, smaller than the frame."""
        import cv2

        height, width = input_size(*frame_bgr.shape[:2])
        small = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
        rgb = small[:, :, ::-1].astype(np.float32) / 255.0
        image = np.ascontiguousarray(((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None])
        return np.asarray(self._session.run(None, {"pixel_values": image})[0][0])

    def close(self) -> None:
        del self._session
