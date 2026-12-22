"""Model file management with pinned integrity verification.

MediaPipe model weights are not bundled with the package. This module is
the ONLY place allowed to fetch them, for any modality (T29 added a second
model, face_landmarker, alongside the original hand_landmarker).

Security design:

* Every model's URL and expected SHA256 are hard-pinned in the ``MODELS``
  table below. Each hash was computed once at development time from an
  HTTPS download of the official Google URL and is reviewed like source
  code -- see the per-entry comment for how and when.
* A cached file is verified against its pinned hash BEFORE first use. A
  mismatch means corruption or tampering: the file is deleted and an error
  is raised. The application never runs against unverified weights.
* Downloads stream through a temp file and are hash-checked BEFORE being
  moved into place, so a partial download can never be mistaken for a valid
  cache entry.
* This module is HoloControl's ONLY first-party network access. mediapipe is
  pinned to 0.10.21 (no embedded telemetry; verified in
  docs/reports/PHASE_2_6_REPORT.md).
  The first-party "no runtime network" claim is only made against verified
  dependencies and MUST be re-verified whenever the mediapipe pin changes.
"""

from __future__ import annotations

import hashlib
import logging
import ssl
import threading
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size_bytes: int


# Official Google MediaPipe hand-landmarker model, float16 variant,
# published by the mediapipe-models GCS bucket. Pinned to release "1".
# SHA256 of the exact bytes served by this URL, verified at development
# time (Phase 2 era; predates T29 and is UNCHANGED by it).
HAND_LANDMARKER = ModelSpec(
    key="hand_landmarker",
    filename="hand_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    size_bytes=7_819_105,
)

# T29 (2026-09-13): face-landmarker model, float16 variant, same GCS bucket
# family and release convention as the hand model. The SHA256 and size below
# were obtained by actually downloading the file and measuring it -- never
# invented -- with:
#   curl -sL -o /tmp/face_landmarker.task \
#     https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
#   shasum -a 256 /tmp/face_landmarker.task
#   wc -c /tmp/face_landmarker.task
FACE_LANDMARKER = ModelSpec(
    key="face_landmarker",
    filename="face_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    size_bytes=3_758_596,
)

# Environment perception (2026-12-22): EfficientDet-Lite0 object detector,
# float16 variant, same GCS bucket family and release convention. SHA256 and
# size were measured on a downloaded copy the same way as the face model's.
OBJECT_DETECTOR = ModelSpec(
    key="object_detector",
    filename="efficientdet_lite0.tflite",
    url=(
        "https://storage.googleapis.com/mediapipe-models/object_detector/"
        "efficientdet_lite0/float16/1/efficientdet_lite0.tflite"
    ),
    sha256="4b59100025bea1235a84c1038879a6cccc9f6c49f5e41144e91e74d99e780993",
    size_bytes=7_254_339,
)

# Spatial perception (2026-12-22): Depth Anything V2 Small, metric, indoor
# (Apache-2.0). The authors publish no ONNX file, so this is a community
# export, pinned to one commit. Its output was compared with a second,
# independent export of the same weights (k-okada/depth-anything-v2-metric-
# small-onnx): the largest relative difference was 2e-6.
DEPTH_INDOOR = ModelSpec(
    key="depth_indoor",
    filename="depth_anything_v2_metric_indoor_small.onnx",
    url=(
        "https://huggingface.co/Rishabh12j/depth-anything-v2-metric-indoor-small-ONNX/"
        "resolve/9997d351b740748a0e9d6fa9ccd307a2d7553732/onnx/model.onnx"
    ),
    sha256="c030d091f7bc81d6ae984b932f69cef5a28d1056f6b3993a5cfbd28c298a7ed5",
    size_bytes=99_124_506,
)

# Fire watch (2026-12-22): MobileNetV3 image embedder, float32, same GCS bucket
# family. SHA256 and size measured on a downloaded copy.
IMAGE_EMBEDDER = ModelSpec(
    key="image_embedder",
    filename="mobilenet_v3_large.tflite",
    url=(
        "https://storage.googleapis.com/mediapipe-models/image_embedder/"
        "mobilenet_v3_large/float32/1/mobilenet_v3_large.tflite"
    ),
    sha256="11af3c560dfeed7737cb4c03c23bf52a8403020784192d4dea0b74862a12828d",
    size_bytes=10889458,
)

MODELS: dict[str, ModelSpec] = {
    HAND_LANDMARKER.key: HAND_LANDMARKER,
    FACE_LANDMARKER.key: FACE_LANDMARKER,
    OBJECT_DETECTOR.key: OBJECT_DETECTOR,
    DEPTH_INDOOR.key: DEPTH_INDOOR,
    IMAGE_EMBEDDER.key: IMAGE_EMBEDDER,
}

# Backward-compatible aliases (pre-T29 call sites and any external script
# that imported these names directly keep working unchanged).
MODEL_URL = HAND_LANDMARKER.url
MODEL_SHA256 = HAND_LANDMARKER.sha256
MODEL_SIZE_BYTES = HAND_LANDMARKER.size_bytes

CACHE_DIR = Path.home() / ".cache" / "holocontrol" / "models"
MODEL_PATH = CACHE_DIR / HAND_LANDMARKER.filename

_CHUNK = 1 << 16

_LOCKS: dict[str, threading.Lock] = {}


class ModelIntegrityError(RuntimeError):
    """Raised when the cached or downloaded model fails verification."""


def sha256_of(path: Path) -> str:
    """Streaming SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, spec: ModelSpec) -> None:
    actual = sha256_of(path)
    if actual != spec.sha256:
        raise ModelIntegrityError(
            f"{spec.key} integrity check failed: expected SHA256 {spec.sha256}, got {actual}"
        )


def ensure_model(spec: ModelSpec = HAND_LANDMARKER, cache_dir: Path = CACHE_DIR) -> Path:
    """Return a verified local path to ``spec``'s model file.

    Order of operations:
      1. If a cached copy exists, verify its hash and return it.
      2. Otherwise download over HTTPS into ``<cache_dir>/<name>.<random>.tmp``,
         verify the hash, then atomically rename into place.
    Any failure leaves no usable-looking file behind.
    """
    # One download per file at a time: a second caller (face or environment
    # switched off and on again mid-download) waits, then uses the first one's
    # result. Per file, so one model never holds up another.
    with _LOCKS.setdefault(spec.filename, threading.Lock()):
        return _ensure_model_locked(spec, cache_dir)


def _ensure_model_locked(spec: ModelSpec, cache_dir: Path) -> Path:
    dest = cache_dir / spec.filename
    if dest.exists() and dest.stat().st_size > 0:
        try:
            _verify(dest, spec)
        except ModelIntegrityError:
            dest.unlink(missing_ok=True)
            raise
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    # A name of its own, because the lock does not reach other processes.
    tmp = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")
    logger.info("downloading %s model from %s", spec.key, spec.url)
    try:
        ctx = ssl.create_default_context()
        request = urllib.request.Request(spec.url, method="GET")
        with urllib.request.urlopen(request, context=ctx, timeout=60) as resp, tmp.open("wb") as out:
            while chunk := resp.read(_CHUNK):
                out.write(chunk)
        size = tmp.stat().st_size
        if size != spec.size_bytes:
            raise ModelIntegrityError(
                f"downloaded {spec.key} model has unexpected size {size} "
                f"(expected {spec.size_bytes})"
            )
        _verify(tmp, spec)
        tmp.replace(dest)
    except ModelIntegrityError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"model download failed: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("%s model verified and cached at %s", spec.key, dest)
    return dest
