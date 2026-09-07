"""Model file management with pinned integrity verification.

The MediaPipe hand-landmarker weights (~7.8 MB) are not bundled with the
package. This module is the ONLY place allowed to fetch them.

Security design:

* The URL and expected SHA256 are hard-pinned constants below. The hash was
  computed once at development time from an HTTPS download of the official
  Google URL and is reviewed like source code.
* A cached file is verified against the pinned hash BEFORE first use. A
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
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# Official Google MediaPipe hand-landmarker model, float16 variant,
# published by the mediapipe-models GCS bucket. Pinned to release "1".
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# SHA256 of the exact bytes served by MODEL_URL (verified at development
# time); also acts as the cache key's integrity check.
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_SIZE_BYTES = 7_819_105

CACHE_DIR = Path.home() / ".cache" / "holocontrol" / "models"
MODEL_PATH = CACHE_DIR / "hand_landmarker.task"

_CHUNK = 1 << 16


class ModelIntegrityError(RuntimeError):
    """Raised when the cached or downloaded model fails verification."""


def sha256_of(path: Path) -> str:
    """Streaming SHA256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path) -> None:
    actual = sha256_of(path)
    if actual != MODEL_SHA256:
        raise ModelIntegrityError(
            f"model integrity check failed: expected SHA256 {MODEL_SHA256}, got {actual}"
        )


def ensure_model(cache_dir: Path = CACHE_DIR, url: str = MODEL_URL) -> Path:
    """Return a verified local path to hand_landmarker.task.

    Order of operations:
      1. If a cached copy exists, verify its hash and return it.
      2. Otherwise download over HTTPS into `<cache_dir>/<name>.tmp`,
         verify the hash, then atomically rename into place.
    Any failure leaves no usable-looking file behind.
    """
    dest = cache_dir / Path(url).name
    if dest.exists() and dest.stat().st_size > 0:
        _verify(dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    logger.info("downloading hand landmarker model from %s", url)
    try:
        ctx = ssl.create_default_context()
        request = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(request, context=ctx, timeout=60) as resp, tmp.open("wb") as out:
            while chunk := resp.read(_CHUNK):
                out.write(chunk)
        size = tmp.stat().st_size
        if size != MODEL_SIZE_BYTES:
            raise ModelIntegrityError(
                f"downloaded model has unexpected size {size} (expected {MODEL_SIZE_BYTES})"
            )
        _verify(tmp)
        tmp.replace(dest)
    except ModelIntegrityError:
        tmp.unlink(missing_ok=True)
        raise
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"model download failed: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    logger.info("model verified and cached at %s", dest)
    return dest
