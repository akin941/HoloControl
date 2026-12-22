"""Looks for fire and smoke in single pictures -- optional, off by default.

MediaPipe's image embedder describes each part of the picture in numbers; a
small network trained for this project (``fire_head.npz``) judges them. How it
is trained: scripts/train_fire_head.py. How good it is:
docs/superpowers/specs/2026-12-22-fire-watch-design.md.

Pictures stay in memory; what comes out is a score per kind and a box.
"""

from __future__ import annotations

import hashlib
import io
from importlib import resources
from pathlib import Path

import numpy as np

from holocontrol.environment import Box
from holocontrol.fire import KINDS, FireLook
from holocontrol.vision import model_store

HEAD_FILE = "fire_head.npz"
HEAD_SHA256 = "2765ab19a173914385f5b2214081d6b135a19b15feb2518d128550126f8f92c9"

_SIZE = 224

#: The whole picture, and nine half-size parts that overlap by half, so that a
#: small flame is large in at least one of them. The head was trained on these.
TILES: tuple[Box, ...] = (
    Box(0.0, 0.0, 1.0, 1.0),
    *(Box(x, y, x + 0.5, y + 0.5) for y in (0.0, 0.25, 0.5) for x in (0.0, 0.25, 0.5)),
)


class FireHead:
    """The trained part: standardize, one hidden layer, a score per kind."""

    def __init__(self, data: bytes | None = None) -> None:
        if data is None:
            data = resources.files("holocontrol.vision").joinpath(HEAD_FILE).read_bytes()
            if hashlib.sha256(data).hexdigest() != HEAD_SHA256:
                raise RuntimeError(f"{HEAD_FILE} is damaged: reinstall the package")
        with np.load(io.BytesIO(data), allow_pickle=False) as saved:
            self._mean, self._scale = saved["mean"], saved["scale"]
            self._w1, self._b1 = saved["w1"].astype(np.float32), saved["b1"]
            self._w2, self._b2 = saved["w2"].astype(np.float32), saved["b2"]
            self.thresholds = dict(zip(KINDS, saved["thresholds"].tolist(), strict=True))

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """(parts, features) to (parts, kinds), each 0 to 1."""
        hidden = np.maximum((embeddings - self._mean) / self._scale @ self._w1 + self._b1, 0.0)
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(hidden @ self._w2 + self._b2, -30, 30))))


class PartEmbedder:
    """Describes every tile of a picture in numbers."""

    def __init__(self, model_path: Path | None = None) -> None:
        import mediapipe as mp

        self._mp = mp
        path = model_path or model_store.ensure_model(model_store.IMAGE_EMBEDDER)
        self._embedder = mp.tasks.vision.ImageEmbedder.create_from_options(
            mp.tasks.vision.ImageEmbedderOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                l2_normalize=False,
                quantize=False,
            )
        )

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray:
        """(tiles, features)"""
        return np.stack([self._embed_one(part) for part in parts(frame_bgr)])

    def _embed_one(self, part_rgb: np.ndarray) -> np.ndarray:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=part_rgb)
        return np.asarray(self._embedder.embed(image).embeddings[0].embedding, dtype=np.float32)

    def close(self) -> None:
        self._embedder.close()


class FireClassifier:
    def __init__(self, model_path: Path | None = None) -> None:
        self._head = FireHead()
        self._embedder = PartEmbedder(model_path)

    def look(self, frame_bgr: np.ndarray) -> FireLook:
        return judge(self._head, self._embedder.embed(frame_bgr))

    def close(self) -> None:
        self._embedder.close()


def parts(frame_bgr: np.ndarray) -> list[np.ndarray]:
    """The tiles as RGB pictures of the embedder's size."""
    import cv2

    h, w = frame_bgr.shape[:2]
    out = []
    for tile in TILES:
        y0, x0 = int(tile.y0 * h), int(tile.x0 * w)
        part = frame_bgr[y0 : max(y0 + 2, int(tile.y1 * h)), x0 : max(x0 + 2, int(tile.x1 * w))]
        small = cv2.resize(part, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA)
        out.append(np.ascontiguousarray(small[:, :, ::-1]))
    return out


def judge(head: FireHead, embeddings: np.ndarray) -> FireLook:
    """The most suspicious tile decides, per kind."""
    scores = head.scores(embeddings)
    if not np.isfinite(scores).all():
        raise ValueError("the fire model gave no valid scores")
    best = scores.argmax(axis=0)
    top = {kind: float(scores[best[k], k]) for k, kind in enumerate(KINDS)}
    signs = frozenset(kind for kind in KINDS if top[kind] >= head.thresholds[kind])
    where = {kind: TILES[best[k]] for k, kind in enumerate(KINDS) if kind in signs}
    return FireLook(top, signs, where)
