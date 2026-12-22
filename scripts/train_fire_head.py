"""Train the fire watch's head (src/holocontrol/vision/fire_head.npz).

    uv run python scripts/train_fire_head.py DATASET [--limit N] [--out FILE]

DATASET holds ``train``, ``val`` and ``test``, each with ``images`` and
``labels`` in YOLO format, class 0 smoke and class 1 fire, as in D-Fire
(https://github.com/gaiasd/DFireDataset). An empty label file means neither.
Add your own pictures there to teach it a new place. Takes about ten minutes on
four cores. Pictures are only read; the result holds none of them.

After replacing the shipped file, put the printed SHA-256 into
``vision/fire_classifier.py``.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from holocontrol.fire import KINDS
from holocontrol.vision import model_store
from holocontrol.vision.fire_classifier import TILES, FireHead, PartEmbedder

LABEL = {"1": KINDS.index("fire"), "0": KINDS.index("smoke")}
HIDDEN, EPOCHS, BATCH, RATE, DECAY, DROPOUT = 128, 12, 512, 1.5e-3, 1e-4, 0.3
#: Share of validation pictures with neither that may be flagged, per kind. Smoke
#: is harder to see, so it gets a little more room.
FALSE_SHARE = {"fire": 0.005, "smoke": 0.01}

_embedder: PartEmbedder | None = None


def _open_embedder() -> None:
    global _embedder
    _embedder = PartEmbedder()


def _describe(image: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Per tile its features, and per kind 1 (there), 0 (not) or -1 (a sliver)."""
    frame = cv2.imread(str(image))
    if frame is None or _embedder is None:
        return None
    truth = np.zeros((len(TILES), len(KINDS)), dtype=np.int8)
    labels = image.parent.parent / "labels" / f"{image.stem}.txt"
    for line in labels.read_text().splitlines() if labels.exists() else ():
        kind, cx, cy, w, h = line.split()[:5]
        x0, y0 = float(cx) - float(w) / 2, float(cy) - float(h) / 2
        x1, y1 = x0 + float(w), y0 + float(h)
        for i, tile in enumerate(TILES):
            wide = min(tile.x1, x1) - max(tile.x0, x0)
            high = min(tile.y1, y1) - max(tile.y0, y0)
            if wide <= 0 or high <= 0:
                continue
            of_box = wide * high / max(1e-9, (x1 - x0) * (y1 - y0))
            of_tile = wide * high / ((tile.x1 - tile.x0) * (tile.y1 - tile.y0))
            clear = 1 if of_box > 0.3 or of_tile > 0.05 else -1
            truth[i, LABEL[kind]] = max(truth[i, LABEL[kind]], clear)
    return _embedder.embed(frame).astype(np.float16), truth


def load(split: Path, limit: int) -> tuple[np.ndarray, np.ndarray]:
    images = sorted((split / "images").iterdir())
    order = np.random.default_rng(0).permutation(len(images))[: limit or None]
    with ProcessPoolExecutor(4, initializer=_open_embedder) as pool:
        found = pool.map(_describe, [images[i] for i in order], chunksize=32)
        pairs = [pair for pair in found if pair is not None]
    print(f"{split.name}: {len(pairs)} pictures", flush=True)
    return np.stack([p[0] for p in pairs]).astype(np.float32), np.stack([p[1] for p in pairs])


def train(features: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """One hidden layer, Adam, cosine rate. Rare kinds weigh more, slivers nothing."""
    random = np.random.default_rng(0)
    x_all = features.reshape(-1, features.shape[2])
    y_all = truth.reshape(-1, len(KINDS))
    mean, scale = x_all.mean(axis=0), x_all.std(axis=0) + 1e-6
    x_all = (x_all - mean) / scale
    there = (y_all > 0).mean(axis=0)
    weight = np.where(y_all > 0, np.sqrt(0.25 / np.maximum(there, 1e-3)), 1.0) * (y_all >= 0)
    size = x_all.shape[1]
    net = [
        random.normal(0, np.sqrt(2 / size), (size, HIDDEN)), np.zeros(HIDDEN),
        random.normal(0, 0.01, (HIDDEN, len(KINDS))), np.zeros(len(KINDS)),
    ]
    net = [part.astype(np.float32) for part in net]
    first = [np.zeros_like(part) for part in net]
    second = [np.zeros_like(part) for part in net]
    step = 0
    for epoch in range(EPOCHS):
        rate = RATE * 0.5 * (1 + np.cos(np.pi * epoch / EPOCHS))
        order = random.permutation(len(x_all))
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            x = x_all[rows]
            raw = x @ net[0] + net[1]
            keep = (random.random(raw.shape) > DROPOUT) / (1 - DROPOUT)
            hidden = np.maximum(raw, 0) * keep
            guess = 1 / (1 + np.exp(-np.clip(hidden @ net[2] + net[3], -30, 30)))
            error = (guess - (y_all[rows] > 0)) * weight[rows] / len(rows)
            back = (error @ net[2].T) * keep * (raw > 0)
            slopes = [
                x.T @ back + DECAY * net[0], back.sum(axis=0),
                hidden.T @ error + DECAY * net[2], error.sum(axis=0),
            ]
            step += 1
            for i, slope in enumerate(slopes):
                first[i] = 0.9 * first[i] + 0.1 * slope
                second[i] = 0.999 * second[i] + 0.001 * slope**2
                net[i] = (
                    net[i] - rate * (first[i] / (1 - 0.9**step))
                    / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
                ).astype(np.float32)
        print(f"round {epoch + 1} of {EPOCHS}", flush=True)
    return {
        "mean": mean.astype(np.float32), "scale": scale.astype(np.float32),
        "w1": net[0].astype(np.float16), "b1": net[1],
        "w2": net[2].astype(np.float16), "b2": net[3],
        "thresholds": np.zeros(len(KINDS), dtype=np.float32),
    }


def _save(path: Path, parts: dict[str, np.ndarray]) -> FireHead:
    with path.open("wb") as file:
        np.savez_compressed(file, **parts)
    return FireHead(path.read_bytes())


def _top(head: FireHead, features: np.ndarray) -> np.ndarray:
    return np.stack([head.scores(picture).max(axis=0) for picture in features])


def main() -> None:
    parser = argparse.ArgumentParser(description="train the fire watch's head")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, default=Path("fire_head.npz"))
    parser.add_argument("--limit", type=int, default=0, help="pictures per split, for a trial")
    args = parser.parse_args()
    model_store.ensure_model(model_store.IMAGE_EMBEDDER)

    parts = train(*load(args.dataset / "train", args.limit))
    head = _save(args.out, parts)
    features, truth = load(args.dataset / "val", args.limit)
    empty = ~(truth[:, 0] != 0).any(axis=1)
    scores = _top(head, features)[empty]
    parts["thresholds"] = np.array(
        [np.quantile(scores[:, k], 1 - FALSE_SHARE[kind]) for k, kind in enumerate(KINDS)],
        dtype=np.float32,
    )
    head = _save(args.out, parts)

    features, truth = load(args.dataset / "test", args.limit)
    seen = truth[:, 0] != 0
    flagged = _top(head, features) >= parts["thresholds"]
    for k, kind in enumerate(KINDS):
        print(
            f"{kind}: found {flagged[seen[:, k], k].mean():.1%} of {seen[:, k].sum()}, "
            f"false on {flagged[~seen.any(axis=1), k].mean():.1%} of {(~seen.any(axis=1)).sum()}"
        )
    print(f"{args.out}: sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
