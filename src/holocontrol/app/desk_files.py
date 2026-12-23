"""The owner's notes and pictures for the holographic desktop: one folder, only read.

Nothing in it is written, changed, logged or sent anywhere. Only files directly in the
folder count, no folders in it.
"""

from __future__ import annotations

import logging
import unicodedata
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

NOTES = (".txt", ".md")
PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
UNREADABLE = (".heic", ".heif")
"""What an iPhone makes, and OpenCV cannot read."""
_MOST_FILES = 500
_LARGEST_NOTE, _LARGEST_PICTURE = 200_000, 60_000_000
"""Bytes."""
_LONGEST_SIDE = 1280
_LOOK_AGAIN_SECONDS = 2.0


class DeskFiles:
    """Asked in every frame; looks at the folder only now and then."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._looked_at: float | None = None
        self._notes: list[Path] = []
        self._pictures: list[Path] = []
        self.unreadable = 0
        self._text: dict[Path, tuple[float, str]] = {}
        self._shown: tuple[Path, float, np.ndarray | None] | None = None

    def look(self, t: float) -> None:
        if self._looked_at is not None and 0.0 <= t - self._looked_at < _LOOK_AGAIN_SECONDS:
            return
        self._looked_at = t
        try:
            found = sorted(
                (p for p in self.folder.iterdir() if not p.name.startswith(".") and p.is_file()),
                key=lambda p: p.name.lower(),
            )[:_MOST_FILES]
        except OSError:
            found = []
        self._notes = [p for p in found if p.suffix.lower() in NOTES]
        self._pictures = [p for p in found if p.suffix.lower() in PICTURES]
        self.unreadable = sum(p.suffix.lower() in UNREADABLE for p in found)
        self._text = {p: text for p, text in self._text.items() if p in self._notes}

    def notes(self) -> list[tuple[str, str]]:
        """Name and text of each. Read again when a file has changed."""
        out = []
        for path in self._notes:
            try:
                changed = path.stat().st_mtime
                known = self._text.get(path)
                if known is None or known[0] != changed:
                    with path.open("rb") as file:
                        text = file.read(_LARGEST_NOTE).decode("utf-8", errors="replace")
                    known = self._text[path] = (changed, _whole(text.lstrip("\ufeff")))
                out.append((_whole(path.stem), known[1]))
            except OSError:
                continue  # taken away just now
        return out

    def picture(self, number: int) -> tuple[str, np.ndarray | None, int, int] | None:
        """Name, picture (``None``: it cannot be read), which one it is, and of how many."""
        if not self._pictures:
            return None
        i = number % len(self._pictures)
        path = self._pictures[i]
        try:
            changed = path.stat().st_mtime
        except OSError:
            return _whole(path.stem), None, i, len(self._pictures)
        if self._shown is None or self._shown[:2] != (path, changed):
            self._shown = (path, changed, _read(path))
        return _whole(path.stem), self._shown[2], i, len(self._pictures)


def _whole(text: str) -> str:
    """macOS keeps the names of files with their accents apart from the letters."""
    return unicodedata.normalize("NFC", text)


def _read(path: Path) -> np.ndarray | None:
    try:
        size = path.stat().st_size
        if size > _LARGEST_PICTURE:
            return None
        # Large photographs are read at half or a quarter at once: that is faster.
        how = cv2.IMREAD_REDUCED_COLOR_4 if size > 6_000_000 else (
            cv2.IMREAD_REDUCED_COLOR_2 if size > 1_500_000 else cv2.IMREAD_COLOR
        )
        picture = cv2.imdecode(np.fromfile(path, dtype=np.uint8), how)
    except (OSError, cv2.error) as exc:
        logger.warning("a picture for the desk cannot be read: %s", type(exc).__name__)
        return None
    if picture is None:
        return None
    share = _LONGEST_SIDE / max(picture.shape[:2])
    if share < 1.0:
        picture = cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA)
    return picture
