"""The owner's notes and pictures for the holographic desktop: one folder, only read.

Nothing in it is written, changed, logged or sent anywhere. Only files directly in the
folder count, no folders in it.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import threading
import time
import unicodedata
import warnings
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

NOTES = (".txt", ".md")
PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
UNREADABLE = (".heic", ".heif")
"""What an iPhone makes, and OpenCV cannot read."""
_MOST_FILES = 500
_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")  # those of PICTURES
_LARGEST_NOTE, _LARGEST_PICTURE = 200_000, 60_000_000
"""Bytes."""
_MOST_PIXELS = 60_000_000
"""A small file can unpack to gigabytes. A telephone's largest photograph has 48 million."""
_MOST_ENTRIES = 5000
_LONGEST_SIDE = 1280
_LOOK_AGAIN_SECONDS = 2.0


class Picture(NamedTuple):
    name: str
    image: np.ndarray | None
    """``None``: it cannot be read, or not yet."""
    at: int
    many: int
    loading: bool = False


class DeskFiles:
    """Asked in every frame, and never waits: a disk can be slow, and a file may still
    have to come from iCloud. So a thread of its own looks and reads. Without
    ``on_thread`` everything is done when asked, for tests."""

    def __init__(self, folder: Path, *, on_thread: bool = False) -> None:
        self.folder = folder
        self.unreadable = 0
        self._looked_at: float | None = None
        self._notes: list[tuple[str, str]] = []
        self._pictures: list[Path] = []
        self._text: dict[Path, tuple[float, str]] = {}
        self._wanted: Path | None = None
        self._read: tuple[Path, float, np.ndarray | None] | None = None
        self._changed = threading.Condition()
        self._closed = False
        self._thread: threading.Thread | None = None
        if on_thread:
            self._thread = threading.Thread(target=self._run, name="desk-files", daemon=True)
            self._thread.start()

    # -- for the one who draws ---------------------------------------------

    def look(self, t: float) -> None:
        if self._thread is None and (
            self._looked_at is None or not 0.0 <= t - self._looked_at < _LOOK_AGAIN_SECONDS
        ):
            self._looked_at = t
            self._look()

    def notes(self) -> list[tuple[str, str]]:
        """Name and text of each."""
        return self._notes

    def picture(self, number: int) -> Picture | None:
        pictures = self._pictures
        if not pictures:
            return None
        i = number % len(pictures)
        path = pictures[i]
        if self._wanted != path:
            with self._changed:
                self._wanted = path
                self._changed.notify()
        if self._thread is None:
            self._fetch()
        read = self._read
        here = read is not None and read[0] == path
        return Picture(
            _whole(path.stem), read[2] if read is not None and here else None, i, len(pictures),
            loading=not here,
        )

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify()

    # -- for the thread ----------------------------------------------------

    def _run(self) -> None:
        looked_at = -math.inf
        while True:
            try:
                if time.monotonic() - looked_at >= _LOOK_AGAIN_SECONDS:
                    self._look()
                    looked_at = time.monotonic()
                wanted = self._wanted
                self._fetch()
            except Exception as exc:  # whatever is wrong with a file, the desk goes on
                logger.warning("the desk's folder: %s", type(exc).__name__)
                wanted = self._wanted
            with self._changed:
                if not self._closed and self._wanted == wanted:
                    self._changed.wait(_LOOK_AGAIN_SECONDS)
                if self._closed:
                    return

    def _look(self) -> None:
        try:
            with os.scandir(self.folder) as entries:
                found = [
                    Path(e.path) for e in itertools.islice(entries, _MOST_ENTRIES)
                    if not e.name.startswith(".") and _is_file(e)
                ]
        except OSError:
            found = []
        found.sort(key=lambda p: p.name.lower())
        notes = [p for p in found if p.suffix.lower() in NOTES][:_MOST_FILES]
        self._pictures = [p for p in found if p.suffix.lower() in PICTURES][:_MOST_FILES]
        self.unreadable = sum(p.suffix.lower() in UNREADABLE for p in found)
        self._text = {p: text for p, text in self._text.items() if p in notes}
        out = []
        for path in notes:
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
        if out != self._notes:
            self._notes = out

    def _fetch(self) -> None:
        path = self._wanted
        if path is None:
            return
        try:
            changed = path.stat().st_mtime
        except OSError:
            self._read = (path, -1.0, None)
            return
        if self._read is None or self._read[:2] != (path, changed):
            self._read = (path, changed, _read(path))


def _is_file(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_file()
    except OSError:  # a link that points at itself, say
        return False


def _whole(text: str) -> str:
    """macOS keeps the names of files with their accents apart from the letters."""
    return unicodedata.normalize("NFC", text)


def _read(path: Path) -> np.ndarray | None:
    try:
        size = path.stat().st_size
        if size > _LARGEST_PICTURE:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # its own warning about large ones
            # Reads only the first few bytes. Pillow knows some fifty formats, and most of
            # its security flaws are in the rare ones: none of those is even tried.
            with Image.open(path, formats=_FORMATS) as unopened:
                if unopened.width * unopened.height > _MOST_PIXELS:
                    return None
        # Large photographs are read at half or a quarter at once: that is faster.
        how = cv2.IMREAD_REDUCED_COLOR_4 if size > 6_000_000 else (
            cv2.IMREAD_REDUCED_COLOR_2 if size > 1_500_000 else cv2.IMREAD_COLOR
        )
        picture = cv2.imdecode(np.fromfile(path, dtype=np.uint8), how)
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        logger.warning("a picture for the desk cannot be read: %s", type(exc).__name__)
        return None
    if picture is None:
        return None
    share = _LONGEST_SIDE / max(picture.shape[:2])
    if share < 1.0:
        picture = cv2.resize(picture, None, fx=share, fy=share, interpolation=cv2.INTER_AREA)
    return picture
