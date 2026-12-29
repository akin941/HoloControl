"""Writes any language's letters into a picture. OpenCV itself knows only plain Latin ones.

Every text is drawn once and kept, as the same words come back picture after picture.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Color = tuple[int, int, int]
MOST_LINES = 1000


@lru_cache(maxsize=1)
def _font_file() -> str | None:
    """DejaVu Sans, which comes with matplotlib, which comes with mediapipe."""
    found = importlib.util.find_spec("matplotlib")
    for place in (found.submodule_search_locations or ()) if found is not None else ():
        file = Path(place) / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        if file.exists():
            return str(file)
    return None


@lru_cache(maxsize=32)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    file = _font_file()
    return ImageFont.truetype(file, size) if file else ImageFont.load_default(size)


def width(text: str, size: int) -> int:
    """Pixels ``text`` takes across, in letters ``size`` pixels high."""
    return _width(text, size) if len(text) <= 100 else round(_font(size).getlength(text))


@lru_cache(maxsize=4096)
def _width(text: str, size: int) -> int:
    return round(_font(size).getlength(text))


@lru_cache(maxsize=1024)
def _stamp(text: str, size: int) -> tuple[np.ndarray, int]:
    """How much of each pixel is covered, and how far its top is above the baseline."""
    font = _font(size)
    above, below = round(size * 1.1), round(size * 0.35)
    image = Image.new("L", (max(1, width(text, size) + 4), above + below), 0)
    ImageDraw.Draw(image).text((2, above), text, fill=255, font=font, anchor="ls")
    return np.asarray(image, dtype=np.uint16), above


def write(image: np.ndarray, text: str, at: tuple[int, int], size: int, color: Color) -> None:
    """``at``: left end of the baseline. What does not fit into ``image`` is left out."""
    if not text:
        return
    stamp, above = _stamp(text, max(6, size))
    x, y = at[0] - 2, at[1] - above
    left, top = max(0, -x), max(0, -y)
    part = image[max(0, y) : y + stamp.shape[0], max(0, x) : x + stamp.shape[1]]
    if part.size == 0 or x + stamp.shape[1] <= 0 or y + stamp.shape[0] <= 0:
        return
    cover = stamp[top : top + part.shape[0], left : left + part.shape[1], None]
    part[:] = ((part * (255 - cover) + np.array(color, dtype=np.uint16) * cover) // 255).astype(np.uint8)


@lru_cache(maxsize=512)
def wrapped(text: str, size: int, wide: int) -> tuple[str, ...]:
    """``text`` in lines of at most ``wide`` pixels, broken between words if possible. After
    ``MOST_LINES`` it is cut off: a file without any spaces must not hold up the picture. For
    the same reason nothing longer than ``wide`` letters is measured: none is narrower than a
    pixel."""
    out: list[str] = []
    for paragraph in text.expandtabs(4).splitlines():
        if len(out) >= MOST_LINES:
            out.append("...")
            break
        line = ""
        for word in paragraph.split(" "):
            longer = f"{line} {word}" if line else word
            if len(longer) <= wide and width(longer, size) <= wide:
                line = longer
                continue
            if line:
                out.append(line)
            start = 0
            while len(out) < MOST_LINES:
                rest = word[start : start + wide + 1]
                if len(word) - start <= wide and width(rest, size) <= wide:
                    break
                fits = _fitting(rest, size, wide)
                out.append(rest[:fits])
                start += fits
            line = word[start : start + wide]
            if len(out) >= MOST_LINES:
                break
        out.append(line)
    return (*out[:MOST_LINES], "...") if len(out) > MOST_LINES else tuple(out)


def _fitting(text: str, size: int, wide: int) -> int:
    """How many letters from the first on fit; at least one."""
    low, high = 1, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if width(text[:middle], size) <= wide:
            low = middle
        else:
            high = middle - 1
    return low
