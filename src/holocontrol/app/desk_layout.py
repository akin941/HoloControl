"""Where things were on the holographic desktop, kept from one time to the next.

Numbers and the panels' own names, in HoloControl's folder: no note, no picture, no file
name. If the file cannot be used the desktop begins in its usual order.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from holocontrol.app.holo_desk import HoloDesk
from holocontrol.logging_setup import log_event

_MOST_BYTES = 100_000


def bring_back(desk: HoloDesk, path: Path) -> bool:
    try:
        with path.open("rb") as file:
            data = json.loads(file.read(_MOST_BYTES))
        if desk.arrange(data):
            return True
        raise ValueError("it does not describe this desktop")
    except FileNotFoundError:
        return False
    except (OSError, ValueError, RecursionError) as exc:
        log_event("output", f"the desktop begins in its usual order: {exc}", level=logging.WARNING)
        return False


def keep(desk: HoloDesk, path: Path) -> None:
    """Whole or not at all: a crash meanwhile leaves the old one."""
    beside = path.with_suffix(".new")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        beside.write_text(json.dumps(desk.arrangement()), encoding="utf-8")
        beside.replace(path)
    except OSError as exc:
        log_event("output", f"where things were could not be kept: {exc}", level=logging.WARNING)
