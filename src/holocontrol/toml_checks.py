"""Checks shared by the hand-written TOML files (rigs, simulator scenarios).

Every mistake is refused with the place and the name of the setting.
"""

from __future__ import annotations

import math
from typing import Any


class TomlError(ValueError):
    """A setting cannot be used. The message says which and why."""


def table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TomlError(f"{where} must be a table")
    return dict(value)


def number(settings: dict[str, Any], key: str, default: float, where: str) -> float:
    value = settings.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TomlError(f"{where}: {key} must be a number")
    return float(value)


def reject_unknown(settings: dict[str, Any], known: tuple[str, ...], where: str) -> None:
    for key in settings:
        if key not in known:
            raise TomlError(f"{where}: unknown setting {key!r} (known: {', '.join(known)})")
