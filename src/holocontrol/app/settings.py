"""User settings, loaded from settings.toml with config.py as the defaults.

Only the values a user would reasonably change live here.  Everything else
stays in config.py, where each constant carries the measurement that produced
it -- those are engineering decisions, not preferences.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from holocontrol import config
from holocontrol.app.paths import ensure_dirs, profiles_dir, settings_path
from holocontrol.gestures.calibration import (
    CalibrationProfile,
    profile_from_json,
    profile_to_json,
)


@dataclass(frozen=True)
class Settings:
    camera_device: int = config.CAMERA_DEVICE
    mirror_preview: bool = True
    preferred_hand: str = config.CURSOR_PREFERRED_HAND
    anchor_mode: str = config.CURSOR_ANCHOR_MODE

    base_gain: float = config.CURSOR_BASE_GAIN
    points_per_unit: float = config.CURSOR_REAL_POINTS_PER_UNIT

    double_click_window_seconds: float = config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS
    pinch_lock_ms: float = config.CURSOR_PINCH_LOCK_MS
    drag_slop_points: float = config.CURSOR_DRAG_SLOP_POINTS

    active_profile: str | None = None
    """Profile name under profiles/, without the .json suffix."""

    def validate(self) -> list[str]:
        """Return a list of problems; an empty list means the settings are usable."""
        problems: list[str] = []

        if self.camera_device < 0:
            problems.append(f"camera_device must be >= 0, got {self.camera_device}")

        if self.preferred_hand not in ("LEFT", "RIGHT"):
            problems.append(
                f"preferred_hand must be 'LEFT' or 'RIGHT', got {self.preferred_hand!r}"
            )

        valid_anchors = ("PALM_CENTER", "INDEX_MCP", "INDEX_MCP_HYBRID")
        if self.anchor_mode not in valid_anchors:
            problems.append(
                f"anchor_mode must be one of {valid_anchors}, got {self.anchor_mode!r}"
            )

        for key, value in (
            ("base_gain", self.base_gain),
            ("points_per_unit", self.points_per_unit),
            ("double_click_window_seconds", self.double_click_window_seconds),
            ("pinch_lock_ms", self.pinch_lock_ms),
            ("drag_slop_points", self.drag_slop_points),
        ):
            if not (isinstance(value, (int, float)) and value > 0 and value == value):
                problems.append(
                    f"{key} must be a finite positive number, got {value!r}"
                )

        if not (0.2 <= self.double_click_window_seconds <= 2.0):
            problems.append(
                f"double_click_window_seconds must be between 0.2 and 2.0, "
                f"got {self.double_click_window_seconds}"
            )

        return problems


def _defaults_dict() -> dict[str, Any]:
    return {
        "camera_device": config.CAMERA_DEVICE,
        "mirror_preview": True,
        "preferred_hand": config.CURSOR_PREFERRED_HAND,
        "anchor_mode": config.CURSOR_ANCHOR_MODE,
        "base_gain": config.CURSOR_BASE_GAIN,
        "points_per_unit": config.CURSOR_REAL_POINTS_PER_UNIT,
        "double_click_window_seconds": config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS,
        "pinch_lock_ms": config.CURSOR_PINCH_LOCK_MS,
        "drag_slop_points": config.CURSOR_DRAG_SLOP_POINTS,
        "active_profile": None,
    }


def load(path: Path | None = None) -> tuple[Settings, list[str]]:
    """Load settings, falling back to defaults for anything missing or invalid.

    Never raises: a broken settings file yields the defaults plus a list of
    warnings, because a typo in a config file must not stop the user
    controlling their computer.
    """
    path = path or settings_path()
    defaults = _defaults_dict()
    warnings: list[str] = []

    if not path.exists():
        warnings.append(f"no settings.toml at {path} (using defaults)")
        return Settings(), warnings

    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        warnings.append(f"settings.toml is not valid TOML: {exc} (using defaults)")
        return Settings(), warnings

    # Apply loaded values, keeping defaults for missing keys
    for key in defaults:
        if key in data:
            defaults[key] = data[key]

    # Report unknown keys
    for key in data:
        if key not in defaults:
            warnings.append(f"unknown key in settings.toml: {key!r} (ignored)")

    settings = Settings(**defaults)
    validation_warnings = settings.validate()
    if validation_warnings:
        warnings.extend(validation_warnings)
        return Settings(), warnings

    return settings, warnings


def write_default(path: Path) -> None:
    """Write a commented settings.toml with the current defaults."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# HoloControl settings\n"
        "# Delete a line to use the built-in default.\n"
        "\n"
        f"camera_device = {config.CAMERA_DEVICE}\n"
        "mirror_preview = true\n"
        f'preferred_hand = "{config.CURSOR_PREFERRED_HAND}"\n'
        f'anchor_mode = "{config.CURSOR_ANCHOR_MODE}"\n'
        "\n"
        "# Cursor feel\n"
        f"base_gain = {config.CURSOR_BASE_GAIN}\n"
        f"points_per_unit = {config.CURSOR_REAL_POINTS_PER_UNIT}\n"
        "\n"
        "# Click behaviour\n"
        f"double_click_window_seconds = {config.CURSOR_DOUBLE_CLICK_WINDOW_SECONDS}\n"
        f"pinch_lock_ms = {config.CURSOR_PINCH_LOCK_MS}\n"
        f"drag_slop_points = {config.CURSOR_DRAG_SLOP_POINTS}\n"
        "\n"
        '# active_profile = "my-camera"  # a file in profiles/\n'
    )
    path.write_text(content, encoding="utf-8")


# --- Profile management ----------------------------------------------------


def _safe_profile_name(name: str) -> bool:
    """Return True if name contains only safe filename characters."""
    return all(c.isalnum() or c in "-_" for c in name) and len(name) > 0


def list_profiles() -> list[str]:
    """Names of the profiles in profiles/, sorted."""
    ensure_dirs()
    dir_path = profiles_dir()
    if not dir_path.exists():
        return []
    names = [p.stem for p in dir_path.glob("*.json") if p.is_file()]
    return sorted(names)


def load_profile(name: str) -> CalibrationProfile:
    """Load profiles/<name>.json.  Raises FileNotFoundError with the list of
    available names, so the error message is actionable."""
    if not _safe_profile_name(name):
        raise ValueError(f"profile name {name!r} contains unsafe characters")

    ensure_dirs()
    path = profiles_dir() / f"{name}.json"
    if not path.exists():
        available = list_profiles()
        raise FileNotFoundError(
            f"profile {name!r} not found in {profiles_dir()}. "
            f"Available: {available if available else '(none)'}"
        )
    return profile_from_json(path.read_text(encoding="utf-8"))


def save_profile(name: str, profile: CalibrationProfile) -> Path:
    """Write profiles/<name>.json and return the path."""
    if not _safe_profile_name(name):
        raise ValueError(f"profile name {name!r} contains unsafe characters")

    ensure_dirs()
    path = profiles_dir() / f"{name}.json"
    json_text = profile_to_json(profile)
    path.write_text(json_text, encoding="utf-8")
    return path
