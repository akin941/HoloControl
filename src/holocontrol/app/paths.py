"""Where HoloControl keeps its files on this machine.

Everything user-specific lives under Application Support; nothing is written
into the repository.  The model cache stays where it is (~/.cache/holocontrol)
because it is a downloaded artifact rather than user data.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

APP_NAME = "HoloControl"


def support_dir() -> Path:
    """~/Library/Application Support/HoloControl, honouring an override."""
    override = os.environ.get("HOLOCONTROL_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / APP_NAME


def settings_path() -> Path:
    return support_dir() / "settings.toml"


def profiles_dir() -> Path:
    return support_dir() / "profiles"


def control_token_path() -> Path:
    """Where the control server's per-run token is written (T27), mode 600."""
    return support_dir() / "control-token"


def intent_socket_path() -> Path:
    """Where other programs on this computer can listen (app/intent_socket.py)."""
    return support_dir() / "intents.sock"


def distance_calibration_path() -> Path:
    """One correction number per camera (spatial/calibration.py)."""
    return support_dir() / "distance_calibration.json"


def desk_layout_path() -> Path:
    """Where things were on the holographic desktop (app/desk_layout.py)."""
    return support_dir() / "desk_layout.json"


def default_desk_folder() -> Path:
    """Notes and pictures for the holographic desktop, unless ``--desk`` names another
    folder. Made if it is not there, so that things can be put into it."""
    folder = support_dir() / "desk"
    with contextlib.suppress(OSError):
        folder.mkdir(parents=True, exist_ok=True)
    return folder


def ensure_dirs() -> None:
    """Create the directories if they do not exist.  Safe to call repeatedly."""
    profiles_dir().mkdir(parents=True, exist_ok=True)
