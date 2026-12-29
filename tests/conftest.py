"""Shared by all tests."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def short_path():
    """An empty folder with a short name. Where a socket is may take 104 letters on macOS, and
    ``tmp_path`` alone takes more than that there."""
    folder = Path(tempfile.mkdtemp(prefix="holo", dir="/tmp"))
    yield folder
    shutil.rmtree(folder, ignore_errors=True)
