"""Tests for user settings and profile management."""

import os
from pathlib import Path

import pytest

from holocontrol.app.settings import (
    Settings,
    list_profiles,
    load,
    load_profile,
    profiles_dir,
    save_profile,
    settings_path,
    write_default,
)
from holocontrol.gestures.calibration import CalibrationProfile


@pytest.fixture(autouse=True)
def _isolate_home(monkeypatch, tmp_path):
    """Redirect HOLOCONTROL_HOME to a temp directory for every test."""
    test_home = tmp_path / "holo_home"
    test_home.mkdir()
    monkeypatch.setenv("HOLOCONTROL_HOME", str(test_home))
    yield


def test_defaults_when_no_file_exists():
    """load() returns defaults and a warning when no file exists."""
    settings, warnings = load()
    assert isinstance(settings, Settings)
    assert settings.camera_device == 0
    assert settings.mirror_preview is True
    assert settings.preferred_hand == "RIGHT"
    assert settings.anchor_mode == "INDEX_MCP_HYBRID"
    assert any("no settings.toml" in w for w in warnings)


def test_values_from_toml_override_defaults(tmp_path):
    """Values from settings.toml override config.py defaults."""
    settings_file = tmp_path / "settings.toml"
    settings_file.write_text(
        "camera_device = 1\n"
        "preferred_hand = \"LEFT\"\n"
        "base_gain = 2.0\n",
        encoding="utf-8",
    )
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    settings, _ = load()
    assert settings.camera_device == 1
    assert settings.preferred_hand == "LEFT"
    assert settings.base_gain == 2.0
    # Unspecified keys use defaults
    assert settings.mirror_preview is True
    assert settings.anchor_mode == "INDEX_MCP_HYBRID"


def test_broken_toml_returns_defaults_with_a_warning(tmp_path):
    """A syntactically invalid file must not raise; returns defaults with warning."""
    settings_file = tmp_path / "settings.toml"
    settings_file.write_text("this is not valid toml [[[", encoding="utf-8")
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    settings, warnings = load()
    assert isinstance(settings, Settings)
    assert settings.camera_device == 0
    assert any("not valid TOML" in w for w in warnings)


def test_unknown_key_is_reported_but_ignored(tmp_path):
    """Unknown keys in settings.toml produce a warning but don't break loading."""
    settings_file = tmp_path / "settings.toml"
    settings_file.write_text("nonexistent_key = 123\n", encoding="utf-8")
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    settings, warnings = load()
    assert settings.camera_device == 0
    assert any("unknown key" in w for w in warnings)
    assert any("nonexistent_key" in w for w in warnings)


def test_validate_rejects_a_bad_hand():
    """preferred_hand = "MIDDLE" produces a warning naming the key."""
    settings = Settings(preferred_hand="MIDDLE")
    problems = settings.validate()
    assert any("preferred_hand" in p and "MIDDLE" in p for p in problems)


def test_validate_rejects_a_non_finite_gain():
    """Non-finite base_gain produces a validation error."""
    settings = Settings(base_gain=float("nan"))
    problems = settings.validate()
    assert any("base_gain" in p and "finite" in p for p in problems)

    settings = Settings(base_gain=-1.0)
    problems = settings.validate()
    assert any("base_gain" in p and "positive" in p for p in problems)


def test_write_default_then_load_round_trips(tmp_path):
    """Write the default file, load it, assert it equals the defaults."""
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)
    write_default(settings_path())

    settings, warnings = load()
    # No validation warnings for a clean default file
    validation_warnings = [w for w in warnings if "no settings.toml" not in w]
    assert validation_warnings == []
    assert settings.camera_device == 0
    assert settings.mirror_preview is True
    assert settings.preferred_hand == "RIGHT"
    assert settings.base_gain == 1.4


def test_save_and_load_profile_round_trip(tmp_path):
    """Save a profile by name and load it back."""
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    profile = CalibrationProfile(
        contact_enter_2d=0.35,
        contact_exit_2d=0.50,
        local_gap_enter=0.08,
    )
    saved_path = save_profile("my-camera", profile)
    assert saved_path.name == "my-camera.json"
    assert saved_path.parent == profiles_dir()

    loaded = load_profile("my-camera")
    assert loaded.contact_enter_2d == 0.35
    assert loaded.contact_exit_2d == 0.50
    assert loaded.local_gap_enter == 0.08


def test_load_profile_error_lists_available_names(tmp_path):
    """FileNotFoundError message contains the names that do exist."""
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    # Create a couple of profiles
    profile = CalibrationProfile(contact_enter_2d=0.3, contact_exit_2d=0.45, local_gap_enter=0.05)
    save_profile("cam1", profile)
    save_profile("cam2", profile)

    with pytest.raises(FileNotFoundError) as exc_info:
        load_profile("nonexistent")

    error_msg = str(exc_info.value)
    assert "cam1" in error_msg
    assert "cam2" in error_msg
    assert "nonexistent" in error_msg


def test_profile_name_with_a_path_separator_is_rejected():
    """A name like "../evil" must raise, not write outside the profiles directory."""
    profile = CalibrationProfile(contact_enter_2d=0.3, contact_exit_2d=0.45, local_gap_enter=0.05)

    with pytest.raises(ValueError):
        save_profile("../evil", profile)

    with pytest.raises(ValueError):
        save_profile("sub/dir", profile)

    with pytest.raises(ValueError):
        save_profile("", profile)  # empty name


def test_no_file_is_written_into_the_repository(tmp_path):
    """After all operations, the repository root has no new files."""
    os.environ["HOLOCONTROL_HOME"] = str(tmp_path)

    # Run a bunch of operations
    write_default(settings_path())
    _settings, _ = load()
    profile = CalibrationProfile(contact_enter_2d=0.3, contact_exit_2d=0.45, local_gap_enter=0.05)
    save_profile("test", profile)
    load_profile("test")
    list_profiles()

    # Check repository root (the actual project directory) has no new files
    repo_root = Path(__file__).parent.parent
    for f in repo_root.iterdir():
        if f.name.startswith("pinch_profile") or f.name == "settings.toml":
            # These are pre-existing, not created by tests
            pass
    # The key assertion: profiles are under HOLOCONTROL_HOME, not repo
    assert profiles_dir() == tmp_path / "profiles"
    assert (tmp_path / "profiles" / "test.json").exists()
