# TASK T14 — User settings file and profile management

## Goal

Right now every tunable is a constant in `config.py` and the calibration
profile is a loose JSON file in the repository root that must be named on the
command line every time. Give the application a real home directory, a
settings file the user can edit, and profile management, so it stops being a
developer script.

Depends on T12.

## Step 1 — Application paths

Create `src/holocontrol/app/paths.py`:

```python
"""Where HoloControl keeps its files on this machine.

Everything user-specific lives under Application Support; nothing is written
into the repository.  The model cache stays where it is (~/.cache/holocontrol)
because it is a downloaded artifact rather than user data.
"""

from __future__ import annotations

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


def ensure_dirs() -> None:
    """Create the directories if they do not exist.  Safe to call repeatedly."""
    profiles_dir().mkdir(parents=True, exist_ok=True)
```

The `HOLOCONTROL_HOME` override exists so tests never touch the real home
directory. Every test in this task must set it via `monkeypatch.setenv`.

## Step 2 — Typed settings

Create `src/holocontrol/app/settings.py`:

```python
"""User settings, loaded from settings.toml with config.py as the defaults.

Only the values a user would reasonably change live here.  Everything else
stays in config.py, where each constant carries the measurement that produced
it -- those are engineering decisions, not preferences.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from holocontrol import config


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


def load(path: Path | None = None) -> tuple[Settings, list[str]]:
    """Load settings, falling back to defaults for anything missing or invalid.

    Never raises: a broken settings file yields the defaults plus a list of
    warnings, because a typo in a config file must not stop the user
    controlling their computer.
    """


def write_default(path: Path) -> None:
    """Write a commented settings.toml with the current defaults."""
```

`validate()` must check at minimum: `camera_device >= 0`,
`preferred_hand in ("LEFT", "RIGHT")`, `anchor_mode` is one of the
`AnchorMode` values, every numeric value is finite and positive, and
`double_click_window_seconds` is between 0.2 and 2.0. Each problem is a
readable sentence naming the key and the offending value.

Use `tomllib` from the standard library for reading. For writing, generate
the file by hand as text — do not add a TOML writer dependency:

```toml
# HoloControl settings
# Delete a line to use the built-in default.

camera_device = 0
mirror_preview = true
preferred_hand = "RIGHT"        # which hand controls the cursor
anchor_mode = "INDEX_MCP_HYBRID"

# Cursor feel
base_gain = 1.4                 # overall sensitivity
points_per_unit = 1600.0        # screen points per unit of hand travel

# Click behaviour
double_click_window_seconds = 0.8
pinch_lock_ms = 150.0           # cursor holds still this long after a pinch starts
drag_slop_points = 8.0          # movement needed before a hold becomes a drag

# active_profile = "my-camera"  # a file in profiles/
```

## Step 3 — Profile management

Add to `src/holocontrol/app/settings.py`:

```python
def list_profiles() -> list[str]:
    """Names of the profiles in profiles/, sorted."""


def load_profile(name: str) -> CalibrationProfile:
    """Load profiles/<name>.json.  Raises FileNotFoundError with the list of
    available names, so the error message is actionable."""


def save_profile(name: str, profile: CalibrationProfile) -> Path:
    """Write profiles/<name>.json and return the path."""
```

Reuse `profile_from_json` / `profile_to_json` from
`holocontrol.gestures.calibration`. Do not write new serialization.

Reject a profile name that is not a safe filename (letters, digits, dash,
underscore only) with a clear error — it becomes a path.

## Step 4 — CLI integration

In `src/holocontrol/app/cli.py`:

1. New flags:

```
--profile NAME        use a named profile from the profiles directory
--list-profiles       print the available profiles and exit
--init-config         write a default settings.toml and exit
--show-config         print the effective settings and where each came from, then exit
```

2. Keep `--pinch-profile PATH` working for an explicit file path; it takes
   precedence over `--profile` and over `active_profile` in the settings.
   Resolution order, which `--show-config` must print:
   `command line > settings.toml > config.py default`.

3. `--save-profile` in calibration mode now accepts either a path (existing
   behaviour, if it contains a separator or ends in `.json`) or a bare name,
   which saves into the profiles directory. Say which one it did.

4. On startup, if `settings.toml` does not exist, do not create it silently.
   Print one line: `no settings.toml (using defaults) — create one with
   --init-config`.

5. Any validation warning from `load()` prints to stderr and the run
   continues with defaults for those keys.

## Step 5 — Migration for the existing profiles

Add `--import-profile PATH NAME` that copies an existing JSON into the
profiles directory under the given name, validating it parses first.

Tell the user in the summary to run:

```bash
uv run holocontrol --import-profile pinch_profile_v2.json my-camera
uv run holocontrol --init-config
```

Do not move or delete the repository-root profile files yourself.

## Step 6 — Tests

Create `tests/test_settings.py`. Every test sets `HOLOCONTROL_HOME` to
`tmp_path` with `monkeypatch.setenv`.

1. `test_defaults_when_no_file_exists` — `load()` returns defaults and no
   warnings.
2. `test_values_from_toml_override_defaults`
3. `test_broken_toml_returns_defaults_with_a_warning` — a syntactically
   invalid file must not raise.
4. `test_unknown_key_is_reported_but_ignored`
5. `test_validate_rejects_a_bad_hand` — `preferred_hand = "MIDDLE"` produces
   a warning naming the key.
6. `test_validate_rejects_a_non_finite_gain`
7. `test_write_default_then_load_round_trips` — write the default file, load
   it, assert it equals the defaults.
8. `test_save_and_load_profile_round_trip`
9. `test_load_profile_error_lists_available_names` — the `FileNotFoundError`
   message contains the names that do exist.
10. `test_profile_name_with_a_path_separator_is_rejected` — `"../evil"` must
    raise, not write outside the profiles directory.
11. `test_no_file_is_written_into_the_repository` — after all of the above,
    assert the repository root has no new files.

## Step 7 — Documentation

Update `README.md` with a short **Configuration** section: where the settings
file lives, how to create it, how to list and select profiles. Update
`CLAUDE.md` with the new commands. Add the change to `CHANGELOG.md`.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
HOLOCONTROL_HOME=/tmp/holo_test uv run holocontrol --init-config
HOLOCONTROL_HOME=/tmp/holo_test uv run holocontrol --show-config
HOLOCONTROL_HOME=/tmp/holo_test uv run holocontrol --list-profiles
cat /tmp/holo_test/settings.toml
```

## DONE WHEN

- [ ] `settings.toml` under Application Support, with `HOLOCONTROL_HOME` for tests
- [ ] A broken or partial settings file never stops the application
- [ ] `--show-config` prints where every effective value came from
- [ ] Profiles are managed by name, with the old `--pinch-profile PATH` intact
- [ ] Eleven tests pass, none of them touching the real home directory
- [ ] Full suite passes

## FORBIDDEN

- Do not add a TOML-writing dependency; generate the file as text.
- Do not move every constant out of `config.py`. Only the ones listed in
  `Settings` are user preferences; the rest carry measurement rationale.
- Do not make a bad settings file fatal.
- Do not write anything into the repository at runtime.

## Commit

```bash
git add -A
git commit -m "feat: user settings file and named calibration profiles

Settings live in ~/Library/Application Support/HoloControl/settings.toml
with config.py as the defaults, and calibration profiles are managed by name
in a profiles directory instead of loose files in the repository. A broken
or partial settings file degrades to defaults with a warning rather than
stopping the application, and --show-config reports where each effective
value came from. HOLOCONTROL_HOME redirects all of it for tests."
```
