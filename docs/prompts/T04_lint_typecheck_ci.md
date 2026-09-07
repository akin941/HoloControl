# TASK T04 — Lint, type checking and continuous integration

## Goal

Add `ruff` and `mypy` to the dev dependencies, configure them, fix what they
report, and add a GitHub Actions workflow that runs the test suite on macOS.

This is the only task in the whole pack that is allowed to add dependencies,
and only these two.

## Step 1 — Dependencies and configuration

In `pyproject.toml`, change the dev extra to:

```toml
[project.optional-dependencies]
dev = [
    "pytest>=8",
    "ruff>=0.6",
    "mypy>=1.11",
]
```

Append these configuration blocks to `pyproject.toml`:

```toml
[tool.ruff]
line-length = 100
target-version = "py312"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "W", "I", "UP", "B", "SIM", "RUF"]
ignore = [
    "E501",    # long lines: many are documented threshold rationales
    "B008",    # function call in default argument: config constants are read once at import
    "SIM108",  # ternary rewrites hurt readability in the state machines
]

[tool.ruff.lint.per-file-ignores]
"tests/*" = ["B011"]

[tool.mypy]
python_version = "3.12"
files = ["src/holocontrol"]
ignore_missing_imports = true
warn_unused_ignores = true
warn_redundant_casts = true
no_implicit_optional = true
check_untyped_defs = true
```

Note `ignore_missing_imports = true`: MediaPipe, OpenCV and PyObjC ship no
usable type stubs. Do not try to install stub packages.

Then:

```bash
uv sync --extra dev
```

## Step 2 — Run ruff and fix

```bash
uv run ruff check src tests
```

Fix the findings with these rules:

- Auto-fixable import ordering and modernization: run
  `uv run ruff check --fix src tests` and inspect the diff with `git diff`.
- **Unused imports**: delete them, but first check the file is not
  re-exporting them in `__all__`. `src/holocontrol/platform/__init__.py` and
  `src/holocontrol/cursor/__init__.py` re-export deliberately — if ruff
  complains there, add `# noqa: F401` rather than deleting.
- **Bare `except Exception`**: do NOT change these in this task. If ruff
  flags one, add `# noqa` with a short reason comment and list them in your
  report. Some of them are deliberate fail-closed handlers around Quartz.
- **Mutable default arguments or comparison bugs (B rules)**: fix properly and
  say what you changed.

Do not use `--unsafe-fixes`.

After fixing, `uv run ruff check src tests` must print
`All checks passed!`, and `uv run pytest -q` must still pass. If a ruff fix
breaks a test, revert that fix and report it instead.

Also add formatting check but do not reformat the whole codebase:

```bash
uv run ruff format --check src tests
```

If this reports many files, do NOT run `ruff format`. Just report the count
and leave formatting alone — a mass reformat would destroy the review history
of carefully tuned numeric code.

## Step 3 — Run mypy and fix

```bash
uv run mypy
```

Expect errors. Fix them in this priority order, and stop when the count
reaches zero or you have spent a reasonable effort:

1. **Missing return type annotations** — add them.
2. **`X | None` used without a None check** — add the check. These are real
   latent bugs; report each one you find, with file and line.
3. **Attribute defined outside `__init__`** — for example
   `CursorController._frame_pinching` is assigned in `update()` but never
   initialised in `__init__`. Initialise it in `__init__` as
   `self._frame_pinching: bool = False` and remove the `getattr` fallback in
   `_snapshot`.
4. **Untyped dict parameters** — `CursorController.update(self, hands,
   readings: dict[str, object], dt)` uses `object` and then `getattr`.
   Change the annotation to `dict[str, GestureReading]` and replace the
   `getattr(reading, "action", Action.NONE)` calls with direct attribute
   access guarded by `if reading is not None`. Import `GestureReading` from
   `holocontrol.gestures.types`. Run the tests after this change — some tests
   pass an empty dict, which stays valid.

If a specific error would require restructuring a module, do NOT restructure.
Add a narrowly scoped `# type: ignore[error-code]` with a one-line comment and
list it in your report.

## Step 4 — CI workflow

Create `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: macos-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install uv
        uses: astral-sh/setup-uv@v3
        with:
          enable-cache: true

      - name: Sync dependencies
        run: uv sync --extra dev

      - name: Lint
        run: uv run ruff check src tests

      - name: Type check
        run: uv run mypy

      - name: Test
        run: uv run pytest -q
```

The tests never open a camera or the network, so this works on a hosted
runner. Do not add a step that runs the application.

## Step 5 — Document the commands

Add a short section to `CLAUDE.md` under Commands:

```bash
uv run ruff check src tests     # lint
uv run mypy                     # type check
```

## Verify

Paste the output of all three:

```bash
uv run ruff check src tests
uv run mypy
uv run pytest -q
```

## DONE WHEN

- [ ] `ruff check` passes clean
- [ ] `mypy` reports zero errors, or every remaining one has a justified
      `# type: ignore` listed in your report
- [ ] All tests still pass
- [ ] `.github/workflows/ci.yml` exists
- [ ] You listed every real bug that mypy found (especially any `None` that
      was never checked)

## FORBIDDEN

- Do not run `ruff format` on the codebase.
- Do not add any dependency other than `ruff` and `mypy`.
- Do not silence errors with a blanket `# type: ignore` at module level.

## Commit

```bash
git add -A
git commit -m "chore: add ruff, mypy and macOS CI

Lint and type checking are now enforced, with mediapipe/opencv/pyobjc
exempted from import typing since they ship no usable stubs. Fixes the
latent issues the type checker found and runs lint, types and tests on
macos-latest for every push and pull request."
```
