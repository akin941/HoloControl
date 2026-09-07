# TASK T03 — Repository hygiene: reports, changelog, gitignore, README

## Goal

Move the twelve phase reports out of the repository root, add a changelog,
ignore trace files, and trim the README so a newcomer finds the current
truth quickly. No source code behavior changes in this task.

## Step 1 — Move the phase reports

```bash
cd /Users/akndgs/Desktop/Projects/HoloControl
mkdir -p docs/reports
git mv PHASE_2_5_REPORT.md PHASE_2_6_REPORT.md PHASE_2_7_REPORT.md \
       PHASE_3_REPORT.md PHASE_3_1_REPORT.md PHASE_3_2_REPORT.md PHASE_3_2_1_REPORT.md \
       PHASE_4_0_REPORT.md PHASE_4_0_1_REPORT.md PHASE_4_1_REPORT.md PHASE_4_1_1_REPORT.md \
       PHASE_4_2_REPORT.md PHASE_4_2_1_REPORT.md PHASE_4_2_2_REPORT.md PHASE_4_2_3_REPORT.md \
       docs/reports/
```

Some of those files may not exist. Run `ls PHASE_*.md` first, move only the
files that are actually there, and report the list you moved.

Then fix references. Find them:

```bash
grep -rn "PHASE_" --include="*.md" --include="*.py" . | grep -v "^./docs/reports/"
```

Update each reference to the new path `docs/reports/PHASE_....md`. The most
important ones are in `README.md`, `CLAUDE.md` and the docstring at the top of
`src/holocontrol/main.py`.

Add `docs/reports/README.md`:

```markdown
# Engineering reports (historical)

These are development logs from phases 1 through 4.2.3, kept for the
reasoning behind thresholds and safety decisions. They are **not** current
documentation — see `docs/ARCHITECTURE.md` and `docs/ROADMAP.md` for that.

The most useful ones to read:

- `PHASE_2_6_REPORT.md` — why mediapipe is pinned at 0.10.21 (telemetry audit)
- `PHASE_3_2_1_REPORT.md` — how the dead zone and acceleration curve were measured
- `PHASE_4_0_1_REPORT.md` — the coordinate-space bug and how it was found
- `PHASE_4_2_3_REPORT.md` — the double-click compensation design
```

## Step 2 — Add CHANGELOG.md

Create `CHANGELOG.md` in the repository root:

```markdown
# Changelog

All notable changes to HoloControl. Format based on Keep a Changelog;
this project uses semantic versioning from 0.2.0 onward.

## [Unreleased]

## [0.2.0] — 2026-09-07

### Added
- Real macOS left mouse button driven by pinch: native click, hold and drag
  (`--real-left-button`, opt-in, requires `--real-cursor`).
- Native drag via `kCGEventLeftMouseDragged` while the button is held.
- Gesture-aware double-click compensation using `kCGMouseEventClickState`.
- Button output panel in the debug overlay.
- Project documentation: `CLAUDE.md`, `docs/ARCHITECTURE.md`,
  `docs/ROADMAP.md`, `docs/analysis/DOUBLE_CLICK.md`.

### Fixed
- The `PINCH ACT` overlay line raised a hidden `NameError` and always
  displayed `-`.

### Changed
- Phase reports moved to `docs/reports/`.

## [0.1.0] — 2026-08

Initial prototype: camera capture, MediaPipe hand tracking, pose and pinch
recognition with calibration, virtual cursor, and opt-in real cursor
movement.
```

Also bump the version in `pyproject.toml` from `0.1.0` to `0.2.0`.

## Step 3 — Update .gitignore

Append to `.gitignore`:

```
# Session traces (numeric only, but large and user-specific)
*.jsonl
traces/
!tests/traces/*.jsonl

# Local settings
.claude/settings.local.json
```

## Step 4 — Trim the README

The README currently mixes user instructions with a long security audit.
Restructure it to exactly these sections, in this order:

1. **HoloControl** — three sentences: what it is, what it does today, that it
   is macOS + Apple Silicon only.
2. **Requirements** — keep as is.
3. **Setup** — keep the `uv sync` / `uv run pytest` block.
4. **Run** — the three modes (virtual / real movement / real movement + button)
   with the exact commands, and one sentence each on what they do.
5. **Permissions** — camera on first run, Accessibility only for real output,
   and which application must be granted (the terminal or IDE that launches
   Python, not `python` itself).
6. **Safety model** — a five-bullet summary only: on-device, no frames stored,
   no network except the hash-pinned model download, OS input opt-in and
   movement/left-button only, button never left stuck.
7. **Documentation** — a table linking `CLAUDE.md`, `docs/ARCHITECTURE.md`,
   `docs/ROADMAP.md`, `docs/analysis/DOUBLE_CLICK.md`, `docs/reports/`.
8. **License / attribution** — keep the existing `tactyle-touch` attribution
   paragraph unchanged.

Move the long telemetry analysis prose out of the README; one bullet plus a
link to `docs/reports/PHASE_2_6_REPORT.md` is enough. Do not delete any
factual claim — relocate it.

Keep the README under 150 lines.

## Verify

```bash
uv run pytest -q
grep -rn "PHASE_" README.md CLAUDE.md src/ | grep -v "docs/reports"
```

The second command should print nothing (every reference now points at the
new location). Paste both outputs.

## DONE WHEN

- [ ] No `PHASE_*.md` file remains in the repository root
- [ ] `docs/reports/README.md` exists
- [ ] `CHANGELOG.md` exists and `pyproject.toml` says `version = "0.2.0"`
- [ ] `.gitignore` ignores `*.jsonl` but not `tests/traces/*.jsonl`
- [ ] README is under 150 lines with the eight sections above
- [ ] Tests still pass

## FORBIDDEN

- Do not delete any report file.
- Do not change any code in `src/` except documentation references in
  docstrings.

## Commit

```bash
git add -A
git commit -m "docs: reorganize documentation and add changelog

Phase reports move to docs/reports/ with an index, the README becomes a
user-facing document with the audit prose linked rather than inlined, and
CHANGELOG.md starts at 0.2.0. Trace files are gitignored."
```
