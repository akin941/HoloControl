# TASK T01 — Commit the pending Phase 4.1–4.2.3 work

## Goal

The working tree contains finished but uncommitted work (real left mouse
button, native drag, double-click compensation). Verify it, then commit it in
three logical commits so the history is clean.

## Context

`git log --oneline -1` should show `7e657ea feat: add safe macOS cursor
movement output`. Everything after that exists only as uncommitted changes.

## Step 1 — Inspect

Run and paste the output:

```bash
cd /Users/akndgs/Desktop/Projects/HoloControl
git status --short
git log --oneline -3
```

Expected modified files: `README.md`, `src/holocontrol/config.py`,
`src/holocontrol/main.py`, `src/holocontrol/platform/__init__.py`,
`src/holocontrol/platform/base.py`, `src/holocontrol/platform/macos_cursor.py`,
`src/holocontrol/vision/debug_view.py`.

Expected untracked files: `src/holocontrol/platform/button.py`,
`tests/test_phase4_2.py`, `tests/test_phase4_2_1.py`,
`tests/test_phase4_2_2.py`, `tests/test_phase4_2_3.py`, and six
`PHASE_4_*.md` report files.

If the actual list differs from this, STOP and report the difference. Do not
commit anything you did not expect to see.

## Step 2 — Verify the tests pass

```bash
uv sync --extra dev
uv run pytest -q
```

Expect roughly 548 passed. Paste the last line. If anything fails, STOP and
report the failure — do not commit failing code.

## Step 3 — Check the safety invariants by reading the code

Open `src/holocontrol/main.py` and confirm, quoting line numbers:

1. In the `finally:` block of `run_loop`, the button is released if
   `button_controller.is_down` before the backend is closed.
2. There is an "emergency" branch that calls `left_up` when the hand is lost,
   on a genuine ownership switch, on `MAPPING_GUARD`, or when the real driver
   is disabled.
3. `--real-left-button` is rejected in `main()` when neither `--real-cursor`
   nor `--real-cursor-dry-run` is given.

Open `src/holocontrol/platform/macos_cursor.py` and confirm it only ever
creates these event types: `kCGEventLeftMouseDown`, `kCGEventLeftMouseUp`,
`kCGEventLeftMouseDragged`, plus `CGWarpMouseCursorPosition`. If you find any
keyboard, scroll, or right-button event, STOP and report it.

Report the result of these four checks before continuing.

## Step 4 — Commit in three commits

Use exactly these commands and messages.

```bash
git add src/holocontrol/platform/button.py src/holocontrol/platform/__init__.py \
        src/holocontrol/platform/base.py src/holocontrol/platform/macos_cursor.py \
        src/holocontrol/config.py src/holocontrol/main.py \
        tests/test_phase4_2.py tests/test_phase4_2_1.py tests/test_phase4_2_2.py
git commit -m "feat: real macOS left button with native click, hold and drag

PINCH_START posts LEFT_DOWN and PINCH_RELEASE posts LEFT_UP, so macOS
interprets click, hold and drag natively. Movement while the button is down
posts kCGEventLeftMouseDragged instead of a warp, which is what applications
need to see a real drag. Every hand-loss, ownership-switch, mapping-guard,
backend-failure and shutdown path forces a single best-effort LEFT_UP, so the
button can never stay stuck.

Opt-in only: --real-left-button requires --real-cursor or its dry run."
```

```bash
git add src/holocontrol/vision/debug_view.py tests/test_phase4_2_3.py
git commit -m "feat: gesture-aware double-click compensation and button debug panel

Two pinch cycles are slower than two physical mouse clicks, so macOS never
promotes them to a double-click on timing alone. A second pinch that starts
within CURSOR_DOUBLE_CLICK_WINDOW_SECONDS of a clean first click, and within
CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS of it, is sent with
kCGMouseEventClickState=2. The first click is never delayed.

The debug overlay gains a BUTTON OUTPUT panel showing button state, last
event, down age, drag distance, event counts and click-sequence state."
```

```bash
git add PHASE_4_1_REPORT.md PHASE_4_1_1_REPORT.md PHASE_4_2_REPORT.md \
        PHASE_4_2_1_REPORT.md PHASE_4_2_2_REPORT.md PHASE_4_2_3_REPORT.md README.md
git commit -m "docs: Phase 4.1-4.2.3 engineering reports and README update"
```

After each commit run `git status --short` and paste it.

## Step 5 — Bring in the planning documents

A previous session left planning documents on another branch. Merge them:

```bash
git merge --no-ff claude/hand-tracking-control-review-296caa -m "docs: add project guide, architecture, roadmap and implementation prompts"
```

This branch only adds new files (`CLAUDE.md`, `docs/`, `.claude/`), so the
merge must be clean. If git reports a conflict, STOP and report it — do not
resolve it by deleting anything.

## Step 6 — Final check

```bash
uv run pytest -q
git status --short
git log --oneline -6
```

`git status --short` must be empty.

## DONE WHEN

- [ ] Four commits exist on top of `7e657ea` (three feature/docs + one merge)
- [ ] `git status --short` prints nothing
- [ ] `uv run pytest -q` passes with ~548 tests
- [ ] `CLAUDE.md` and `docs/ROADMAP.md` exist in the working tree

## FORBIDDEN

- Do not push to any remote.
- Do not amend or rebase existing commits.
- Do not modify any source file in this task. This task only commits and
  merges what already exists.
