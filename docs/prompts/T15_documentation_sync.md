# TASK T15 — Bring the documentation back in sync with the code

## Goal

`CLAUDE.md` and `docs/ARCHITECTURE.md` were last updated at T04 and still
describe a codebase that no longer exists. `CHANGELOG.md` is missing eight
tasks of work. Fix all of it so a newcomer, or a model reading `CLAUDE.md`,
is not misled.

This is a documentation-only task. Do not change a single line of Python.

## Step 1 — Find out what is actually true

Run these and keep the output; every claim you write must match it:

```bash
cd /Users/akndgs/Desktop/Projects/HoloControl
git log --oneline | head -25
find src -name "*.py" | sort
wc -l src/holocontrol/app/*.py src/holocontrol/*.py
uv run pytest -q | tail -1
uv run holocontrol --help
uv run holocontrol-replay --help
```

## Step 2 — Fix `CLAUDE.md`

Four things in it are now false. Correct each:

1. The repository map lists `main.py` as "CLI + run_loop (frame loop, wiring,
   real-output glue) — too big, being split". `main.py` is now a ten-line
   shim. Replace the whole map with the real tree, including the `app/`
   package (`session.py`, `loop.py`, `outputs.py`, `cli.py`,
   `calibration_cli.py`), `trace.py` and `replay.py`, with a one-line
   description each.

2. The Conventions section says "Keep `main.py` from growing; new wiring
   belongs in a session/pipeline module (see roadmap M1)." That happened.
   Replace it with: new per-frame logic goes in `app/session.py`, new OS
   wiring in `app/outputs.py`, and `app/loop.py` stays I/O only.

3. The "Known state" section says Phase 4.1–4.2.3 are uncommitted and that
   double-click is an open problem. Rewrite it to the truth as of today:
   T01–T12 are committed, T13 and T14 are written but not implemented, and
   the double-click fixes are in the code but **have never been validated
   against a real camera**, so the thresholds are reasoned defaults rather
   than measured values. That last point matters more than anything else in
   the file — say it plainly.

4. The Commands block is missing the new entry points. Add:

```bash
uv run holocontrol --trace ~/session.jsonl ...    # record a numeric trace
uv run holocontrol-replay ~/session.jsonl --verify
uv run holocontrol-replay ~/session.jsonl --double-click-report
```

Also add a short **Diagnosing a gesture problem** section: record a trace,
replay it with `--double-click-report`, and only then change a threshold.
That is the workflow the whole T05–T07 chain was built for and it should be
the first thing a reader learns.

## Step 3 — Rewrite `docs/ARCHITECTURE.md`

Section 1 still shows the old pipeline and section 3 still claims
`main.run_loop` owns the wiring. Rewrite sections 1 through 4 against the
real code:

- The per-frame diagram must show `Session.step` in the middle, and name what
  it owns: gesture engine, cursor controller, button controller, click
  sequence tracker.
- Add the guards that did not exist when the document was written: the pinch
  lock (`MovementState.PINCH_LOCK`), the drag gate, the double-click snap,
  and priming.
- Add a subsection on the trace and replay path, showing that the live loop
  and `holocontrol-replay` drive the same `Session`.
- Update the state-machine section with the priming rule: the arming
  confirmation drops to `PINCH_PRIMED_CONFIRM_FRAMES` while a clean click is
  pending inside the window, and the release edge is unchanged.
- Update the latency budget table. With priming the primed arming edge is
  four frames rather than six; show both rows and label which is which.

Keep sections 5 and 6 (target architecture, extension points) — they are
still the plan.

**Be honest about the known gap.** Add a short subsection called
"Known structural debt" stating that `app/loop.py` is still a single
544-line function and that the button, click and emergency logic is
duplicated between `app/loop.py` and `replay.py` rather than living in
`Session`. T16 fixes it; the document should not pretend it is already clean.

## Step 4 — Fill in `CHANGELOG.md`

The Unreleased section only mentions the calibration noise guard. Add
everything else that landed, grouped under Added / Changed / Fixed, in plain
user-facing language. Cover:

- numeric session tracing (`--trace`) with a privacy guard that rejects
  binary and array-like data
- offline replay (`holocontrol-replay`) with `--verify` and
  `--double-click-report`
- double-click rejection reasons surfaced in the overlay, the trace and the
  replay report
- the pinch lock and the drag slop
- the second-click snap and the widened radii
- priming after a clean click
- the `Session` extraction and the `app/` package
- ruff, mypy and macOS CI

Do not invent a version number or a release date for these; they stay under
Unreleased until the user cuts a release.

## Step 5 — Check the prompt pack index

`docs/prompts/README.md` already carries a status table and a status note.
Verify it against reality rather than rewriting it: confirm that every task
marked `bitti` really is implemented (check for the files each one was
supposed to create) and that every task marked `bekliyor` really is missing.
Correct any row that is wrong and report what you changed.

Mark this task, T15, as `bitti` when you are done.

## Step 6 — Update `docs/ROADMAP.md`

In section 6, update the milestone table to show what is done, and add the
new prompts. In section 2, the weaknesses table lists nine problems: mark the
ones that are now fixed (the `main.py` size is partially fixed, the missing
trace data is fixed, the missing lint/CI is fixed, the `debug_view` NameError
is fixed) and keep the ones that remain (pose scores still uncalibrated, 2D
pinch contact still depth-blind, no real-camera validation, no product shell).

## Verify

```bash
uv run pytest -q
grep -rn "uncommitted\|too big, being split\|main.run_loop currently owns" CLAUDE.md docs/*.md
```

The grep must print nothing. Then read `CLAUDE.md` from top to bottom and
confirm every factual claim against the output you collected in step 1.

## DONE WHEN

- [ ] No document claims `main.py` is large or that Phase 4.x is uncommitted
- [ ] `CLAUDE.md` describes the `app/` package, tracing and replay
- [ ] `ARCHITECTURE.md` shows `Session` and names the remaining structural debt
- [ ] `CHANGELOG.md` Unreleased covers T05 through T12
- [ ] Both `docs/prompts/README.md` and `docs/ROADMAP.md` show real status
- [ ] Every document says plainly that no camera validation has happened yet
- [ ] No `.py` file changed — check with `git diff --stat`

## FORBIDDEN

- Do not change any Python file.
- Do not claim a measurement that was never taken. Where a threshold is a
  reasoned default, say "reasoned default, not yet measured".
- Do not delete the target-architecture or extension-point sections.

## Commit

```bash
git add -A
git commit -m "docs: sync the documentation with the code after T05-T12

CLAUDE.md and ARCHITECTURE.md still described a codebase where main.py held
the frame loop and Phase 4.x was uncommitted. Both now describe the app
package, the Session pipeline, tracing and replay, and both name the
structural debt that remains rather than implying it is clean. The changelog
gains the eight tasks that landed, and every document now states that the
double-click work has not yet been validated against a real camera."
```
