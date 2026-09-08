# TASK T22 — Decide the application shell and packaging (ADR)

## Goal

Write an architecture decision record choosing how HoloControl ships to a
person who is not a developer. This is a research and writing task: produce a
decision with evidence, not code.

The decision has been deferred since the roadmap was written because it needs
data that only exists after T13 and T21. Do not defer it again.

Depends on T13 (metrics) and T21 (headless mode).

## Step 1 — Gather the evidence

Do not write a word of the ADR until you have these numbers and can cite
them.

**Performance.** Ask the user for a session trace from a normal five-minute
run, then:

```bash
uv run holocontrol-replay <trace>
```

Record: fps p50 and p10, hand-detect latency, total per-frame pipeline
latency, and the click and double-click rates.

**Startup cost.** Measure how long the current application takes from launch
to the first tracked frame:

```bash
uv run python -c "
import time
t0 = time.perf_counter()
import mediapipe, cv2, numpy
print(f'import: {time.perf_counter() - t0:.2f} s')
"
```

Also record the installed size of `.venv` and of the MediaPipe wheel.

**Dependency reality.** List every runtime dependency with its version and
whether it ships native binaries. Note which ones are the hard part of
bundling.

## Step 2 — Evaluate the options honestly

Write up three, each with the same structure: how it works, what the user
installs, effort, risk, and what it costs in performance or maintenance.

**Option A — Python application bundle.** `briefcase` or `py2app` wrapping
the existing code. Everything stays in one language. The hard parts to
investigate and state concretely: bundling MediaPipe's native libraries,
code signing a Python framework bundle, notarization with a hardened runtime
and whether the `com.apple.security.cs.allow-unsigned-executable-memory`
entitlement is required, and the resulting download size.

**Option B — Swift shell over the Python core.** A small SwiftUI menu-bar
application that launches the headless Python engine as a child process and
talks to it over a local socket or stdio. The Swift side owns the UI,
permissions and login item; Python keeps the pipeline. State what the
inter-process protocol would carry and what the added latency would be.

**Option C — Native port using Apple's Vision framework.**
`VNDetectHumanHandPoseRequest` replaces MediaPipe entirely, running on the
Neural Engine. Removes the telemetry question and the bundling problem, and
probably improves latency. The cost is rewriting the perception layer and
revalidating every threshold, because Vision's 21 landmarks are not
numerically identical to MediaPipe's. State what would have to be
recalibrated and roughly how much of the test suite would survive.

For each option, answer explicitly: does it keep the privacy guarantees the
project has made, and does it keep the pure-core architecture?

## Step 3 — Look for the evidence that would change the answer

The roadmap already suspects Option C might be best. Do not just agree with
it. Find out:

- Does `VNDetectHumanHandPoseRequest` provide 3D world landmarks, or only 2D
  image points with confidences? **This has already been researched and the
  answer is: 21 landmarks, 2D normalized points with per-point confidence,
  no 3D world coordinates.** Apple's 3D pose request covers body joints, not
  hands. See `docs/analysis/DIGITAL_TESTING.md`. Verify it independently,
  then work out the consequence: the fist veto, the 3D pinch support signal
  and the pose evidence all consume MediaPipe's world landmarks, so Option C
  means rebuilding those from 2D alone or adding a 3D lifting step. Cost that
  honestly; it moves Option C from "probably best" to "expensive, with a real
  capability loss".
- What is Vision's hand-pose latency and maximum frame rate on Apple Silicon
  compared with the measured MediaPipe numbers from step 1?
- Does Vision require any permission MediaPipe does not?

If you cannot establish one of these from documentation, say so and mark the
ADR's confidence accordingly. A decision recorded as "chosen with an open
question about world landmarks" is honest and useful; one that hides the gap
is not.

## Step 4 — Write the ADR

Create `docs/adr/0001-app-shell-and-packaging.md`:

```markdown
# ADR 0001 — Application shell and packaging

- Status: proposed
- Date: <today>
- Deciders: <the project owner>

## Context

<Why the decision is needed now, with the measured numbers from step 1.>

## Options considered

<A, B, C as above, each with effort, risk and cost.>

## Decision

<One option, stated plainly.>

## Rationale

<Why, tied to the evidence. Name the trade-off being accepted.>

## Consequences

<What becomes easier, what becomes harder, what must be rebuilt or
revalidated, and what the next three implementation tasks would be.>

## Open questions

<Anything not established, and how it would be resolved.>
```

Create `docs/adr/README.md` explaining the format and that ADRs are appended,
never edited after acceptance except to change their status.

## Step 5 — Turn the decision into the next prompts

Once the ADR names an option, write the implementation prompts for it in
`docs/prompts/`, numbered T23 onward, in the same format as every other file
in that directory: goal, exact steps, tests, verification, done-when,
forbidden, commit message and a Turkish camera checklist.

Sketch at least three:

- the shell itself (menu bar, start and stop, camera picker, profile picker)
- the permission and calibration onboarding flow for a first-time user
- signing, notarization and distribution

Do not write these before the ADR concludes; the whole point is that their
content depends on the decision.

## Step 6 — Update the roadmap

In `docs/ROADMAP.md`, replace the M4 packaging bullet with a link to the ADR
and the new task numbers, and mark ADR 1 in the decisions list as resolved.

## Verify

```bash
uv run pytest -q
ls docs/adr/
```

No code changed, so the suite must be untouched. Check with
`git diff --stat` that only Markdown files appear.

## DONE WHEN

- [ ] The ADR cites real measured numbers, not estimates
- [ ] All three options are evaluated against privacy and architecture
- [ ] The Vision world-landmark question is answered or explicitly marked open
- [ ] One option is chosen and the accepted trade-off is named
- [ ] At least three follow-up prompts exist for the chosen option
- [ ] `docs/ROADMAP.md` points at the ADR
- [ ] No Python file changed

## FORBIDDEN

- Do not write the ADR before collecting the measurements.
- Do not recommend an option whose privacy consequences you have not stated.
- Do not present an estimate as a measurement. If you did not measure it,
  write "not measured".

## Commit

```bash
git add -A
git commit -m "docs: ADR 0001 on the application shell and packaging

Records the decision with measured startup cost, frame rate and dependency
size rather than estimates, evaluates a Python bundle, a Swift shell over the
headless Python core, and a native Vision-framework port against both the
privacy guarantees and the pure-core architecture, and names the trade-off
being accepted. Follow-up implementation prompts are written against the
chosen option."
```

## User checklist (bu adımda kamera testi yok)

1. Beş dakikalık normal bir oturumun trace'ini modele ver; ADR'nin sayıları
   ondan gelecek.
2. ADR'yi oku ve seçilen seçeneği onayla ya da değiştir. Bu senin kararın,
   modelin değil; o sadece kanıtı topluyor ve öneriyor.
3. "Open questions" bölümünde kalan soru varsa, uygulamaya geçmeden önce
   çözmek isteyip istemediğine karar ver.
