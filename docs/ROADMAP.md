# HoloControl Roadmap

> **TL;DR (Türkçe).** Proje sağlam bir prototip: temiz katmanlar, 600+ saf
> birim testi, ciddi güvenlik/gizlilik disiplini. Eksik olan üç şey var:
> (1) gerçek kameradan alınmış **tekrar oynatılabilir kayıt** var ama **kamera
> doğrulaması yapılmadı**, bu yüzden "çift tıklama neden olmuyor" sorusu
> ölçülen veriyle değil gerekçelendirilmiş varsayılanlarla çözüldü;
> (2) `main.py` 10 satırlık bir shim'e küçüldü ve `app/` paketi kuruldu;
> (3) kullanıcıya görünen tarafı hâlâ bir OpenCV debug penceresi.
> Plan: önce belgeleri kodu yansıtacak şekilde güncelle (T15), buton mantığını
> `Session`'a taşı (T16), sonra bir kalibrasyon ve doğrulama oturumu yap,
> tıklama/çift tıklama/sürükleme hissini veriyle düzelt (M2), jest sözlüğünü
> büyüt (M3), menü çubuğu uygulamasına dönüştür (M4), yüz/ifade "Jarvis"
> katmanını ekle (M5), sonra masaüstü dışına çık (M6). Her milestone'ın kabul
> kriteri sayısal.

## 1. Vision and principles

**Vision.** Control any computer, and later any device, with bare hands seen by
an ordinary camera. Feel: instant, precise, silent. Never surprise the user
with a click they did not intend. Later, the system also *sees the user*
(expression, attention) and can act like an assistant.

**Principles that already exist in the code and must survive productization:**

1. Privacy by construction: on-device only, no frames persisted, no telemetry.
2. Fail closed: any doubt means no OS event. False positives cost 10x false negatives.
3. Pure core, thin OS shell: every decision is unit-testable without a camera.
4. Thresholds come from measurement, not from taste.

## 2. Honest assessment (September 2026)

### Strengths

- Clear layering: `vision -> gestures -> cursor -> platform`, with pure
  modules and one OS-touching file. This is unusually good for a prototype.
- 604 tests on the committed branch; synthetic hand factory with rigid 3D
  rotation lets rotation invariance be asserted.
- Real engineering on safety: unarmed start, baseline-first, emergency
  button-up on every failure path, mapping guard, telemetry audit of the
  MediaPipe wheel, hash-pinned model.
- Calibration pipelines (pinch thresholds, motion dead zone / acceleration)
  are data-driven with explicit FP/FN cost.
- Numeric session tracing (`--trace`) and offline replay (`holocontrol-replay`)
  with `--verify` and `--double-click-report` are implemented and working.
- The `Session` abstraction extracts the per-frame pipeline; live loop and
  replay share the same code path.
- ruff, mypy, and macOS CI are configured and passing.

### Weaknesses (what blocks "real product")

| # | Problem | Consequence |
|---|---------|-------------|
| 1 | No recorded real-camera **validation**. Every test uses synthetic hands. | Gesture *quality* (FP/FN, latency) is unmeasured; bugs like double-click are debugged blind. |
| 2 | `app/loop.py` is still a single 544-line function with duplicated button/click/emergency logic. | Hard to test, hard to add a second output (scroll, face), impossible to embed in an app shell. (T16 fixes this) |
| 3 | Debug overlay is the only UI (OpenCV window), config is a constants module, profiles are loose JSON files in the repo root. | Not usable by anyone but the developer. (M4 fixes this) |
| 4 | Gesture latency budget is high: 6 frames to `PINCH_START` standard, 4 primed (~200/130 ms per pinch cycle at 30 fps, more at real pipeline fps). | Double-click and fast interactions feel laggy or fail. |
| 5 | Phase reports (12 files, ~3,000 lines) live in `docs/reports/`; the README mixes user docs with security audit prose. | Newcomers cannot find the current truth. (T15 fixed) |
| 6 | ~~No lint / type check / CI / changelog / versioning.~~ | **Fixed**: ruff, mypy, macOS CI, and CHANGELOG.md are in place. |
| 7 | Pose scores (POINT/FIST/OPEN_PALM/TWO_FINGER) use hard gates at fixed angles and ~10 hand-tuned constants; only pinch has calibration. | Pose-based gestures (scroll, pause) will be flaky until measured. (T18 fixes this) |
| 8 | Pinch contact is 2D-first; 3D support is a binary side flag using an image-space scale. | False pinches when thumb and index overlap in projection while apart in depth. |
| 9 | ~~Live bug: `debug_view._draw_cursor_metrics` references an undefined `readings` (NameError swallowed by `except Exception`), so the `PINCH ACT` overlay line is always `-`.~~ | **Fixed** in T02. |
| 10 | Two near-identical stage collectors (`gestures/calibration.StageCollector`, `cursor/calibration.MotionStageCollector`). | Duplication; a third calibration (face) would copy it again. |

## 3. Milestones

Each milestone ends with: tests green, `input-safety-reviewer` verdict,
user real-camera retest against the listed acceptance criteria, then commit.

### M0 — Consolidate (1–2 sessions) — **DONE**

Goal: a clean, committed, linted baseline to build on.

- ~~Commit the uncommitted Phase 4.1–4.2.3 work on `main` (button, drag, double-click compensation, tests). Until then this branch lacks `platform/button.py`.~~ **DONE**
- ~~Fix the `readings` NameError in `debug_view.py` and remove the bare `except Exception` that hid it.~~ **DONE** (T02)
- ~~Move `PHASE_*.md` to `docs/reports/`, add `CHANGELOG.md`, trim README to user-facing content and link to `docs/`.~~ **DONE** (T03)
- ~~Add `ruff` (lint + format) and `mypy` to the dev extras with a config; fix what they find. Add a GitHub Actions workflow running `uv run pytest` on `macos-latest`.~~ **DONE** (T04)
- ~~Version `0.2.0`; tag it.~~ **DONE**

Acceptance: `uv run ruff check`, `uv run mypy src`, `uv run pytest` all pass; CI green on the tag.

### M1 — Observability and reproducibility (2–3 sessions) — **MOSTLY DONE**

Goal: never debug a gesture blind again.

- ~~**Trace recorder**: `--trace out.jsonl` writes one JSON line per frame with timestamp, dt, per-hand landmarks (normalized + world), `HandFeatures` numbers, pose, action, pinch FSM state, `CursorSnapshot` fields, button event, click-state decision and reason. Numbers only, never images.~~ **DONE** (T05)
- ~~**Trace replay**: `holocontrol-replay trace.jsonl` runs the exact same gesture/cursor/button pipeline offline and prints an event timeline. `tests/traces/*.jsonl` become fixtures; a pytest helper asserts on the event sequence. Real-world bugs get a replay test, not a hand-built one.~~ **DONE** (T06)
- ~~**Session metrics**: at exit, print click count, double-click attempts vs successes (as decided by the tracker), emergency-ups, mean contact-to-DOWN latency, fps p50/p95.~~ **NOT DONE** (T13)
- ~~**Split `main.py`**: `app/cli.py` (argparse), `app/session.py` (`Session` class holding the per-frame pipeline with `step(frame, t)`), `app/real_output.py` (real cursor + button glue incl. emergency logic), `app/calibration_cli.py`. `run_loop` becomes ~40 lines. The `Session` is what replay, tests and the future app shell all drive.~~ **DONE** (T12, but button logic still duplicated — T16 finishes it)
- ~~Extract a shared `StageCollector` base for the two calibrators.~~ **NOT DONE** (T14)

Acceptance: a recorded trace of "10 double-pinch attempts" replays deterministically and the replay test reproduces the failure count seen live.

### M2 — Reliable click, double-click, drag (2–4 sessions)

Goal: the user opens a file with two pinches on the first try, nine times out of ten, and never gets a click they did not make.

Full analysis and ordered fix list: `docs/analysis/DOUBLE_CLICK.md`. Summary:

1. Show *why* a second pinch did not qualify (distance / time / drag / reset) in the overlay and trace.
2. Pinch-onset cursor stabilization: freeze cursor delta from pinch CLOSING through the first N ms after DOWN, and require a drag slop radius before button-down movement is emitted. Single clicks land where the user aimed.
3. Second-click snap: within the double-click window and a generous radius, warp to the first click position before posting the DOWN(2)/UP(2) pair.
4. Primed fast confirm: for the window after a clean click, use shorter confirm counts for the next pinch.
5. Re-measure the window from data; fall back to a distinct "double-pinch" gesture only if macOS ignores `clickState=2` for slow pairs.

**IMPORTANT**: All of the above code is implemented (T07–T11) but **has never been validated against a real camera**. The thresholds in `config.py` are reasoned defaults, not measured values. A calibration and validation session is required before considering M2 complete.

Acceptance (real camera, measured via trace): double-click success >= 90% in 20 attempts on Finder icons; false clicks 0 in a 5-minute idle/moving session; contact-to-DOWN latency p50 <= 250 ms.

### M3 — Gesture vocabulary v1 (3–5 sessions)

- **Right-click**: thumb–middle pinch (features `middle_pinch_*` already exist; add to the FSM as a second action channel with its own calibration stage).
- **Scroll**: pinch-hold with TWO_FINGER pose, or fist-hold and move; decide with a short user study via traces. Posts `kCGEventScrollWheel` (new event type: roadmap decision + safety review).
- **Engage / disengage**: open-palm hold for 1 s toggles control on/off, with an on-screen HUD state so the user knows when the camera is "live".
- **Pose calibration**: extend the calibration CLI with POINT / FIST / OPEN_PALM stages and derive the hard gates in `geometry.py` from data.
- Replace the OpenCV window with a small native transparent HUD (state, cursor mode, warnings) so the app can run without a preview.

Acceptance: each gesture has a trace-replay test and a measured FP rate.

### M4 — Product shell (4–8 sessions)

- Menu-bar app: start/stop, camera picker, profile picker, calibration wizard, permission onboarding (Camera, Accessibility with the correct responsible app), launch at login.
- Settings as a typed `Settings` dataclass loaded from `~/Library/Application Support/HoloControl/config.toml`; `config.py` constants become defaults.
- Packaging decision: see `docs/adr/0001-app-shell-and-packaging.md` (T22).
  Evaluated with measured startup cost, installed footprint, and dependency
  reality rather than estimates; proposes the Python bundle (option A) as a
  first shippable step, with the native Vision-framework port (option C)
  named as a candidate second phase pending the open questions the ADR
  lists (a real 5-minute session trace, and the cost of losing MediaPipe's
  3D world landmarks that the fist-veto and pinch-support signals consume).
  Status: proposed, awaiting the project owner's confirmation.
- Code signing, notarization, crash-free logging with rotation.

Acceptance: a friend installs a `.dmg`, grants permissions from the wizard, and controls Finder within five minutes without reading docs.

### M5 — Jarvis layer: face, context, assistant (research track, parallel)

- Face Landmarker (MediaPipe, local) for 52 blendshapes: attention, fatigue, surprise, smile. Same privacy rule: numbers only, opt-in, never stored.
- Context model: "user looked away for 20 s", "frustration spike after three failed double-clicks" -> HUD hint or assistant message.
- Assistant integration (optional, opt-in): text-only events to a Claude model, with a local rule engine as the default; voice in/out later.
- Explicitly not in scope until M2–M4 are done; prototype in a separate `experiments/` package so it cannot destabilize the input path.

### M6 — Beyond the desktop

- Action protocol (`protocol/`): serializable `Intent` events (Move, Click, Scroll, Gesture) over a local socket; adapters for macOS, Linux/X11, ROS2, smart-home. The `Session` already emits these internally after M1.
- 3D/AR: depth camera or two-camera triangulation; hand in world space; spatial UI prototypes.

## 4. Decisions to record as ADRs (`docs/adr/`)

1. Python + MediaPipe vs Apple Vision framework for landmarks. Folded into
   ADR 0001 (packaging), since the two decisions share the same evidence.
2. Packaging: Python bundle vs Swift shell vs native port. **Recorded**:
   `docs/adr/0001-app-shell-and-packaging.md` (proposed, T22).
3. Double-click strategy if `clickState=2` is not honored.
4. Scroll gesture choice and event type.
5. Assistant integration boundary (what data may leave the machine, if any).

## 5. Quality bar

- Unit tests for every state machine transition and every safety edge.
- Trace replay test for every real-world bug fixed.
- `ruff`, `mypy --strict` on `src/`, CI on macOS.
- Every OS-input change reviewed by `input-safety-reviewer` before commit.
- Metrics reported per session: latency p50/p95, FP clicks, success rates.

## 6. Execution: the prompt pack

M0 through M2 are already written out as twenty-two ready-to-run implementation prompts in `docs/prompts/`, one task per file, in dependency order. Each carries the exact code, the tests to add, the verification commands and a camera retest checklist. See `docs/prompts/README.md` for how to run them.

| Milestone | Prompts |
|-----------|---------|
| M0 consolidate | T01 commit, T02 overlay bugfix, T03 docs, T04 lint/types/CI |
| M1 observability | T05 trace recorder, T06 replay, T12 `Session`, T13 metrics |
| M2 click quality | T07 reasons, T08 pinch lock + drag slop, T09 snap, T10 priming, T11 calibration noise |
| M1 remaining | T13 session metrics, T14 settings and profiles |
| M3 gesture vocabulary | T17 engage/disengage, T18 pose calibration, T19 right click, T20 scroll |
| M4 groundwork | T21 headless & HUD, T22 ADR & app shell |

The ordering deliberately puts the big `main.py` refactor (T12) *after* the replay harness exists, so a golden replay output proves the refactor changed nothing.

M3 (gesture vocabulary), the rest of M4 (menu-bar app), M5 (face) and M6 (beyond the desktop) have no prompts yet beyond T17–T22. Write them after M2 lands and the measured double-click success rate is above 90%.

## 7. How a session works

1. Pick the next prompt file; give the model `docs/prompts/00_SYSTEM_PROMPT.md` first, then the task.
2. Implement in a worktree branch; tests first for state machines.
3. `uv run pytest -q`, `ruff`, `mypy`; run `input-safety-reviewer` for platform/ changes.
4. Run the prompt's camera retest checklist and record a trace.
5. Commit with the message the prompt supplies; update `CHANGELOG.md`.