# ADR 0001 — Application shell and packaging

- Status: proposed
- Date: 2026-09-13
- Deciders: the project owner (this ADR gathers evidence and recommends;
  it does not itself authorize implementation -- see `docs/adr/README.md`)

## Context

HoloControl runs today as a `uv run holocontrol` CLI invocation from a
terminal the developer already has open. Shipping it to a person who is not
a developer needs an installable application: something with an icon, that
launches without a terminal, that a normal user can grant Camera and
Accessibility permission to, and that they can quit without knowing what a
signal is. T13 (session metrics) and T21 (headless mode + HUD) were built
first specifically so this decision could be made from measured data
instead of a guess about performance and startup cost.

### Measured evidence (this machine, Apple M5, macOS 26, 2026-09-13)

**Startup cost.** Cold Python import of the vision stack, median of 3 runs:

```
import mediapipe, cv2, numpy   : 1.44 s  (1.41 - 1.47 s across 3 runs)
HandTracker() construction     : 0.05 s  (model already cached locally)
total, import -> tracker ready : ~1.5 s
```

This is *not* the same as "time to first tracked frame" in the field: it
excludes camera device open/warm-up (a few hundred ms typically, not
measured here since no physical camera is attached in this environment)
and excludes the one-time model download (T29 measured the face model at
3.76 MB over HTTPS; the hand model is 7.8 MB) on a machine with an empty
cache. **Not measured**: end-to-end wall-clock from process launch to the
first drawn hand overlay on real camera hardware. The user should time this
themselves with `time uv run holocontrol --cursor-debug ...` and a
stopwatch on the first frame appearing.

**Installed footprint** (`du -sh` on this repo's `.venv`):

| Component | Installed size | Wheel (download) size |
|---|---|---|
| `.venv` total | 867 MB | -- |
| `mediapipe==0.10.21` | 115 MB | 46.9 MB (macOS universal2 wheel) |
| `opencv-contrib-python==4.10.0.84` | 172 MB | 63.7 MB (macOS arm64 wheel) |
| `jaxlib` (mediapipe dependency) | 246 MB | 57.7 MB |
| `jax` (mediapipe dependency) | 12 MB | (sdist) |

**A finding that matters more than the raw numbers**: `jax`/`jaxlib`
(258 MB installed, ~28% of `.venv`) are transitive dependencies declared by
the `mediapipe` package, but every log line HoloControl has ever printed
during hand or face inference reads `Created TensorFlow Lite XNNPACK
delegate for CPU` -- the Tasks API (`HandLandmarker`, `FaceLandmarker`)
this project uses runs on TFLite/XNNPACK, not JAX. JAX is almost certainly
pulled in for other MediaPipe "legacy solutions" (holistic, objectron, the
old non-Tasks APIs) that this codebase never imports. This was not
independently verified by tracing MediaPipe's own import graph, but no
`jax` import has ever appeared in a HoloControl log or traceback across the
entire session that produced this ADR. If confirmed, a bundle can likely
exclude `jax`/`jaxlib` entirely, which is a bigger and easier win than
anything else in this table.

**Real 5-minute session numbers (fps p50/p10, hand-detect latency,
end-to-end pipeline latency, click/double-click rates)**: **not measured**.
This needs a real camera session trace from the project owner
(`uv run holocontrol --trace ~/session.jsonl --real-cursor
--real-left-button ...` for five minutes of normal use, then
`uv run holocontrol-replay ~/session.jsonl`). Every number in
`docs/reports/PHASE_*.md` and this codebase's own git history describes
threshold *tuning*, not a recent full-pipeline throughput number on current
hardware; using an old number here would violate this ADR's own rule
against presenting an estimate as a measurement.

**Dependency reality** (from `pyproject.toml` / `uv.lock`, exact versions
pinned):

| Dependency | Version | Ships native binaries | Notes |
|---|---|---|---|
| `mediapipe` | 0.10.21 | Yes (TFLite runtime, native ops) | Pinned below latest deliberately -- later wheels embed Clearcut telemetry (`docs/reports/PHASE_2_6_REPORT.md`). No longer resolvable from PyPI for a fresh install as of this writing (`pip download mediapipe==0.10.21` fails with no matching distribution) -- `uv.lock`'s recorded wheel URLs and hashes are what actually keep this installable; if PyPI removes the file entirely, a vendored copy of the wheel becomes necessary. |
| `opencv-contrib-python` | 4.10.0.84 | Yes | Camera capture + image ops. |
| `numpy` | 1.26.4 | Yes | |
| `pyobjc-framework-quartz` | 11.1 | Bridges to system frameworks, no bundled binary of its own | Cursor/button/scroll input. |
| `pyobjc-framework-cocoa` | 12.2.2 | Same as above | T21 HUD; windowing only. |
| `jax` / `jaxlib` | 0.7.1 | Yes (jaxlib is a large native XLA build) | Transitive via mediapipe; likely unused by the Tasks API this project calls -- see above. |

The hard parts to bundle are `mediapipe` (native TFLite ops, a large
wheel, a PyPI availability risk already realized above) and `opencv`
(large, native, but a mature and very commonly bundled dependency with
established macOS packaging paths).

## Options considered

### Option A — Python application bundle (`briefcase` or `py2app`)

**How it works**: wrap the existing `src/holocontrol` package and its
`.venv` dependencies into a `.app` bundle; a small native launcher starts
the embedded Python interpreter and calls `holocontrol.app.cli.main()`
(headless mode, T21, is exactly the entry point this needs -- no OpenCV
window to manage inside a bundled app).

**What the user installs**: one `.app`, drag-installed or via a signed
`.pkg`/DMG.

**Effort**: Low-to-medium. Everything stays in one language; T21's
headless mode plus the T21 HUD already provide the windowless-engine-plus-
status-indicator shape this needs. The main work is packaging
configuration, not new application logic.

**Risk / hard parts, stated concretely**:

- **Bundling MediaPipe's native libraries.** `briefcase`/`py2app` need to
  correctly locate and include MediaPipe's compiled `.so`/`.dylib` files
  and its `.task` model-loading machinery; MediaPipe is not on either
  tool's list of commonly-bundled packages, so this needs hands-on
  verification, not just following a tutorial.
- **Code-signing a Python framework bundle** requires an Apple Developer
  ID and signing every native binary MediaPipe/OpenCV/jaxlib ship,
  individually, with the correct entitlements.
- **Notarization with a hardened runtime**: Python's dynamic loading and
  MediaPipe's TFLite delegate likely need the
  `com.apple.security.cs.allow-unsigned-executable-memory` (JIT/unsigned
  memory) entitlement or similar -- **not verified**; this needs an actual
  signed build attempt to confirm, not documentation-reading alone.
- **Download size**: even after excluding `jax`/`jaxlib` per the finding
  above, `mediapipe` (115 MB installed) + `opencv` (172 MB installed) +
  the Python runtime itself puts a realistic bundle in the 250-350 MB
  range uncompressed, likely 100-150 MB as a compressed DMG. Not small,
  but not unusual for a camera + ML macOS app.

**Privacy / architecture**: Fully preserved. No architecture changes at
all -- the pure-core/thin-OS-shell split, the capability model, and every
existing test keep working unmodified. This is the only option where that
sentence is trivially true rather than something to re-verify.

### Option B — Swift shell over the headless Python core

**How it works**: a small SwiftUI menu-bar app owns the window chrome,
permissions prompts, and login-item registration; it launches
`holocontrol --headless --control-server` as a child process and talks to
it over the existing T27 control-server HTTP API (already loopback-only,
token-authenticated, and designed for exactly this kind of external
control-plane consumer) rather than inventing a new IPC protocol.

**What the user installs**: one native `.app` (small, since it contains no
MediaPipe/OpenCV) that on first run either bundles or downloads the Python
engine.

**Effort**: Medium-high. Two codebases, two build toolchains, and the
Swift side has to manage the Python child process's lifecycle (start,
health-check, restart-on-crash, clean shutdown -- T21's SIGTERM handling
was written with exactly this kind of external supervisor in mind).

**What the inter-process protocol carries**: telemetry and capability
control only, reusing T27/T28's existing JSON-over-HTTP contract verbatim
(`/api/state`, `/api/telemetry`, `/api/capabilities`, `/api/preview/frame`)
-- no new protocol design needed, which meaningfully de-risks this option
compared to how it might look on paper. **Added latency**: not measured;
expected to be small (local loopback HTTP, already used today for the
browser control panel) but this has never been benchmarked as a
control-loop-critical path because nothing in the actual gesture pipeline
goes through it -- only capability toggles and telemetry display do.

**Risk**: The Python engine still ships as a separate installable
artifact (a `.pkg` or an embedded Python runtime `briefcase` would build
for it), so this does not avoid Option A's bundling problem -- it relocates
the UI/permissions/login-item complexity into Swift while keeping the
packaging complexity in Python underneath it. This is a real cost this
option's proponents should not be allowed to hand-wave away as "the Swift
side handles distribution."

**Privacy / architecture**: Preserved. The Swift shell only ever sees the
same numbers-only telemetry a browser tab already sees today; it has no
more access than T28's web page does, and the capability confirmation
model (mouse_buttons/scroll/face_tracking needing explicit confirmation)
is enforced server-side regardless of which client asks.

### Option C — Native port to Apple's Vision framework

**How it works**: `VNDetectHumanHandPoseRequest` replaces MediaPipe's
`HandLandmarker` entirely, running via CoreML on the Neural Engine instead
of TFLite/XNNPACK on the CPU.

**What the user installs**: a single native (or Python-with-PyObjC-Vision-
bridge) app with no MediaPipe and no OpenCV dependency for hand tracking
-- the largest two entries in the installed-footprint table above simply
disappear. Camera capture would still need something (AVFoundation
directly, likely also via PyObjC, removing `opencv-contrib-python` too if
image processing needs are modest enough).

**Effort**: High. This is a full rewrite of the perception layer, not a
packaging change.

**Risk -- the honest, specific cost, per the roadmap's own instruction not
to just agree that this is "probably best"**:

- **World landmarks.** Independently re-confirming the existing research in
  `docs/analysis/DIGITAL_TESTING.md`: `VNDetectHumanHandPoseRequest`
  provides 21 landmarks as 2D normalized image points with a per-point
  confidence. It does **not** provide 3D world coordinates the way
  MediaPipe's `hand_world_landmarks` does. This is Apple's documented,
  stated behavior for the hand-pose request (Apple's 3D pose API,
  `VNDetectHumanBodyPose3DRequest` / the ARKit body-tracking family, covers
  body joints, not hands) -- **not independently re-verified against a live
  Vision API call in this session** (no Xcode/Vision runtime available in
  this environment); stated with the same confidence as the pre-existing
  research it confirms, not higher.
- **The concrete consequence**: `gestures/geometry.py`'s fist-veto (2D/3D
  conflict resolution), the pinch action's 3D corroboration bonus
  (`PINCH_3D_SUPPORT_BONUS`), and the pose-evidence 3D scores
  (`point_3d_evidence`/`fist_3d_evidence`) all consume MediaPipe's world
  landmarks directly. Losing that signal means either (a) rebuilding an
  approximate 3D lift from 2D landmarks plus their per-point confidence
  (a real computer-vision sub-project, not a rewrite of existing logic),
  or (b) shipping with the 2D-only evidence paths and accepting a measured
  drop in pose/pinch reliability that would need its own T18-style
  calibration pass to quantify. **This is a real capability loss, not a
  swap of equivalent parts** -- exactly the finding that should move this
  option from "probably best" (the roadmap's prior assumption) to
  "expensive, with a real capability loss," per the task that produced this
  ADR.
- **Performance**: Vision's hand-pose request is documented to run
  efficiently on the Neural Engine on Apple Silicon and is widely reported
  to be faster than a CPU/XNNPACK TFLite pipeline for comparable models.
  **Not measured on this machine** -- there is no current HoloControl code
  path that calls Vision, so there is nothing to benchmark yet; any number
  quoted here would be an estimate, which this ADR's own rules forbid
  presenting as data.
- **Permissions**: Vision's hand-pose request needs no permission beyond
  Camera access, which HoloControl already requires. It does **not**
  introduce a new TCC prompt.
- **Test suite survival**: `tests/hand_factory.py`
  (`holocontrol/synthetic.py`)'s synthetic landmark generation, and by
  extension every test built on it (the large majority of the suite), is
  written in terms of MediaPipe's specific 21-point layout and both image-
  and world-space coordinates. The layout is the same 21 points Vision
  also reports (both follow the same well-known hand-landmark convention),
  so pose/pinch geometry math keyed on point *indices* likely survives
  unchanged; every test and code path that reads `hand.world_landmarks`
  (the fist veto, 3D pinch support, 3D pose evidence, and their dedicated
  tests) would need to be rewritten or dropped. **Not counted exactly**
  (would require enumerating every such test individually); rough order of
  magnitude, a meaningful minority of the gesture-layer suite, not most of
  it, since replay/session/cursor/button/platform tests operate on
  `GestureReading`/`SessionFrame` outputs that do not care which backend
  produced them.

**Privacy / architecture**: Fully preserved, and arguably improved --
Vision removes the "no first-party network except the pinned model
download" caveat entirely, since Vision's models ship with the OS instead
of being downloaded and hash-verified at runtime. The pure-core
architecture (gesture/cursor/platform logic never touching the vision
backend directly) is exactly what makes this option's cost *isolable*: the
perception layer is the only thing that would change.

## Decision

**Proposed: Option A (Python application bundle), as a first shippable
step, with Option C explicitly named as a candidate second-phase rewrite
once the missing measurements above exist.**

This is a recommendation, not an authorization to start building --
per `docs/adr/README.md`, the project owner confirms or changes it.

## Rationale

Option A is the only option that ships without first answering questions
this ADR could not measure today (a real 5-minute session's fps/latency,
Vision's actual on-device latency, and the true cost of rebuilding the
3D-dependent gesture signals). It also directly reuses this session's own
prior work end to end: T21's headless mode is precisely "the engine with
no window," T21's HUD is precisely "the always-visible control-state
indicator a bundled app needs," and T27's control server is precisely the
protocol Option B would also need if chosen later -- none of that work is
wasted if the project moves to Option B or C afterward.

The trade-off being accepted: a real, non-trivial packaging effort
(code-signing every native binary, notarization with likely a hardened-
runtime entitlement, and an install size in the low hundreds of MB even
after removing the probably-unused `jax`/`jaxlib` dependency) in exchange
for shipping something real without first committing to a perception-layer
rewrite whose performance and capability-loss numbers do not exist yet.
Option C remains the more architecturally appealing long-term answer if
the 3D-landmark gap turns out to be affordable -- that is exactly the open
question below.

## Consequences

**Becomes easier**: a first real distributable build; validating the
signing/notarization pipeline against a known-working codebase instead of
one mid-rewrite; continuing to use MediaPipe's calibration/replay/scenario
tooling built across T05-T24 without any of it needing revalidation.

**Becomes harder**: nothing architecturally -- this option changes no code
in `src/holocontrol`, only how it is packaged.

**Must be rebuilt or revalidated**: nothing in the gesture/cursor/platform
layers. Packaging-specific things that must be newly built: the
`briefcase`/`py2app` configuration, the signing/notarization pipeline, and
(pending the `jax`/`jaxlib` finding above) a verification that excluding
them does not break `mediapipe`'s Tasks API at runtime.

**Next three implementation tasks**: deliberately not written yet. Per the
task that produced this ADR ("Sketch at least three... Do not write these
before the ADR concludes"), the follow-up prompts (the shell itself, the
first-run permission/calibration onboarding flow, and signing/
notarization/distribution) depend on the project owner actually confirming
this proposal first -- writing them now would be inventing scope ahead of
that decision, not completing it.

## Open questions

1. **Real 5-minute session fps/latency/click-rate numbers**: not measured.
   Needs `--trace` + `holocontrol-replay` from the project owner's own
   camera hardware. Resolves by running the commands in "Measured
   evidence" above.
2. **Whether `jax`/`jaxlib` can be excluded from a mediapipe install
   without breaking `HandLandmarker`/`FaceLandmarker`**: inferred from log
   evidence (only TFLite/XNNPACK ever logs), not independently traced
   through MediaPipe's import graph. Resolves by attempting a `.venv`
   build with `jax`/`jaxlib` stubbed or removed and running the full test
   suite plus a real camera session against it.
3. **Whether code-signing a bundled Python + MediaPipe app needs the
   unsigned-executable-memory entitlement**: not verified. Resolves only by
   attempting a real signed, notarized build and checking Gatekeeper's
   verdict.
4. **Vision framework's actual on-device latency on this hardware, and
   whether 2D-only pose/pinch evidence is "good enough" without a
   rebuilt 3D-lift step**: not measured; would need an actual Vision-based
   prototype (a small standalone `VNDetectHumanHandPoseRequest` harness,
   not a full rewrite) to get real numbers before committing to Option C.
