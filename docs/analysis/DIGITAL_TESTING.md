# Testing without a camera: what is possible and what is not

Research answer, September 2026. Implemented by prompts T23 and T24.

## The short answer

Most of the system can be tested with no camera and no hands. The pipeline is
already pure below the perception layer, so anything that consumes landmarks
can be driven from a file. What cannot be tested digitally is exactly one
thing: **whether MediaPipe sees your hand correctly, in your room, in your
lighting**. Everything downstream of that can be verified deterministically.

Split the system at the landmark boundary and the picture is clear.

```
camera ──▶ MediaPipe ──▶ landmarks ──▶ gestures ──▶ cursor ──▶ CGEvent ──▶ macOS
        └── not testable ──┘         └──────── fully testable ────────┘   └ partly ┘
           without images                    with scripted numbers          testable
```

## Five layers, in increasing cost

### Layer 1 — Pure unit tests (exists, 604 tests)

Synthetic hands from `tests/hand_factory.py` drive the state machines
directly. Fast, deterministic, no camera. This already covers the gesture
FSM, the cursor filters, the button logic and the double-click rules.

Its blind spot: a synthetic hand is built to satisfy the code's own
assumptions, so it cannot reveal a wrong assumption about real landmark data.

### Layer 2 — Scenario harness (new, T24)

A scripted description of an interaction, expressed in landmark terms, run
through the real `Session`, asserted against an expected event timeline:

```yaml
name: double_click_at_rest
fps: 30
steps:
  - hold: {pose: open_palm, at: [0.5, 0.5], frames: 20}
  - pinch: {close_frames: 4, hold_frames: 6, open_frames: 4}
  - wait: {frames: 8}
  - pinch: {close_frames: 4, hold_frames: 6, open_frames: 4}
expect:
  - LEFT_DOWN: {click_state: 1}
  - LEFT_UP: {click_state: 1}
  - LEFT_DOWN: {click_state: 2}
  - LEFT_UP: {click_state: 2}
```

This is the piece that is missing today and it is the highest-value one. It
tests timing, thresholds and the interaction between subsystems, which is
where every real bug so far has lived, and it does so without a camera, a
hand, or a recording. Adding hand tremor and dropped frames to a scenario
turns it into a robustness test:

```yaml
  - hold: {pose: open_palm, at: [0.5, 0.5], frames: 30, jitter: 0.004, drop_frames: [7, 19]}
```

Because it produces the same event timeline the replay report produces, a
scenario failure and a real-session failure look alike and can be compared.

### Layer 3 — Trace replay (exists, T05 and T06)

Real recorded landmarks from a real session, replayed offline through the
real pipeline. This is the only layer that combines genuine perception data
with deterministic re-execution, which makes it the right home for a
regression corpus: record once, replay forever.

The workflow that should become habit: a bug is reproduced with `--trace`,
the trace is committed as a fixture, the fix is proven by replaying it.

### Layer 4 — Frame sources: video and image files (new, T23)

MediaPipe's `HandLandmarker` accepts arbitrary decoded frames. Two running
modes matter:

- **VIDEO** mode via `detect_for_video(image, timestamp_ms)`. Timestamps must
  be **strictly increasing**; a repeated or backwards timestamp raises. This
  is the mode to use when replaying a recorded video, because the tracker's
  temporal behaviour is part of what you are testing.
- **IMAGE** mode via `detect(image)`, with no timestamp at all. Simpler for a
  static corpus, and it avoids the ordering pitfall entirely.

So a `--source video FILE` or `--source frames DIR` option runs the entire
real application, MediaPipe included, with no camera, deterministically,
as fast as the CPU allows. That is a true end-to-end test: video in, mouse
events out, with the events captured by a fake sink instead of the OS.

This also gives the project a recording workflow: capture a short video once
with any camera app, and every future run of the pipeline can be compared
against it.

### Layer 5 — Public image corpora (optional, licence-bound)

For measuring perception quality rather than pipeline logic:

| Dataset | Size | Annotations | Licence |
|---|---|---|---|
| HaGRID / HaGRIDv2 | 554k / 1.08M images | bounding boxes and gesture class labels, no dense landmarks | CC-BY-ish; the paper and the repository disagree on the exact variant, so read the repository's own licence file before redistributing |
| FreiHAND | 32.5k unique samples | MANO 3D pose and shape, 2D and 3D keypoints | research only, commercial use prohibited |
| InterHand2.6M | ~2.6M frames | 3D keypoints and MANO meshes | CC-BY-NC, non-commercial only |

Read this table as a warning as much as an offer. Two of the three cannot be
used if this ever becomes a product, and none of them contains a pinch-contact
label, which is the signal this project actually depends on. Use them to
answer "is MediaPipe or is our logic at fault", not as a substitute for
recording your own hands.

## What about rendering synthetic hands?

Tempting, and mostly a trap for this project's purposes.

MediaPipe's own hand model was trained partly on rendered synthetic frames, so
detection on renders is not hopeless. But an independent evaluation measured a
real gap: hand detection around 0.41 on real images against 0.31 on synthetic
ones, with noticeably looser landmark agreement. Confidence in those exact
figures is medium, and the direction is what matters.

Conclusion: rendered hands are fine as a smoke test that the pipeline does not
crash and grossly mis-detect, and they are not a ground truth for threshold
tuning. Rendering a photorealistic hand well enough to trust its landmarks is
a research project in itself, and it would answer a question this project does
not have. The scenario harness of layer 2 gives more value for far less work,
because it skips perception entirely and tests the part that actually breaks.

## Verifying the mouse events without moving the mouse

Two approaches, both real:

- **Fake sink** (already exists as dry-run, extend it). The `CursorOutput` and
  button protocols have in-memory implementations. Combined with a frame
  source, this gives a full end-to-end test that asserts an exact event
  sequence with no OS involvement. This is where the regression suite belongs.
- **Loopback event tap**, for the one thing a fake cannot prove: that the
  Quartz calls are formed correctly and actually reach the system.
  `CGEventTapCreate` with `kCGEventTapOptionListenOnly` in a harness process
  observes what `CGEventPost` emitted, so the posted type, location, click
  state and flags can be asserted. It needs **Input Monitoring** permission,
  granted once to the terminal or test runner, and it cannot be granted
  unattended, so this belongs in a manual, occasional check rather than in CI.

Note that posting requires Accessibility and is silently blocked under the App
Sandbox, which is a constraint the packaging decision (T22) has to respect.

## A finding that changes the packaging decision

`VNDetectHumanHandPoseRequest`, Apple's Vision hand API, returns **21
landmarks as 2D normalized points with confidences, and no 3D world
coordinates**. Apple's 3D pose request covers body joints, not hands.

This project's gesture features are deliberately built on MediaPipe's world
landmarks for rotation invariance: the fist veto, the 3D pinch support signal
and the pose evidence all consume them. A native Vision port would therefore
lose the 3D layer and require either rebuilding those features from 2D alone
or writing a 3D lifting step. That moves Option C in T22 from "probably best"
to "expensive, with a real capability loss", and the ADR should say so.

## Recommended setup

Build layers 2 and 4, in that order, and treat them as the standard workflow:

1. `uv run holocontrol --source frames tests/corpus/double_click --fake-output --report`
   runs the whole pipeline over a captured image sequence and prints the event
   timeline.
2. `uv run holocontrol-scenario tests/scenarios/*.yaml` runs the scripted
   scenarios and asserts their timelines. This is what CI runs, because it
   needs neither a camera nor MediaPipe.
3. `uv run holocontrol-replay <trace> --double-click-report` remains the tool
   for diagnosing something the user actually hit.

Each of the three prints the same event-timeline format, so a scenario, a
recorded video and a live session can be compared line by line. That shared
format is the point: it is what makes "it works in the test but not in real
life" a question with an answer.

## What stays manual, honestly

- Whether MediaPipe finds your hand in your lighting at your distance.
- Whether a gesture feels right, which no assertion captures.
- Whether the real macOS cursor lands where the user expected, since Quartz
  delivery to another application cannot be observed from inside this process.

These are three short checks, not a test plan. Everything else can be a file.

## The virtual owner (December 2026)

`holocontrol-virtual-owner` performs every gesture many times: movements that take their
time and are never twice the same, in front of a made-up camera that blurs, trembles, comes
late, misses fast hands and sometimes takes one for the other. `--wrong` lists what came out
wrong, `--write FILE` keeps a recording for the other tools.

**What is measured and what is assumed.** The hand measures like the owner's (fists 1.56
from thumb to index finger and a reach of 0.33, pinches 0.12 to 0.30; see
`REAL_SESSION_2026_10.md`). How much a camera errs is assumed. So compare two versions of
the code with it, and never quote its rates as if they were real life. The first try shows
why the measured part matters: with the synthetic fist of `make_hand_3d`, which reads much
more like a pinch than the owner's does, more than half of the ten-second strolls ended in
a false click. With a fist that measures like the real one none did.

What it found, share that came out right, ordinary camera at 30 pictures a second:

| | before | after |
|---|---|---|
| throw | 64 % | 94 % |
| stretch (grown as much as the hands moved apart) | 74 % | 98 to 100 % |
| click, double click, drag, carry, moving about | 97 to 100 % | the same |

Nearly all lost throws were lost to one or two missed pictures: a hand swung fast is the
one a camera misses, and the swing was then counted from the beginning. In 170 careful
carries none became a throw, before or after. Carrying in haste, stopping dead and opening
the other hand in the same moment did for a while, which a reviewer found: now it must still
be going as the fingers open (`stop_dead`, 180 of 180 right). With 24 pictures a second 88 % of the throws
come out right, with 15 a second 77 %.
