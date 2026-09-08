# TASK T24 — Scripted scenarios: the camera-free test environment

## Goal

Describe an interaction as a short script, generate the landmark stream it
implies, run it through the real `Session`, and assert the event timeline.
No camera, no MediaPipe, no hands, fully deterministic.

This is the highest-value testing work in the project. Every bug so far has
lived in timing and threshold interactions between subsystems, and this is
the only tool that reaches them cheaply. Read
`docs/analysis/DIGITAL_TESTING.md` first.

Depends on T16. Works better after T23 but does not require it.

## Step 1 — Scenario format

JSON, because it is in the standard library and this project does not add a
dependency for a file format. Store scenarios in `tests/scenarios/`.

```json
{
  "name": "double_click_at_rest",
  "fps": 30,
  "hand": "RIGHT",
  "steps": [
    {"op": "hold", "pose": "open_palm", "at": [0.5, 0.5], "frames": 20},
    {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 4},
    {"op": "wait", "frames": 8},
    {"op": "pinch", "close_frames": 4, "hold_frames": 6, "open_frames": 4}
  ],
  "expect": [
    {"event": "LEFT_DOWN", "click_state": 1},
    {"event": "LEFT_UP", "click_state": 1},
    {"event": "LEFT_DOWN", "click_state": 2},
    {"event": "LEFT_UP", "click_state": 2}
  ]
}
```

Operations to support:

| op | meaning | fields |
|---|---|---|
| `hold` | keep a pose in place | `pose`, `at`, `frames`, optional `jitter` |
| `move` | translate the hand linearly | `to`, `frames`, optional `pose`, `jitter` |
| `pinch` | close, hold, open the thumb-index contact | `close_frames`, `hand_frames`, `open_frames` |
| `wait` | hold the current state | `frames` |
| `lose_hand` | emit frames with no hand at all | `frames` |
| `switch_hand` | the detected handedness label flips | `to` |

Optional per-step and top-level `jitter` adds gaussian noise, seeded from the
scenario name so a run is reproducible. Optional `drop_frames` lists frame
indices where no hand is reported, simulating tracking dropouts.

Those last three exist because hand loss, label flips and dropouts are what
break the button logic in real use, and they are almost impossible to
reproduce on purpose in front of a camera.

## Step 2 — The generator

Create `src/holocontrol/scenario.py`:

```python
"""Scripted landmark scenarios.

Turns a short JSON description of an interaction into the landmark stream it
implies, runs it through the real Session with a fake output, and compares
the resulting event timeline against the expectation.

This is not a mock of the pipeline: it is the pipeline, fed numbers instead
of a camera.  Only MediaPipe is absent, which is deliberate -- perception
quality is a separate question with a separate answer.
"""

@dataclass(frozen=True)
class ScenarioStep: ...

@dataclass(frozen=True)
class Scenario:
    name: str
    fps: float
    hand: str
    steps: list[ScenarioStep]
    expect: list[dict]

    @classmethod
    def from_json(cls, path_or_text) -> "Scenario": ...


def generate_frames(scenario: Scenario) -> Iterator[tuple[list[Hand], float, float, int]]:
    """Yield (hands, t, dt, seq) for every frame the scenario describes."""


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    events: list[dict]
    diff: list[str]
    """Human-readable mismatches, empty when it passed."""


def run_scenario(scenario: Scenario, *, profile=None) -> ScenarioResult: ...
```

Build the hands with `tests/hand_factory.py`. That factory currently lives
under `tests/`; move it to `src/holocontrol/synthetic.py` and re-export it
from `tests/hand_factory.py` so the existing 604 tests keep importing it
unchanged. Say in your report that you did this and why: production code
cannot import from the test package.

Interpolate the pinch smoothly. `close_frames` should walk the thumb-index
contact distance from clearly open to touching over that many frames, because
the state machine's trajectory check requires a *decreasing* trend and a step
change would not exercise it. Getting this right is the difference between a
scenario that tests something and one that always passes.

## Step 3 — Matching

An expectation matches an event when the event kind matches and every field
present in the expectation matches. Fields absent from the expectation are
ignored, so a scenario can assert only what it cares about.

The comparison is order-sensitive and exact in length by default. Support a
top-level `"allow_extra": true` for scenarios where surplus events are
acceptable, and say in the failure output which events were unexpected.

The failure output is what makes this tool usable, so make it good:

```
double_click_at_rest FAILED
  step 3 (pinch) produced LEFT_DOWN clickState=1, expected clickState=2
  reason reported by the tracker: REJECTED_TIME (gap 912 ms, window 800 ms)
  timeline:
    [ 24]  0.800  LEFT_DOWN  clickState=1 reason=FIRST_CLICK
    [ 33]  1.100  LEFT_UP    clickState=1 drag=0.0pt clean
    [ 51]  1.700  LEFT_DOWN  clickState=1 reason=REJECTED_TIME
```

Include the decision reason, not just the mismatch. A failing scenario should
tell the reader why, not send them back to the code.

## Step 4 — The runner

```
holocontrol-scenario tests/scenarios/*.json
holocontrol-scenario tests/scenarios/double_click.json --verbose
holocontrol-scenario tests/scenarios/ --json          # machine-readable
```

Register it in `pyproject.toml` next to `holocontrol-replay`. Exit non-zero
when any scenario fails, so CI can run it.

## Step 5 — A starter corpus

Write these scenarios in `tests/scenarios/`. They encode what the project has
learned so far, so each one is a regression guard:

1. `single_click.json` — one pinch, one down, one up, click state 1.
2. `double_click_at_rest.json` — the case above.
3. `double_click_too_slow.json` — a long wait between pinches, expects two
   separate single clicks with reason `REJECTED_TIME`.
4. `double_click_too_far.json` — the hand moves between pinches, expects
   `REJECTED_DISTANCE`.
5. `drag.json` — pinch, move a long way, release; expects a down, movement
   past the drag slop, an up, and no double-click history.
6. `click_with_tremor.json` — a click with jitter, expects a clean click
   anyway. This is the pinch-lock regression.
7. `hand_lost_mid_pinch.json` — pinch, then `lose_hand`, expects exactly one
   emergency release and no stuck button.
8. `label_flip_mid_pinch.json` — `switch_hand` during a hold, expects the
   button to survive because continuity should treat it as the same hand.
9. `ready_pinch.json` — the hand appears already pinched, expects no click at
   all. This is the oldest safety rule in the project.
10. `idle_no_false_clicks.json` — two minutes of an open palm with jitter,
    expects zero events.

Scenario 10 is the false-positive guard and it is the one to run before every
release.

## Step 6 — Tests of the harness itself

Create `tests/test_scenario.py`:

1. `test_generator_produces_the_declared_frame_count`
2. `test_pinch_step_produces_a_decreasing_contact_trajectory` — assert the
   contact distance actually falls monotonically over `close_frames`,
   otherwise the state machine's trajectory gate is never exercised.
3. `test_jitter_is_deterministic_for_a_given_scenario_name` — two runs are
   identical.
4. `test_lose_hand_yields_frames_with_no_hands`
5. `test_matching_ignores_fields_absent_from_the_expectation`
6. `test_matching_is_order_sensitive`
7. `test_extra_events_fail_unless_allow_extra`
8. `test_failure_output_names_the_step_and_the_reason`
9. `test_every_scenario_in_the_corpus_passes` — parametrized over
   `tests/scenarios/*.json`. This is the actual regression suite.
10. `test_runner_exits_non_zero_on_failure`

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-scenario tests/scenarios/
```

All ten scenarios must pass. **If one does not, that is a real finding, not a
scenario to weaken.** Report which, with the timeline, and stop — do not
adjust the expectation to match the current behaviour. A failing scenario
here is exactly the bug this task was built to find.

## DONE WHEN

- [ ] Scenarios are JSON, run through the real `Session`, with a fake output
- [ ] The pinch step produces a genuinely decreasing contact trajectory
- [ ] Failure output names the step, the mismatch and the decision reason
- [ ] Ten corpus scenarios exist and are run by pytest
- [ ] `holocontrol-scenario` exits non-zero on failure
- [ ] The hand factory moved to `src/` and the old import still works
- [ ] Ten harness tests pass, full suite passes

## FORBIDDEN

- Do not weaken a scenario expectation to make it pass.
- Do not add a YAML dependency.
- Do not let production code import from `tests/`.
- Do not mock `Session`; the point is to run the real one.

## Commit

```bash
git add -A
git commit -m "feat: scripted scenario harness for camera-free testing

A scenario is a short JSON description of an interaction; the harness
generates the landmark stream it implies, runs it through the real Session
with a fake output, and compares the event timeline against the expectation.
Only MediaPipe is absent, so this reaches the timing and threshold
interactions where every bug so far has lived, deterministically and without
a camera. The starter corpus encodes what the project has learned: the
double-click rejection paths, the drag slop, hand loss mid-pinch, the label
flip, the ready-pinch guard and a two-minute idle false-positive check."
```
