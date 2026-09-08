# TASK T30 — Attention, fatigue and expression signals

## Goal

Turn the raw face blendshapes into three slow, readable signals: is the user
looking at the screen, are they tiring, and what is their expression. Show
them in the web page. Do not act on them.

This is the first piece of the "Jarvis" idea: the system sees the user as
well as their hands. It is deliberately advisory only.

Depends on T29.

## The rule that shapes the design

**A face signal must never cause an OS event.** Not a click, not a movement,
not an engage. The reason is not caution for its own sake: expression
inference is far less reliable than pinch detection, and a system that acts
on it would produce actions the user cannot explain or predict, which is the
worst failure mode an input device can have.

Enforce it structurally, the same way T29 does: the context module consumes a
`FaceReading` and produces a `ContextSnapshot`, and nothing in `gestures/`,
`cursor/` or `platform/` may import it. Add a test that greps for the import.

## Step 1 — The module

Create `src/holocontrol/context.py`:

```python
"""Slow context signals derived from face expression coefficients.

Attention, fatigue and expression change over seconds and minutes, not
frames, so every signal here is a smoothed estimate over a window with an
explicit confidence.  A momentary blink is not fatigue and a single frame of
a raised brow is not surprise.

Advisory only.  Nothing in this module may influence an OS event; expression
inference is far less reliable than pinch detection, and acting on it would
produce behaviour the user cannot predict.  The gesture, cursor and platform
packages must not import this module.

Pure: it takes readings and elapsed time as arguments and holds no clock.
"""
```

### Attention

The user is looking at the screen when the head is roughly forward and the
eyes are open.

```python
CONTEXT_ATTENTION_MAX_YAW_DEGREES: float = 25.0
CONTEXT_ATTENTION_MAX_PITCH_DEGREES: float = 20.0
CONTEXT_ATTENTION_MIN_EYE_OPENNESS: float = 0.35
# Seconds of continuous away-looking before attention is reported as lost.
# Long enough that glancing at the keyboard does not count.
CONTEXT_ATTENTION_AWAY_SECONDS: float = 2.0
```

Output: `attention` as `PRESENT`, `AWAY`, or `UNKNOWN` when no face is
detected, plus the seconds spent in the current state. `UNKNOWN` matters:
absence of a face is not evidence of inattention, and reporting it as `AWAY`
would be a lie the UI would display.

### Fatigue

Two established, simple indicators, both from blendshapes:

- **Blink rate**: count `eyeBlinkLeft` and `eyeBlinkRight` crossings above a
  threshold, per minute, over a rolling window.
- **Eye openness trend**: the slope of mean openness over the window.

```python
CONTEXT_FATIGUE_WINDOW_SECONDS: float = 180.0
CONTEXT_BLINK_THRESHOLD: float = 0.5
CONTEXT_BLINK_RATE_ELEVATED: float = 26.0   # blinks per minute
```

Report `fatigue` as `LOW`, `ELEVATED` or `UNKNOWN`, with the blink rate and
the trend as numbers, and a `confidence` that is low until the window has
filled. State plainly in the docstring that this is a coarse heuristic and
not a medical or safety signal. Do not name it "drowsiness".

### Expression

Map blendshape groups to a small vocabulary, each with a score:

| Expression | Driving blendshapes |
|---|---|
| `NEUTRAL` | nothing else above threshold |
| `SMILE` | `mouthSmileLeft`, `mouthSmileRight` |
| `FROWN` | `browDownLeft`, `browDownRight`, `mouthFrownLeft`, `mouthFrownRight` |
| `SURPRISE` | `browInnerUp`, `browOuterUpLeft`, `browOuterUpRight`, `jawOpen` |
| `SQUINT` | `eyeSquintLeft`, `eyeSquintRight` |

Take the mean of each group, smooth it with the same EMA the gesture layer
uses, and report the winner only when it exceeds `CONTEXT_EXPRESSION_MIN_SCORE`
and leads the runner-up by `CONTEXT_EXPRESSION_MIN_MARGIN`. Otherwise
`NEUTRAL`. This mirrors the pose classifier's margin rule, and for the same
reason: an ambiguous reading should produce nothing, not a coin flip.

Verify the exact blendshape names against the model's actual output rather
than trusting this table; report any that differ.

### Output

```python
@dataclass(frozen=True)
class ContextSnapshot:
    attention: str
    attention_seconds: float
    fatigue: str
    blink_rate_per_minute: float
    eye_openness_trend: float
    expression: str
    expression_score: float
    confidence: float
    """0..1, low until the windows have filled."""
```

## Step 2 — Events, not just state

A page showing three words is less useful than one that tells you when
something changed. Emit an event when a signal transitions and has been
stable for a debounce period:

```python
@dataclass(frozen=True)
class ContextEvent:
    kind: str        # "attention_lost", "attention_regained",
                     # "fatigue_elevated", "expression_changed"
    detail: str
    t: float
```

Debounce each transition so a glance away does not produce a pair of events.
Log them through T25 at INFO with source `context`. They are the raw material
for a future assistant layer, and having them in the log now means that layer
can be designed against real recorded data rather than guesses.

## Step 3 — Surface it

Add a **Context** pane to the web page (T28), below the live signals:

```
attention    PRESENT   (4 m 12 s)
fatigue      LOW       blink rate 14/min, openness trend  +0.01     confidence 0.8
expression   NEUTRAL
```

Grey the whole pane and show `face tracking off` when it is off, rather than
hiding it, so the feature is discoverable.

Show the confidence, always. A signal presented without its confidence
invites more trust than it has earned.

## Step 4 — Tests

Create `tests/test_context.py`. Feed synthetic `FaceReading` sequences.

1. `test_attention_present_when_facing_forward_with_open_eyes`
2. `test_attention_needs_sustained_away_before_reporting_lost` — a one-second
   glance does not trigger it.
3. `test_attention_is_unknown_when_no_face_is_detected` — not `AWAY`.
4. `test_blink_rate_counts_crossings_not_frames` — a blink held for ten
   frames is one blink.
5. `test_fatigue_confidence_is_low_until_the_window_fills`
6. `test_fatigue_elevated_above_the_rate_threshold`
7. `test_expression_requires_score_and_margin` — two groups close together
   yield `NEUTRAL`.
8. `test_expression_is_smoothed` — a single frame of a strong smile does not
   flip it.
9. `test_events_are_debounced`
10. `test_snapshot_has_no_face_landmarks`
11. `test_no_gesture_cursor_or_platform_module_imports_context` — grep the
    three packages and assert the import is absent. This is the structural
    guarantee.
12. `test_context_holds_no_clock` — grep the module for `time.`.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
grep -rn "from holocontrol.context\|import context" src/holocontrol/gestures src/holocontrol/cursor src/holocontrol/platform
```

The last command must print nothing.

## DONE WHEN

- [ ] Three signals with explicit windows, thresholds and a confidence
- [ ] `UNKNOWN` is distinct from a negative reading everywhere
- [ ] Events are debounced and logged
- [ ] The web page shows the pane, with confidence, greyed when face is off
- [ ] No gesture, cursor or platform module imports context, proven by a test
- [ ] Twelve tests pass, full suite passes

## FORBIDDEN

- Do not let any context signal reach an OS event.
- Do not call it drowsiness detection or present it as a safety feature.
- Do not display a signal without its confidence.
- Do not store face landmarks in the snapshot or the log.

## Commit

```bash
git add -A
git commit -m "feat: attention, fatigue and expression as advisory signals

Three slow signals derived from face blendshapes over explicit windows, each
reported with a confidence and with UNKNOWN kept distinct from a negative
reading. Transitions are debounced and logged, which gives a future
assistant layer real recorded data to be designed against.

Advisory only, and structurally so: the gesture, cursor and platform packages
cannot import this module, and a test enforces it. Expression inference is
far less reliable than pinch detection, and a system that acted on it would
produce behaviour the user could not predict."
```

## User checklist (kamera testi — bu adımı sen yap)

1. Yüz takibini aç, arayüzdeki Context panelini izle.
2. Ekrana bak, sonra 3 saniye başka yöne bak: `attention` doğru değişiyor mu?
   Bir anlık göz kaydırmada değişmemeli.
3. Gülümse, kaşlarını çat, şaşır: ifade doğru mu, yoksa titriyor mu?
4. Yüzünü kameradan tamamen çek: `UNKNOWN` mı diyor, `AWAY` mi? `UNKNOWN`
   demeli.
5. Yarım saat çalış, `fatigue` ve göz kırpma oranı makul mü?
6. Bu sinyallerin hiçbiri fareyi etkilemiyor, değil mi? Etkiliyorsa bu bir hata.
