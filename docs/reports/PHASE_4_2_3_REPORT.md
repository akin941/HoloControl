# PHASE 4.2.3 — Gesture-Aware Double-Click Compensation

Native drag now works, but double-click does not: two physical pinch cycles are
slower than a physical mouse click (finger closing/opening + confirm frames +
release hysteresis at ~30 FPS), so they rarely land inside macOS's real
double-click window.  This phase sets `kCGMouseEventClickState = 2` on a
gesture-qualified second pinch instead of asking the user to pinch at mouse
speed.

---

## 1 — Why native timing was unusable with pinch

The gesture pipeline adds latency at every edge (contact confirmation, HOLD,
release hysteresis, camera FPS).  Two natural pinch cycles are therefore slower
than the two physical clicks macOS expects, so the OS never promotes them to a
double-click.

## 2 — Why the first click remains immediate

Single click is NOT delayed.  The first pinch emits `LEFT_DOWN`+`LEFT_UP`
immediately with `clickState=1`.  Only the second pinch's down/up metadata is
changed when it qualifies; there is no "wait to see if a second click comes".

## 3 — Exact gesture double-click window

`CURSOR_DOUBLE_CLICK_WINDOW_SECONDS = 0.8` — this is explicitly the
**HoloControl gesture double-click recognition window** (not a claim that it
mirrors the macOS system double-click interval).  A second pinch beginning
within 0.8 s of a clean first click qualifies.

## 4 — Exact spatial tolerance

`CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS = 20.0` logical points (Quartz
logical/global points, not Retina physical pixels).  Farther than this → two
separate single clicks.

## 5 — Clean-click qualification

Only completed interactions with small movement qualify as the "first" click.
`CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS = 12.0` (logical points) is the max
button-down travel for a "clean click"; small hand jitter still counts.  A
drag, emergency UP, ownership switch, mapping failure, or backend failure never
seeds future double-click history (`ClickSequenceTracker.invalidate()`).

## 6 — clickState implementation

`MacOSLeftButtonOutput.left_down(click_state=1)` / `left_up(click_state=1)`
now call `CGEventSetIntegerValueField(event, kCGMouseEventClickState, n)` on
the created event (verified: sets to 2).  Default stays 1; only a qualified
second pinch gets 2.

## 7 — Event sequences

Single:

```
PINCH #1 START -> LEFT_DOWN  clickState=1
PINCH #1 RELEASE -> LEFT_UP  clickState=1
```

Double (within window + distance):

```
PINCH #1 START -> LEFT_DOWN  clickState=1
PINCH #1 RELEASE -> LEFT_UP  clickState=1
PINCH #2 START -> LEFT_DOWN  clickState=2
PINCH #2 RELEASE -> LEFT_UP  clickState=2
```

Drag (unchanged): DOWN + LEFT_DRAGGED* + UP; drag interaction invalidates any
pending double-click history.

## 8 — History reset behavior

`ClickSequenceTracker.begin_down()` consumes the pending first-click history on
every DOWN (qualified or not).  After a completed `clickState=2` pair the
history is reset, so a third click is `clickState=1` — no triple-click support.

## 9 — Drag regression status

No change to drag: BUTTON DOWN → LEFT_DRAGGED → BUTTON UP is identical.  A
movement that becomes a drag simply invalidates the double-click sequence.

## 10 — Safety reset conditions

Any emergency UP (hand loss, genuine ownership switch, mapping error, output
disable, backend failure) clears the pending double-click history, so an
aborted first interaction can never seed an accidental `clickState=2`.

## 11 — Dry-run / debug fields

Dry-run records `LEFT_DOWN(1)/(2)` and `LEFT_UP(1)/(2)` and posts no CGEvent.
The `BUTTON OUTPUT` panel now adds: `CLICK SEQ` (NONE/FIRST/SECOND),
`CLICK STATE` (1/2), `CLEAN CLICK` (ms ago), `DBL WINDOW` (0.80 s).

## 12 — New tests

`tests/test_phase4_2_3.py` (11 tests): single→1, outside-window→1, too-far→1,
qualified→2, time boundary deterministic, distance boundary deterministic,
invalidate clears pending, post-double reset→1, consume-pending-even-if-
unqualified, missing-position→1, age-in-ms.  `test_phase4_2_1.py` updated for
the `left_down/up(click_state)` dry-run strings (+1 test for state 2).

## 13 — Total tests

**548 passed** (536 + 12), `uv run pytest tests/`.  Import smoke test OK.

## 14 — Performance

`ClickSequenceTracker` is a handful of float comparisons per DOWN/UP edge;
`CGEventSetIntegerValueField` is one call per event.  No per-frame cost on
movement/steady state.  Movement core unchanged (~19.4 µs/frame).

## 15 — Security audit

Allowed (unchanged plus click metadata): cursor movement, `LEFT_DOWN`,
`LEFT_DRAGGED`, `LEFT_UP`, setting `kCGMouseEventClickState`.  Still forbidden:
right-mouse, scroll, keyboard, Spaces/Mission Control, global hooks, network,
telemetry, frame storage, persistence, credentials.  `mediapipe==0.10.21`
unchanged; `pyautogui` unused.  Real mouse never moved/clicked during tests.

## 16 — Exact real-camera retest procedure

Run `--real-cursor --real-left-button`:

1. single pinch → single click (immediate, no delay).
2. two pinches within ~0.8 s, near the same spot → Finder double-click opens.
3. two pinches with a pause > ~1 s → two separate single clicks.
4. two pinches far apart → two separate single clicks.
5. pinch + move → native drag (unchanged); a later pinch is a fresh single
   click, not an accidental double.
6. third rapid pinch → single click (no triple-click).
7. hand loss / FIST / outlier during a pinch → no stuck button, no bad
   double-click.

---

**STOP.**  Phase 4.3 (scroll) was NOT started.  Nothing committed, nothing
pushed.  Awaiting real-camera validation.