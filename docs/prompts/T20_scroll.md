# TASK T20 — Scrolling

## Goal

Add scrolling, the last input primitive needed for ordinary computer use.
Scroll wheel events are a new OS event type, so this gets the same treatment
as the right button: an explicit flag, a safety review, and a hard cap on
what it can emit.

Depends on T18 (pose calibration) and T19 (the multi-channel button
structure).

## Step 0 — Choose the gesture from the T18 data

Read the confusion matrix the user produced in T18 and pick accordingly:

- **If `TWO_FINGER` is RELIABLE or USABLE**: use it. Holding the index and
  middle extended and moving the hand scrolls, which mirrors a trackpad's
  two-finger scroll and is immediately learnable.
- **If `TWO_FINGER` is UNRELIABLE**: fall back to **pinch-hold plus the
  FIST clutch released**, i.e. a dedicated modal scroll: pinch with the
  thumb and *ring* finger to enter scroll mode, then move. State clearly in
  your report which option you took and why.

Do not implement both. State the choice at the top of your report and put the
reasoning in the config comment.

## Step 1 — Config

```python
# ------------------------------------------------------------------ #
# Scrolling
# ------------------------------------------------------------------ #

# Gesture chosen from the measured pose confusion matrix; see the commit
# message and docs/reports for the data behind this choice.
SCROLL_ENABLED: bool = True

# Hand travel (normalized units) to one notch of scroll.  Derived from the
# cursor's own points-per-unit so scrolling and pointing feel consistent.
SCROLL_UNITS_PER_NOTCH: float = 0.06

# Hard cap on scroll emitted per frame.  A tracking glitch that produced a
# large delta would otherwise fling a document hundreds of lines; the cap
# turns the worst case into a small jump.
SCROLL_MAX_LINES_PER_FRAME: float = 8.0

# Frames the scroll pose must be held before scrolling starts, so passing
# through the pose on the way to something else does not scroll.
SCROLL_CONFIRM_FRAMES: int = 4

# Horizontal scrolling is off by default: it is rarely wanted and easy to
# trigger by accident while scrolling vertically.
SCROLL_HORIZONTAL_ENABLED: bool = False
```

## Step 2 — A pure scroll controller

Create `src/holocontrol/platform/scroll.py`:

```python
"""Pure scroll decision layer.

Converts hand movement, while the scroll gesture is held, into discrete
scroll deltas.  It holds no clock and touches no OS: the caller feeds it the
pose, the per-frame hand delta and dt, and it returns how much to scroll.

The accumulator matters.  Hand movement is continuous but scroll events are
discrete, so fractional movement is banked until it crosses a notch and the
remainder is carried.  Without that, slow deliberate scrolling would emit
nothing at all.
"""


@dataclass(frozen=True)
class ScrollDecision:
    active: bool
    lines_y: float
    lines_x: float
    state: str
    """ARMING / SCROLLING / IDLE, for the overlay."""
    capped: bool = False


class ScrollController:
    def __init__(self, *, units_per_notch=..., max_per_frame=...,
                 confirm_frames=..., horizontal=...) -> None: ...

    def update(self, scroll_pose_active: bool, hand_dx: float,
               hand_dy: float, dt: float) -> ScrollDecision: ...

    def reset(self) -> None: ...
```

Rules:

- The pose must be held for `confirm_frames` consecutive frames before any
  scroll is emitted. During arming, movement is accumulated but discarded on
  the transition, so the cursor's approach into the pose does not scroll.
- While scrolling, bank `hand_delta / units_per_notch` and emit the whole
  notches, carrying the remainder.
- Clamp each frame's emission to `max_per_frame` and set `capped`.
- Reset the accumulator when the pose is released, so a new scroll starts
  from zero.
- With `horizontal` false, `lines_x` is always `0.0` and horizontal movement
  is ignored entirely, not banked.

## Step 3 — Cursor movement during scroll

While scrolling, the pointer must not move. Add `SCROLL` to `MovementState`
and suppress cursor deltas in the controller while the scroll controller
reports `SCROLLING`, in the same way the pinch lock suppresses them.

## Step 4 — The backend

Add `MacOSScrollOutput` to `platform/macos_cursor.py`:

```python
    def scroll(self, lines_y: float, lines_x: float = 0.0) -> None:
        """Post one scroll wheel event.  Line units, not pixels."""
```

Use `CGEventCreateScrollWheelEvent` with
`kCGScrollEventUnitLine` and the appropriate wheel count. Follow the existing
backend pattern exactly: lazy Quartz import, a `disable()` latch, no retry
after a failure.

There is no "stuck scroll" equivalent of a stuck button, but there is a
runaway: assert the cap in the backend as well as in the controller, so a
future caller bug cannot fling the page. Defence in depth is cheap here.

Update the allowed-event list in `CLAUDE.md`, `platform/__init__.py` and the
README, and run `input-safety-reviewer`.

## Step 5 — Wiring

- `Session` owns a `ScrollController` and populates new `SessionFrame`
  fields: `scroll_lines_y`, `scroll_lines_x`, `scroll_state`.
- Scrolling is suppressed when the control gate is disengaged, exactly like
  the buttons.
- Never scroll while a button is down. Assert this in `Session` and add a
  test: a held click plus the scroll pose emits no scroll.
- `RealOutput.apply` performs the scroll after movement and before the button
  edge.
- CLI flag `--real-scroll`, requiring `--real-cursor`.
- Overlay: a `SCROLL` block with the state, the banked remainder and a cap
  warning. Trace: the three new fields.

## Step 6 — Tests

Create `tests/test_scroll.py`:

1. `test_no_scroll_before_the_confirm_frames`
2. `test_movement_during_arming_is_discarded` — approaching the pose does not
   produce a scroll on the frame it arms.
3. `test_fractional_movement_accumulates_into_a_notch` — several sub-notch
   frames eventually emit exactly one notch.
4. `test_remainder_is_carried_not_dropped` — the sum over many frames matches
   the total distance within one notch.
5. `test_per_frame_cap_limits_a_glitch` — a huge delta emits at most the cap
   and sets `capped`.
6. `test_releasing_the_pose_resets_the_accumulator`
7. `test_horizontal_is_ignored_when_disabled` — and not banked, so enabling
   it later does not release a stored burst.
8. `test_cursor_does_not_move_while_scrolling`
9. `test_no_scroll_while_a_button_is_held`
10. `test_no_scroll_while_disengaged`
11. `test_backend_enforces_the_cap_independently`
12. `test_direction_sign_matches_natural_scrolling` — moving the hand up
    scrolls the content the way the user expects; document the convention in
    the test name and the config.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
grep -rn "kCGEvent\|kCGScroll" src/holocontrol/platform/macos_cursor.py
```

## DONE WHEN

- [ ] The gesture choice is justified by the T18 confusion matrix
- [ ] Scrolling needs a held pose and never fires on the way into it
- [ ] Fractional movement accumulates; the remainder is carried
- [ ] A glitch is capped in both the controller and the backend
- [ ] No scroll while a button is held or while disengaged
- [ ] Twelve tests pass, full suite passes
- [ ] `input-safety-reviewer` approves the new event type

## FORBIDDEN

- Do not implement both candidate gestures.
- Do not enable horizontal scrolling by default.
- Do not emit scroll and cursor movement in the same frame.

## Commit

```bash
git add -A
git commit -m "feat: scrolling from a held gesture

Hand movement while the scroll gesture is held is banked into discrete
scroll notches, with the remainder carried so slow deliberate scrolling
still works. The gesture must be held for several frames, so passing through
it does not scroll, and the pointer stays put while scrolling. A per-frame
cap is enforced in both the pure controller and the backend, because a
tracking glitch that flung a document hundreds of lines would be the worst
failure this feature can have."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --real-scroll --pinch-profile pinch_profile_v4.json
```

1. Uzun bir web sayfası aç. Scroll jestini yap ve elini yukarı aşağı gezdir:
   yön doğru mu, hız doğal mı?
2. Yavaş ve küçük hareket: hiç kaymıyor mu, yoksa azar azar kayıyor mu?
   Azar azar kaymalı.
3. Jeste girip çıkarken istemsiz kayma oluyor mu?
4. Scroll sırasında imleç hareket ediyor mu? Etmemeli.
5. Bir dosyayı pinch ile tutarken scroll jesti yapmayı dene: kaymamalı.
6. `SCROLL_UNITS_PER_NOTCH` hızını nasıl buldun? Çok hızlıysa değeri
   büyütmemiz, çok yavaşsa küçültmemiz gerekiyor.
