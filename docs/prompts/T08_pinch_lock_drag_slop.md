# TASK T08 — Stop the cursor drifting while the user pinches

## Goal

Two problems with one cause: the cursor moves while the fingers close, so a
click lands off target and the second pinch of a double-click is too far from
the first. Fix it with two independent guards:

1. **Pinch lock** — the cursor stops moving while the pinch is closing or
   releasing, and for a short window after the button goes down.
2. **Drag slop** — while the button is held, no movement is sent to the OS
   until the hand has travelled a deliberate distance, so a click is a click
   and a drag is a drag.

Depends on T07 (you should know from the report that distance is the problem).

## Why the cursor drifts

The gain chain is `hand_delta * CURSOR_BASE_GAIN (1.4) * relative_gain
(0.6–4.5) * CURSOR_REAL_POINTS_PER_UNIT (1600)`. A hand-anchor shift of
0.005 normalized units, about three pixels in a 640-pixel frame, becomes
roughly eleven logical points on screen. Closing the thumb changes the hand
silhouette, and the `INDEX_MCP_HYBRID` anchor weights the index MCP at 0.55,
so a pinch typically drags the cursor 10–45 points.

## Step 1 — Config

Add to `src/holocontrol/config.py`, in a new section at the end:

```python
# ------------------------------------------------------------------ #
# Pinch-onset cursor stabilization
# ------------------------------------------------------------------ #

# While the pinch state machine is CLOSING or RELEASING the fingers are
# moving, which drags the palm/index anchor and therefore the cursor.  The
# cursor is held still through those states and for a short window after
# PINCH_START, so a click lands where the user aimed and the second pinch of
# a double-click starts near the first.  The hand filters keep running during
# the lock, so there is no jump when it lifts.
CURSOR_PINCH_LOCK_ENABLED: bool = True

# How long the cursor stays locked after PINCH_START, in milliseconds.
# Long enough to cover the finger-contact transient (measured pinch closure
# takes roughly 3-5 frames at 30 fps), short enough that a deliberate drag
# still feels immediate.
CURSOR_PINCH_LOCK_MS: float = 150.0

# Drag slop: while the button is held, movement is not sent to the OS until
# the cursor would have travelled this many logical points in total.  Below
# it the interaction is a click; above it, a drag begins and every subsequent
# frame is sent.  Set from the measured cursor travel during a click
# (see the T07 double-click report) plus a margin.
CURSOR_DRAG_SLOP_POINTS: float = 8.0
```

## Step 2 — Add the `PINCH_LOCK` movement state

In `src/holocontrol/cursor/types.py`, add to the `MovementState` enum:

```python
    PINCH_LOCK = "PINCH_LOCK"
```

and extend that enum's docstring to mention it.

## Step 3 — Implement the lock in `CursorController`

Open `src/holocontrol/cursor/controller.py`.

### 3a — constructor

Add two parameters after the existing ones:

```python
        pinch_lock_enabled: bool = config.CURSOR_PINCH_LOCK_ENABLED,
        pinch_lock_ms: float = config.CURSOR_PINCH_LOCK_MS,
```

and in the body:

```python
        self._pinch_lock_enabled = pinch_lock_enabled
        self._pinch_lock_s = max(0.0, pinch_lock_ms / 1000.0)
        self._clock = 0.0
        self._pinch_lock_until = float("-inf")
        self._frame_pinching = False
```

Note the last line: `_frame_pinching` is currently created inside `update()`
and read with `getattr` in `_snapshot`. Initialise it properly here and
replace the `getattr(self, "_frame_pinching", False)` in `_snapshot` with
`self._frame_pinching`.

Add to `reset()`:

```python
        self._clock = 0.0
        self._pinch_lock_until = float("-inf")
        self._frame_pinching = False
```

### 3b — advance the clock

The controller must not read the wall clock; it accumulates the `dt` it is
given. At the very top of `update()`, right after `dt = _clamp_dt(dt)`:

```python
        self._clock += dt
```

### 3c — decide the lock

In `update()`, after `pose_fist` and `pinch_override` are computed, add:

```python
        pinch_state = reading.pinch_state if reading is not None else ""
        pinch_locked = self._update_pinch_lock(pinch_state, action)
```

and add this method to the class:

```python
    def _update_pinch_lock(self, pinch_state: str, action: Action) -> bool:
        """True when the cursor must hold still because a pinch is in motion.

        CLOSING and RELEASING are the states in which the fingers are moving
        and therefore dragging the anchor; each of those frames also refreshes
        the post-START window so the lock does not lift mid-transition.
        PINCH_HOLD deliberately does not extend the window -- otherwise a
        real drag could never start.
        """
        if not self._pinch_lock_enabled:
            return False
        if pinch_state in ("CLOSING", "RELEASING"):
            self._pinch_lock_until = self._clock + self._pinch_lock_s
            return True
        if action is Action.PINCH_START:
            self._pinch_lock_until = self._clock + self._pinch_lock_s
            return True
        return self._clock < self._pinch_lock_until
```

### 3d — apply the lock

Pass `pinch_locked` into `_update_relative` as a new keyword parameter
`pinch_locked: bool = False`, and inside `_update_relative`, immediately
after `filtered` is computed and the `self._prev_filtered_hand is None`
baseline branch, insert:

```python
        if pinch_locked:
            # Keep tracking the hand so the filters stay current, but emit no
            # cursor movement: when the lock lifts there is no accumulated
            # jump because the baseline moved with the hand.
            self._prev_filtered_hand = filtered
            self._prev_filtered_dx = 0.0
            self._prev_filtered_dy = 0.0
            return self._snapshot(
                active=True,
                raw=anchor,
                comfort_warning=comfort_warning,
                movement_state="PINCH_LOCK",
                suppress_reason="PINCH_LOCK",
            )
```

Also pass `pinch_locked` from `update()` to `_update_absolute` and apply the
same early return there, so both tracking modes behave identically.

Important: the `PINCH_OVERRIDE` override state must not mask `PINCH_LOCK`.
Apply the lock check **before** the `override_state` is used.

## Step 4 — Implement the drag slop

In `src/holocontrol/platform/button.py`, add this pure class at the end:

```python
class DragGate:
    """Suppresses OS movement until a held button has travelled far enough.

    A pinch that is meant as a click still moves the cursor a little, because
    closing the fingers shifts the hand anchor.  Sending those points to the
    OS turns a click into a tiny drag, which is why files do not open and
    text gets selected accidentally.  The gate accumulates the movement while
    the button is down and stays closed until the total passes the slop
    radius; from then on the interaction is a drag and every frame passes.

    Pure: it holds no clock and touches no OS.
    """

    def __init__(self, slop_points: float) -> None:
        self._slop = max(0.0, float(slop_points))
        self._travelled = 0.0
        self._engaged = False

    @property
    def engaged(self) -> bool:
        """True once the movement passed the slop radius (a real drag)."""
        return self._engaged

    @property
    def travelled_points(self) -> float:
        return self._travelled

    def on_button_down(self) -> None:
        self._travelled = 0.0
        self._engaged = False

    def on_button_up(self) -> None:
        self._travelled = 0.0
        self._engaged = False

    def allow(self, dx_points: float, dy_points: float) -> bool:
        """Accumulate a movement and report whether it may be sent."""
        if self._engaged:
            return True
        self._travelled += (dx_points * dx_points + dy_points * dy_points) ** 0.5
        if self._travelled > self._slop:
            self._engaged = True
            return True
        return False
```

Export `DragGate` from `src/holocontrol/platform/__init__.py`.

## Step 5 — Wire the gate into the loop

In `src/holocontrol/main.py`:

1. Create it next to `button_controller`:

```python
            drag_gate = DragGate(config.CURSOR_DRAG_SLOP_POINTS)
```

   (and `drag_gate = None` in the `else`/failure paths, like the others).

2. In the movement block, where `real_backend.move_by(...)` is called, gate
   it when the button is down:

```python
                if real_frame.emit and real_backend is not None:
                    send = True
                    if dragged and drag_gate is not None:
                        send = drag_gate.allow(*real_frame.delta_points)
                        if not send:
                            drag_suppressed_count += 1
                    if send:
                        output_start = time.perf_counter()
                        try:
                            real_backend.move_by(*real_frame.delta_points, dragged=dragged)
                            ...
```

   Keep the existing exception handling inside the `if send:` branch. Add
   `drag_suppressed_count = 0` to the display variables at the top.

3. Reset the gate on the button edges: call `drag_gate.on_button_down()` in
   the `LEFT_DOWN` branch and `drag_gate.on_button_up()` in the `LEFT_UP`
   branch and in the emergency branch.

4. Show it in the panel and the trace: add `DRAG GATE  OPEN|closed (N pt)` to
   the button panel lines, and `"drag_gate_engaged"` plus
   `"drag_suppressed"` to the trace `button` dict.

## Step 6 — Tests

Create `tests/test_pinch_lock.py`:

1. `test_cursor_does_not_move_while_pinch_is_closing` — drive
   `CursorController.update` with a hand that is translating steadily and a
   reading whose `pinch_state` is `"CLOSING"`; assert `movement_state ==
   "PINCH_LOCK"` and `cursor_dx == 0.0 and cursor_dy == 0.0`.
2. `test_lock_expires_after_the_window` — send `PINCH_START` once, then
   `PINCH_HOLD` frames with `dt=0.05`; assert the first frames are
   `PINCH_LOCK` and that after more than `CURSOR_PINCH_LOCK_MS` the state
   returns to `MOVING`.
3. `test_pinch_hold_does_not_extend_the_lock` — the same, and assert a drag
   is possible 200 ms after start.
4. `test_no_jump_when_the_lock_lifts` — move the hand a large distance while
   locked, then unlock; assert the first unlocked frame's `cursor_dx` is
   small (one frame of movement), not the accumulated distance.
5. `test_lock_disabled_by_config_flag` — construct with
   `pinch_lock_enabled=False` and assert movement is never `PINCH_LOCK`.

Create `tests/test_drag_gate.py`:

6. `test_gate_blocks_small_movements` — slop 8, feed five moves of 1 point,
   assert every `allow` returned `False` and `engaged` is `False`.
7. `test_gate_opens_after_the_slop_and_stays_open` — feed moves totalling
   9 points, assert `allow` returned `True` at the crossing and for every
   subsequent call, including a tiny one.
8. `test_gate_resets_on_button_down` — engage it, call `on_button_down`,
   assert `engaged` is `False` again.
9. `test_zero_slop_allows_everything` — `DragGate(0.0)` opens on the first
   non-zero move.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay ~/holo_dbl_before.jsonl --double-click-report
```

The replay report now runs the new logic against the **old** recording. The
`cursor travel while button down` numbers should drop sharply compared with
T07. Paste both reports side by side.

## DONE WHEN

- [ ] `PINCH_LOCK` appears in `MovementState` and in the overlay
- [ ] The controller uses its own accumulated clock, never `time.*`
- [ ] `DragGate` is pure and exported
- [ ] Nine tests pass, and the full suite passes
- [ ] The replay report shows less cursor travel during clicks

## FORBIDDEN

- Do not call `time.monotonic()` or `time.time()` inside
  `cursor/controller.py` or `platform/button.py`.
- Do not change the gesture state machine in this task.
- Do not change `CURSOR_BASE_GAIN` or any gain constant to "fix" the drift.
  The lock is the fix; lowering the gain would make the whole cursor sluggish.

## Commit

```bash
git add -A
git commit -m "feat: hold the cursor still during pinch onset and add drag slop

Closing the fingers shifts the hand anchor, and with the current gain that
is 10-45 logical points of cursor drift, which is why clicks land off target
and the second pinch of a double-click is rejected as too far. The cursor
now holds still while the pinch state machine is CLOSING or RELEASING and
for 150 ms after the button goes down, with the hand filters still running
so nothing jumps when the lock lifts. Separately, a pure DragGate withholds
movement from the OS until a held button has travelled past a slop radius,
so a click stays a click and a drag still starts promptly."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_mp01021.json --trace ~/holo_after_T08.jsonl
```

1. Küçük bir düğmeye 10 kez tek tık: imleç pinch sırasında yerinde duruyor mu?
   Panelde `PINCH_LOCK` görünüyor mu?
2. Bir dosyayı pinch ile tut ve sürükle: sürükleme küçük bir kasıtlı
   hareketten sonra başlıyor mu, parmak kapanırken değil?
3. 10 kez çift pinch: kaç tanesi dosyayı açtı? T05'teki sayıyla karşılaştır.
4. Kaydı sakla, T09'a gireceğiz.
