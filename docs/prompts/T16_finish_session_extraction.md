# TASK T16 — Finish the `Session` extraction: move the button logic in

## Goal

T12 created `Session` but only moved the gesture and cursor half. The button
decision, the double-click decision, the emergency release and the snap were
left behind — and they are now written **twice**, once in `app/loop.py` and
once in `replay.py`. That is the exact duplication T12 was supposed to
remove, and it means a fix applied to one path silently misses the other.

Move that logic into `Session.step`, have both callers consume it, and let
`RealOutput` perform it.

## Step 1 — See the duplication for yourself

Read and quote:

- `src/holocontrol/app/session.py` — note that `SessionFrame` declares
  `button_event`, `button_state`, `click_state`, `double_click_reason`,
  `double_click_age_ms`, `double_click_distance`, `snapped`, `emergency` and
  `drag_suppressed`, and that `step()` never sets any of them.
- `src/holocontrol/app/loop.py` — the button block that computes all of that
  inline.
- `src/holocontrol/replay.py` — the block that reaches into `session.button`
  and `session.clicks` and recomputes the same decisions.

Report the line ranges of the two duplicated blocks before you change
anything. If they have already diverged in behaviour, say exactly how; that
divergence is a live bug and the user needs to know.

## Step 2 — Record the golden output

```bash
uv run holocontrol-replay <a trace file> > /tmp/t16_before.txt
uv run holocontrol-replay <a trace file> --double-click-report >> /tmp/t16_before.txt
```

If no trace file exists, generate one from the synthetic sequence in
`tests/test_replay.py`. The final diff against this file must be empty:
this refactor changes structure, never behaviour.

## Step 3 — Extend `SessionFrame`

Add one field:

```python
    snap_to: tuple[float, float] | None = None
    """Where a promoted second click should be warped before the press."""
```

Also replace the loose `Any` annotations with the real types now that the
imports are available: `readings: dict[str, GestureReading]`,
`cursor: CursorSnapshot`, `real_frame: RealCursorFrame | None`.

## Step 4 — Move the decisions into `Session.step`

New signature:

```python
    def step(
        self,
        hands: list[Hand],
        t: float,
        dt: float,
        seq: int = 0,
        *,
        cursor_position: tuple[float, float] | None = None,
        output_disabled: bool = False,
    ) -> SessionFrame:
```

`cursor_position` is the real cursor position in logical points, read by the
caller before the call; `output_disabled` is whether the real cursor driver
has safely disabled itself. `Session` still touches no OS.

After the existing cursor step, add the logic currently in `loop.py`, in the
same order:

1. `decision = self._button.on_action(action=action, now=t, position=cursor_position)`
2. Emergency check, unchanged in meaning. It triggers while the button is
   down and any of these hold: the cursor snapshot is inactive; the movement
   state is `HAND_SWITCH` with `last_switch_reason == "OWNERSHIP_SWITCH"`;
   the movement state is `MAPPING_GUARD`; `output_disabled` is true. On
   trigger, call `force_up()`, invalidate the click history with
   `CLEARED_ABORT`, and set `emergency` on the frame with the reason string.
3. On `LEFT_DOWN`, ask the click tracker for the decision, set `click_state`,
   `double_click_reason`, `double_click_age_ms`, `double_click_distance`, and
   set `snap_to` when the decision was promoted, the snap is enabled in
   config and a first position exists.
4. On `LEFT_UP`, apply the same clean-click rule and the same three
   invalidation reasons as today.

`Session` must not press, release, warp or move anything. It only decides.

**Copy the conditions exactly.** If you think one of them is wrong, write it
in your report and leave it as it is. A behaviour change here would be
invisible until it produced a stuck button.

## Step 5 — Let `RealOutput` perform a frame

`RealOutput` already has `move`, `press`, `release`, `snap`, `force_release`
and owns the backends. Add one method that applies a whole decided frame, so
neither caller has to re-derive the ordering:

```python
    def apply(self, frame: SessionFrame, real_frame) -> None:
        """Perform the decisions in ``frame`` in the required order.

        Movement first (through the drag gate when the button is held), then
        an emergency release if one was decided, then the snap, then the
        button edge.  The order is load-bearing: the button backend reads the
        cursor position at emission time, so the snap must happen before the
        press.
        """
```

Move the drag gate into `RealOutput` if it is not already there — it works in
logical points, which is an output concern, not a `Session` concern. Keep
its counters and expose them as properties for the overlay and the trace.

## Step 6 — Rewrite both callers

`app/loop.py` keeps only: camera, tracker, timing meters, the `Session` and
`RealOutput` construction, the trace writer, the overlay call, key handling
and teardown. Its per-frame body becomes roughly:

```python
            position = real_output.cursor_position()
            frame = session.step(
                hands, t, dt, sequence,
                cursor_position=position,
                output_disabled=real_output.disabled,
            )
            real_frame = real_driver.apply(...) if real_driver else None
            real_output.apply(frame, real_frame)
```

Extract the roughly twenty-five keyword arguments of `debug_view.draw(...)`
into a helper — `app/overlay.py` with a function
`build_debug_kwargs(frame, real_output, meters) -> dict` — so the loop is not
mostly an argument list. Pass it with `**kwargs`.

Extract the trace record assembly into a small helper too, in `trace.py`
next to `build_frame_record`.

Target: `run_loop` under 180 lines. It is 544 today.

`replay.py` deletes its duplicated block entirely and reads the fields off
the returned `SessionFrame`.

## Step 7 — Tests

Add to `tests/test_session.py`:

1. `test_step_populates_the_button_fields` — a pinch sequence produces a
   frame with `button_event == "LEFT_DOWN"` and later `"LEFT_UP"`.
2. `test_step_sets_snap_to_on_a_promoted_double` — two quick pinches near the
   same position; the second `LEFT_DOWN` frame carries `snap_to` equal to the
   first click position.
3. `test_step_reports_emergency_on_hand_loss` — the button is down, hands go
   empty, the frame reports the emergency and the controller is up.
4. `test_step_reports_emergency_on_ownership_switch_only` — a
   `LABEL_FLIP_CONTINUITY` switch does not trigger it; an
   `OWNERSHIP_SWITCH` does. This distinction is a real safety behaviour.
5. `test_step_reports_emergency_when_output_is_disabled`
6. `test_session_still_touches_no_os` — assert `Quartz`, `cv2` and
   `mediapipe` do not appear in `session.py`.
7. `test_double_click_decision_is_made_once_per_down` — feed three pinches
   and assert the click tracker was consulted exactly on the down edges.

Add to `tests/test_drag_gate.py` or a new `tests/test_real_output.py`:

8. `test_apply_order_snaps_before_pressing` — with a fake backend recording
   call order, a promoted click yields `warp_to` then `left_down`.
9. `test_apply_releases_once_on_emergency` — a frame carrying an emergency
   produces exactly one `left_up`.
10. `test_apply_gates_drag_movement` — small movements while the button is
    down are withheld until the slop is passed.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
wc -l src/holocontrol/app/loop.py src/holocontrol/app/session.py src/holocontrol/replay.py
uv run holocontrol-replay <trace> > /tmp/t16_after.txt
uv run holocontrol-replay <trace> --double-click-report >> /tmp/t16_after.txt
diff /tmp/t16_before.txt /tmp/t16_after.txt && echo "IDENTICAL"
```

`IDENTICAL` is the proof that the refactor was faithful. If the diff is not
empty, the move changed behaviour: find out which condition you altered.

## DONE WHEN

- [ ] The button, click, emergency and snap logic exists in exactly one place
- [ ] `run_loop` is under 180 lines
- [ ] `replay.py` no longer reaches into `session.button` / `session.clicks`
- [ ] `SessionFrame` fields are all populated and typed
- [ ] Ten new tests pass, full suite passes
- [ ] The golden replay diff is empty

## FORBIDDEN

- Do not change any threshold, condition or ordering.
- Do not "improve" the emergency conditions while moving them.
- Do not let `Session` import Quartz, cv2 or mediapipe.

## Commit

```bash
git add -A
git commit -m "refactor: move the button and click decisions into Session

T12 extracted only the gesture and cursor half, so the button state machine,
the double-click decision, the emergency release and the snap were written
twice: once in the live loop and once in replay. A fix to one silently
missed the other. Session.step now decides all of it and fills the fields
SessionFrame already declared, RealOutput.apply performs them in the
load-bearing order, and both callers consume the same result. The replay
output is byte-identical, which is the proof that nothing changed."
```

## User checklist (kamera testi — bu adımı sen yap)

Refactor sonrası davranış birebir aynı olmalı:

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v2.json
```

Tek tık, çift tık, sürükleme ve `q` ile çıkış: dördü de eskisi gibi mi?
Fark hissedersen söyle, refactor'ın hiçbir şeyi değiştirmemesi gerekiyordu.
