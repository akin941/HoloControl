# TASK T09 — Snap the second click onto the first

## Goal

Even with the pinch lock, the hand moves a little between two pinches. Rather
than demanding the user hold perfectly still, snap the second click back to
where the first one landed, and widen the acceptance radius accordingly.

Depends on T07 and T08.

## The idea

When a second pinch qualifies on time and is within a generous radius of the
first click, warp the cursor to the exact first-click position, then post
`LEFT_DOWN(2)` / `LEFT_UP(2)` there. macOS then sees two clicks at the same
point, which is what a real double-click is.

This is safe: the warp is at most the radius (a small distance), it only
happens on a promoted second click, and it uses the same
`CGWarpMouseCursorPosition` call the app already makes every frame.

## Step 1 — Set the radii from measurement

Read the `--double-click-report` output from T08. Take:

- `cursor travel while button down, p90` → this is how far a click drifts.
- The distance distribution of `REJECTED_DISTANCE` decisions.

Then update `src/holocontrol/config.py`:

```python
# Promotion radius: a second pinch within this distance of the first click is
# treated as the second half of a double-click.  It can be generous because
# the second click is snapped back onto the first (see
# CURSOR_DOUBLE_CLICK_SNAP_ENABLED) rather than being clicked where it landed.
# Value: p90 of the measured distance between two deliberate pinches, rounded
# up.  Measured <fill in> pt on 2026-09 recordings.
CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS: float = 60.0

# A completed interaction only counts as a clean click if the cursor moved
# less than this while the button was down.  With the pinch lock and the drag
# slop in place the measured travel dropped to <fill in> pt (p90), so this is
# that figure plus a margin.
CURSOR_CLICK_CLEAN_MAX_DISTANCE_POINTS: float = 25.0

# Snap the promoted second click back to the first click's exact position so
# macOS sees two clicks at one point.  Without this the two clicks can be up
# to the promotion radius apart, which some applications reject.
CURSOR_DOUBLE_CLICK_SNAP_ENABLED: bool = True
```

Replace `<fill in>` with the real measured numbers from the report and say in
your report where each came from. If you do not have a report, keep the
defaults above and write "no measurement available, defaults used" — do not
invent numbers.

## Step 2 — Add an absolute warp to the backend

In `src/holocontrol/platform/base.py`, extend the `CursorOutput` protocol:

```python
    def warp_to(self, x_points: float, y_points: float) -> None:
        """Move the cursor to an absolute position in logical points.

        Used only by the double-click snap, which repositions the pointer by
        at most the promotion radius before posting the second click.
        Implementations must clamp to the desktop bounds.
        """
        ...
```

In `src/holocontrol/platform/macos_cursor.py`, add to `MacOSCursorOutput`:

```python
    def warp_to(self, x_points: float, y_points: float) -> None:
        """Absolute warp, clamped to the desktop.  No button event is posted."""
        if self._closed:
            return
        if not (math.isfinite(x_points) and math.isfinite(y_points)):
            return
        nx = min(self.geometry.max_x, max(self.geometry.min_x, x_points))
        ny = min(self.geometry.max_y, max(self.geometry.min_y, y_points))
        self._Quartz.CGWarpMouseCursorPosition(self._Quartz.CGPointMake(nx, ny))
```

Add the same method to `_DryRunOutput` in `main.py` (setting `self._pos`
after clamping, and appending to a `self.warps` list) and to `FakeCursor` in
`replay.py` (setting `self.x`, `self.y`).

This adds no new event type: it is the warp the movement path already uses.

## Step 3 — Perform the snap

In `src/holocontrol/main.py`, in the `LEFT_DOWN` branch, after the decision is
obtained and before `button_backend.left_down(...)`:

```python
                        if (
                            config.CURSOR_DOUBLE_CLICK_SNAP_ENABLED
                            and decision.click_state == 2
                            and decision.first_position is not None
                            and real_backend is not None
                        ):
                            try:
                                real_backend.warp_to(*decision.first_position)
                                snap_count += 1
                            except Exception as exc:
                                # A failed snap must not cancel the click: the
                                # second click still lands where the cursor is.
                                logger.error("double-click snap failed: %s", exc)
```

Add `snap_count = 0` to the display variables. Show `SNAPS  <n>` in the
button panel and add `"snap": snap_count` to the trace `button` dict.

Order matters: the warp happens **before** `left_down`, because
`MacOSLeftButtonOutput.left_down` reads the current cursor position at
emission time. Verify that by re-reading `left_down` in
`macos_cursor.py` and quoting the line that reads the position.

## Step 4 — Same behaviour in replay

In `replay.py`, apply the snap to the `FakeCursor` in the `LEFT_DOWN` branch
so the replay report matches the live behaviour.

## Step 5 — Tests

Create `tests/test_double_click_snap.py`:

1. `test_promoted_decision_exposes_the_first_position` — a clean click at
   (100, 200), then a qualifying second pinch; assert
   `decision.first_position == (100.0, 200.0)`.
2. `test_snap_target_is_the_first_click_not_the_current_position` — the same,
   with the current position at (120, 210); assert the decision's
   `first_position` is still the first click and `distance_points` is about
   22.4.
3. `test_dry_run_backend_records_the_warp` — build `_DryRunOutput`, call
   `warp_to`, assert the position changed and the warp was recorded.
4. `test_warp_to_clamps_to_the_desktop_bounds` — warp far outside the
   geometry, assert the position is clamped to the edge.
5. `test_warp_to_ignores_non_finite_values` — pass `float("nan")`, assert the
   position did not change.
6. `test_no_snap_when_click_state_is_one` — a rejected second pinch must
   leave `first_position` unusable (`None` or unused) so no warp happens.

Add to `tests/test_replay.py`:

7. `test_replay_counts_a_snap_when_a_double_is_promoted`.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol-replay ~/holo_after_T08.jsonl --double-click-report
```

## DONE WHEN

- [ ] `warp_to` exists on the protocol, the macOS backend, the dry-run
      backend and the replay fake, and clamps in all of them
- [ ] The snap happens before `left_down`, only for a promoted click
- [ ] A failed snap logs and continues instead of cancelling the click
- [ ] The two radii carry a comment saying where the number came from
- [ ] Seven tests pass, full suite passes

## FORBIDDEN

- Do not warp on a normal single click.
- Do not warp by more than the promotion radius — if
  `decision.distance_points` exceeds `CURSOR_DOUBLE_CLICK_MAX_DISTANCE_POINTS`
  the decision would not have been `PROMOTED` in the first place; do not add
  a second, larger radius.
- Do not add any new CGEvent type.

## Commit

```bash
git add -A
git commit -m "feat: snap a promoted second click onto the first click position

A double-click needs two clicks at the same point, but the hand always moves
a little between two pinches. When a second pinch qualifies, the cursor is
warped back to the first click's exact position before the DOWN is posted,
which lets the promotion radius be generous without asking the user to hold
still. The warp reuses the existing movement primitive, is bounded by the
promotion radius, and a failure logs and lets the click proceed."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button \
  --pinch-profile pinch_profile_mp01021.json --trace ~/holo_after_T09.jsonl
```

1. Finder'da bir dosyaya 20 kez çift pinch. Kaç tanesi açıldı? Hedef: en az 18.
2. Panelde `SNAPS` sayacı artıyor mu?
3. Tek tık hâlâ doğru yere gidiyor mu (imleç sıçraması yok)?
4. Metin seçme / pencere sürükleme hâlâ çalışıyor mu?
