# TASK T21 — Headless mode and a native status HUD

## Goal

The OpenCV debug window is a developer tool, not a product surface: it steals
focus, it cannot float above other applications, and closing it is the only
way to quit. Add a headless mode that runs with no preview window, and a
small always-on-top HUD that shows the control state.

Depends on T17. The control gate is what makes headless safe — without an
engage/disengage gesture, a headless session with no window would be a mouse
you cannot turn off.

## Part A — Headless mode (no new dependency)

### A1 — The flag

```
--headless    run without the preview window (no OpenCV UI).  Requires an
              engage gesture to take control; quit with Ctrl-C.
```

Reject `--headless` together with `--cursor-debug` or `--gesture-debug`, since
those exist only to draw in the window. Say so clearly rather than silently
ignoring them.

### A2 — Restructure the loop

In `app/loop.py`, make every OpenCV call conditional. The cleanest way is a
renderer seam rather than scattered `if headless:` checks:

```python
class NullRenderer:
    """Renders nothing.  Used in headless mode so the loop has no branches."""

    def draw(self, *args, **kwargs) -> None: ...
    def show(self, frame) -> None: ...
    def poll_key(self) -> int: return -1
    def close(self) -> None: ...
```

Give `DebugView` the same three-method surface (a thin adapter is fine) and
select one at startup. The frame loop then never mentions `cv2`.

Do not import `cv2` at all in headless mode. Verify with a test that the loop
module can select the null renderer without OpenCV being touched.

### A3 — Quitting without a window

`q` and `Esc` are unavailable, so:

- Install a `SIGINT` and `SIGTERM` handler that sets a stop flag and lets the
  existing `finally` teardown run. It must never call the OS output directly
  from the signal handler — set a flag and let the loop exit normally, so the
  button release happens on the main thread.
- Print a one-line startup banner naming how to quit and how to engage.

### A4 — Terminal status line

Headless users still need feedback. Print a single rewriting status line, at
most twice a second:

```
[ENGAGED]  fps 29.4  hand RIGHT  clicks 12  scroll idle          ^C to quit
```

Rewrite it with a carriage return rather than scrolling. Suppress it entirely
when stdout is not a TTY, so a log file does not fill with control characters.

## Part B — The native HUD

### B1 — Dependency

Add `pyobjc-framework-cocoa` to the runtime dependencies, pinned the same way
as the existing `pyobjc-framework-quartz==11.1`. Pick the matching version
from the same pyobjc release and say which. Update `uv.lock` with
`uv sync`.

This is a windowing framework, not an input one. It does not widen the OS
input surface and it needs no new permission. State that explicitly in your
report and in the README safety section.

### B2 — The panel

Create `src/holocontrol/platform/macos_hud.py`. It is the **second** file
allowed to import AppKit, and it must import it lazily inside functions, in
the same style as `macos_cursor.py`.

```python
"""Always-on-top status panel (macOS AppKit).

Shows whether HoloControl currently controls the mouse.  A camera that can
click needs a visible, unambiguous indicator that does not depend on the
preview window, which is why this exists separately from DebugView.

Windowing only: this file posts no events and requests no permission.
"""


class MacOSHud:
    def __init__(self, *, corner: str = "top-right") -> None: ...
    def update(self, *, state: str, hint: str, progress: float,
               fps: float, control_hand: str | None) -> None: ...
    def close(self) -> None: ...
```

Requirements:

- An `NSPanel` with `NSWindowStyleMaskBorderless` and
  `NSNonactivatingPanelMask`, so it never takes keyboard focus away from the
  application the user is actually working in.
- `level` set above normal windows, `ignoresMouseEvents = True` so it can
  never intercept a click the user meant for something else. That last point
  is important: a HUD that swallows clicks would be a very confusing bug in a
  program whose whole purpose is clicking.
- `collectionBehavior` including `canJoinAllSpaces`, so it stays visible when
  the user switches desktops.
- Content: the control state in large text with the same colour scheme as the
  overlay banner, the hint underneath, and a progress bar while engaging or
  disengaging.
- Small, roughly 220 by 70 points, positioned with a margin from the chosen
  screen corner.
- `close()` must be safe to call twice and must not raise during teardown.

### B3 — Driving it without an event loop

The application has its own frame loop and does not run `NSApplication`'s.
Updating AppKit views from a plain loop works if every update happens on the
main thread, which it does here. Do not start a second thread for the HUD.
If a call must be marshalled, use `performSelectorOnMainThread_`, and say in
your report which calls needed it.

Verify that the panel actually repaints; a common failure is a window that is
created but never draws because the run loop never turns. If it does not
repaint, call `NSApp.updateWindows()` once per frame or drain the run loop
with a zero-timeout `nextEventMatchingMask_`, and document what you used.

### B4 — Flags

```
--hud / --no-hud    show the always-on-top status panel (default: on in
                    headless mode with real output, off otherwise)
--hud-corner        top-right | top-left | bottom-right | bottom-left
```

## Step C — Tests

Create `tests/test_headless.py`:

1. `test_null_renderer_satisfies_the_renderer_surface` — same method names
   and arities as the `DebugView` adapter.
2. `test_headless_rejects_cursor_debug` — the CLI exits with a message.
3. `test_headless_selects_the_null_renderer`
4. `test_status_line_is_suppressed_when_not_a_tty`
5. `test_status_line_rewrites_rather_than_scrolls` — the output contains a
   carriage return and no newline per update.
6. `test_signal_handler_sets_the_flag_and_does_not_touch_the_output` — assert
   the handler only sets a flag; the fake output records no calls.

Create `tests/test_hud.py` — these must pass on a machine with no display, so
test the pure parts only:

7. `test_hud_import_does_not_import_appkit_at_module_level`
8. `test_hud_geometry_for_each_corner` — a pure function computing the frame
   rectangle from a screen size and a corner name.
9. `test_hud_close_is_idempotent` — using a fake panel object.
10. `test_hud_never_enables_mouse_events` — inspect the source and assert
    `ignoresMouseEvents` is set to true and never to false.

## Verify

```bash
uv run pytest -q
uv run ruff check src tests
uv run mypy
uv run holocontrol --headless --help
grep -rn "import AppKit\|from AppKit\|import Cocoa" src/
```

The last command must show hits only in `macos_hud.py`, and only inside
functions.

## DONE WHEN

- [ ] `--headless` runs with no OpenCV window and no `cv2` import
- [ ] Ctrl-C exits cleanly through the normal teardown, releasing any button
- [ ] The terminal status line rewrites in place and is TTY-aware
- [ ] The HUD floats above other windows, never takes focus, never
      intercepts a click, and follows the user across Spaces
- [ ] Ten tests pass, full suite passes
- [ ] The new dependency is pinned and its purpose documented

## FORBIDDEN

- Do not let the HUD accept mouse events.
- Do not call the OS output from a signal handler.
- Do not start a background thread for the HUD.
- Do not add any dependency other than the pinned pyobjc Cocoa framework.

## Commit

```bash
git add -A
git commit -m "feat: headless mode and an always-on-top status HUD

A renderer seam lets the frame loop run with no preview window and no cv2
import, which is what an application shell will need. Because there is no
window to press q in, Ctrl-C now exits through the normal teardown and the
engage gesture is the way control is taken. A small AppKit panel shows the
control state above other windows without taking focus and with mouse events
ignored, so the indicator can never swallow a click meant for the
application underneath."
```

## User checklist (kamera testi — bu adımı sen yap)

```bash
uv run holocontrol --headless --real-cursor --real-left-button \
  --pinch-profile pinch_profile_v4.json
```

1. Önizleme penceresi açılmıyor ama HUD köşede görünüyor mu?
2. HUD başka uygulamaların üstünde mi kalıyor? Başka masaüstüne geçince
   geliyor mu?
3. HUD'un üstüne tıklamayı dene: tıklama altındaki uygulamaya geçiyor mu?
   Geçmeli, HUD tıklamayı yutmamalı.
4. Avuç açarak devreye al, yumrukla kapat: HUD durumu doğru gösteriyor mu?
5. Ctrl-C ile çık: buton basılı kalıyor mu, HUD kapanıyor mu?
6. Terminaldeki durum satırı akıp gitmiyor, yerinde güncelleniyor mu?
