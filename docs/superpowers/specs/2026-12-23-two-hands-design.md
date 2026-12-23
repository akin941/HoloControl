# Two hands: take a window, carry it, stretch it

Status: asked for by the owner on 2026-12-23 ("control with two hands, carry and use
windows like Tony Stark"). The gestures below are the builder's proposal; they are off
unless `--two-hands` is given, and the owner decides after trying them.

## Intent

The hand that moves the cursor (the **lead**, the right one) keeps every meaning it has.
The other one, the **helper**, had none until now:

| | |
|---|---|
| Helper pinches | takes the window under the cursor |
| ... lead moves | the window goes with it, from anywhere on it, no title bar needed |
| ... lead makes a fist | the usual clutch: the window waits, the hand goes back |
| ... lead pinches too | both hands hold it: moving both carries it, pulling them apart enlarges it, together shrinks it |
| Helper lets go | the window stays where it is |

## Rules

1. **Without the helper nothing changes.** One hand clicks, drags and scrolls exactly as
   before, frame for frame (tested against each other with wrong names, leaps and missed
   frames).
2. **No click by accident.** Two hands never pinch in the same frame. While the helper is
   in view, the lead's pinch waits up to 0.1 s; if the helper pinches in that time it is a
   grip, not a click. A quicker click still arrives, whole.
3. **A window is never taken while a button is down,** and no button goes down while a
   window is held.
4. **Losing sight of a hand lets go.** After the usual 0.15 s. Until then the window is
   still. There is nothing that can get stuck: a window has no "held" state in the system.
5. **It never jumps.** Every start, gap or return begins with a still frame.
6. MediaPipe sometimes calls both hands "right" or swaps them, and then the helper's grip
   would become a click. Hands keep the name of the place they were last seen at. If the
   detector insists for ten frames it is believed; until then nothing is pressed. If the
   other hand has only just gone out of view, a pinch of the helper presses nothing.

## Two outputs

- **Virtual windows** in the preview (default). Nothing on the Mac is touched. To learn the
  gestures and to judge them.
- **Real windows** (`--real-windows`, with `--real-cursor`). Through the Accessibility
  interface: which window is under the cursor, its place and size, and setting them. **No
  title, no content and no other app data is read.** Its own permission, `window_control`,
  off by default and confirmed; switched off, it lets go at once. A slow or hanging app
  must not hold up the hands, so all calls are made on a thread of their own, with a time
  limit, and only the newest place counts. Part of the title bar always stays reachable.

## Approaches

1. **Accessibility interface (chosen).** Made for this, works for nearly every app, moves
   a window from anywhere.
2. **Dragging the title bar with the mouse.** Needs no new permission, but has to hit the
   title bar and cannot stretch with two hands.
3. **Drawing own windows in the air** (a holographic desktop). Closest to the film, but
   the apps are not in it. The virtual windows are the seed of it.

## Known limits

- The numbers in `config.py` are guesses: no recording of two hands exists yet.
- If the detector is wrong about the names for a third of a second or longer, the helper
  becomes the lead until it is right again, and its pinch clicks.
- After pinching with both, the left hand alone clicks again half a second later.
- The macOS part has been tested against a stand-in only. Displays connected while it runs
  are not noticed.

## Not yet

Throwing a window to a screen edge, turning, several windows at once, three dimensions.
First the owner has to like how taking and stretching feels.
