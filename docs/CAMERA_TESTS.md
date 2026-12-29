# To be tried on the Mac

Everything here was built without a camera. The owner decided on 2026-12-22 to try
it all together later. None of these commands moves the real mouse, except the one marked as real in 1b. Tick off, and
note what was different.

```bash
git pull && uv sync --extra dev --extra spatial
```

Then see whether everything is there. This opens the camera for two seconds, keeps no
picture and downloads the models (about 130 MB):

```bash
uv run holocontrol --check fetch
```

- [ ] It ends with `Ready`. Whatever it calls `MISSING` first has to be put right; after
      each `->` it says how.

## 1. Simulator (2 minutes, no camera)

```bash
uv run holocontrol-sim examples/sim/room.toml
uv run holocontrol-sim examples/sim/room.toml --drift 0.05
uv run holocontrol-sim examples/sim/room.toml --drift 0.05 --no-localize
uv run holocontrol-sim examples/sim/open_water.toml
```

- [ ] In the room, pink circles follow the person, and the vehicle slows near them.
- [ ] The window opens and runs smoothly; space stops and releases, `q` quits.
- [ ] All but the third arrive; that one stops beside the goal.

## 1b. Two hands, virtual windows

```bash
uv run holocontrol --cursor-debug --two-hands --trace ~/holo_two_hands.jsonl
```

Sit so that both hands are in the picture. Ten times each, and count how often it works:

- [ ] Point at a window with the right hand, pinch the left: it lights up.
- [ ] Carry it across the picture and let go with the left hand: it stays.
- [ ] Pinch both and pull apart, then together: it grows and shrinks smoothly.
- [ ] Move both hands the same way: it moves and does not change its size.
- [ ] Pinch both at the same moment: it is taken; `ACTION` never shows a click.
- [ ] Take the left hand out of view: one hand feels exactly as before.
- [ ] Let the hands cross or touch: nothing jumps.
- [ ] Hold a window, swing the right hand to the side and open the left one meanwhile: it
      flies there and fills that half. The same to the other side, up (all of it) and down
      (back to where it was). The preview says `THROWN ...`, or how fast it was if it was no throw.
- [ ] Carry a window at your usual speed and let go, twenty times: it is never thrown.

Then one guided recording to set the numbers by, about four minutes. The preview says what to
do, in Turkish if the computer does (or with `--language tr`); if something goes wrong, just
go on:

```bash
uv run holocontrol --gesture-bench --cursor-debug --two-hands --pinch-profile pinch_profile_v3.json --trace ~/holo_two_bench.jsonl
```

This then says for every task how often it came out right, what happened instead, and from
which speed on a throw should count; send its text, or the file:

```bash
uv run holocontrol-hands-eval ~/holo_two_bench.jsonl
```

Only when this feels right:

```bash
uv run holocontrol --cursor-debug --real-cursor --real-left-button --two-hands --real-windows --pinch-profile pinch_profile_v3.json
```

- [ ] A Finder and a browser window can be taken, carried and stretched; they follow without
      stutter.
- [ ] Thrown left, right, up and down they fill the half or the whole display without
      going under the menu bar or the Dock, also on a second display, and come back.
- [ ] The first run explains it if the Accessibility permission is missing.
- [ ] Over the desktop or a full-screen app nothing is taken, and the preview says why.

## 1d. Driving the simulated rover with the hand

In two windows of the terminal:

```bash
uv run holocontrol --cursor-debug --intents
```
```bash
uv run holocontrol-sim examples/sim/room.toml --hand
```

- [ ] Pinch and hold, move the hand up: it drives. Left and right: it turns. Down: back.
- [ ] Open the hand, or take it out of view: it stops at once.
- [ ] Drive at a wall: it stops before it.
- [ ] End the first program with `q` while driving: the rover stops.

## 1c. The holographic desktop

```bash
uv run holocontrol --holo --environment --trace ~/holo_desk.jsonl
```

- [ ] The room is dark, without your picture; `c` shows it, `f` fills the screen.
- [ ] Take, carry and stretch the clock. Throw it to both sides, down, and down again: it
      lands on the shelf. Press its place there with the right hand: it comes back.
- [ ] Press the clock: a stopwatch. Press the model: another shape.
- [ ] Throw the model sideways: it spins. Hold it with both hands and turn them like a
      wheel: it follows the same way round, and does not turn when you only carry it.
- [ ] Put a `.txt` and a `.jpg` into a folder and add `--desk FOLDER`: both are there, with
      Turkish letters; pressing turns the pages.
- [ ] The radar shows you as `person`, on the side where you are.
- [ ] Add `--face-tracking` and move your head to the right: the panels behind move to the
      right too, and you see more of the model's right side. Sit still: nothing trembles.
- [ ] It runs smoothly: HANDS says 25 pictures a second or more.

## 2. People, animals, vehicles

```bash
uv run holocontrol --cursor-debug --environment
```

- [ ] Your box appears as `person #1`; after 3 seconds out of view it says "left".
- [ ] A second person gets a number of their own, and yours stays.
- [ ] Nothing is announced that is not there, for ten minutes.

## 3. Distance and obstacles

```bash
uv run holocontrol --distance-calibrate
uv run holocontrol --cursor-debug --environment --spatial
```

- [ ] The calibration says that its two distances agree within 25 %.
- [ ] At 1 m and 2 m by tape measure, the number on your box is about right.
      Write both numbers down.
- [ ] A large object held close turns `ahead` to `NEAR`.

## 4. Fire watch (no real flame)

```bash
uv run holocontrol --cursor-debug --fire-watch
```

- [ ] Ten minutes with lamps on, and once with low sun if possible: no warning.
- [ ] A video of a fire on a phone, large in the picture: a warning within about ten
      seconds, and it ends about ten seconds after the phone is gone.

## 5. Everything at once

```bash
uv run holocontrol --cursor-debug --environment --spatial --fire-watch
```

- [ ] The cursor follows the hand as smoothly as without the three. Compare `FPS` and
      `LATENCY` in the panel: write both pairs down.
- [ ] The Mac does not get noticeably hot or loud within ten minutes.
- [ ] `q` ends it at once.

## Later, when the owner takes hand control up again

- A labelled `--gesture-bench` trace, then a real double-click in Finder: see
  `docs/analysis/REAL_SESSION_2026_10.md`.
