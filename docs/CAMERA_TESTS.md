# To be tried on the Mac

Everything here was built without a camera. The owner decided on 2026-12-22 to try
it all together later. None of these commands moves the real mouse. Tick off, and
note what was different.

```bash
git pull && uv sync --extra dev --extra spatial
```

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
