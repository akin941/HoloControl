# Telling other programs what the hands do

`--intents` opens a socket at which other programs on the same computer can listen: your
own robot, a lamp, a game, a drawing program. `examples/intents_client.py` is a start.

```bash
uv run holocontrol --cursor-debug --two-hands --intents
uv run python examples/intents_client.py
```

The simulator listens too: with the first of these running, this drives a rover through a
room with your hand. Pinch and hold; up is forwards, down backwards, left and right turn.
Open the hand and it stops, and the governor stops it before a wall anyway.

```bash
uv run holocontrol-sim examples/sim/room.toml --hand
```

## Rules

1. **Listening only.** Nothing a listener sends is read. It cannot switch anything on, move
   the mouse or change a setting.
2. **Only on this computer, only this user.** A Unix socket with the rights of a private
   file (`intents.sock` in `~/Library/Application Support/HoloControl`). No network.
3. **Only what the hands do.** No picture, no landmarks, nothing about faces, people or
   surroundings.
4. **Off unless asked for,** and it does not turn on anything else: with `--cursor-debug`
   alone the real mouse stays untouched.

## If something moves because of it

**Stop when nothing has been heard for 0.3 seconds, and when the connection ends, in
whatever way.** The
camera can freeze, the program can crash, and a listener that is too slow is cut off,
because old news about a hand are worse than none. Read everything that waits before
you act, and act on the last `state`. Everything that begins also ends with a message, but only a message that arrives can be obeyed. This is a way to steer, not an
emergency stop and not a safety function. A real vehicle needs what
`docs/superpowers/specs/2026-12-22-vehicle-layer-design.md` says.

## Messages

One JSON object per line, UTF-8. All but the first have `n`, counted up by one, and `t`,
seconds on a clock that never goes back. Ignore types and fields you do not know.

| `type` | when | fields |
|---|---|---|
| `hello` | on connecting | `v`: version, now 1 |
| `state` | every picture, about 30 a second | `doing`: `NO_HAND`, `TRACKING`, `CLUTCH`, `PRESSED`, `GRIP`, `TRACKING_OFF`; `hand`; `pressed`; `x`, `y`: the pointer, 0 to 1 from the upper left; `dx`, `dy`: the hand's motion, also beyond the edge; `grip` while two hands hold something: `both`, `dx`, `dy`, `scale`, `turn` (radians, clockwise), all since the last picture |
| `hand` | the pointing hand comes or goes | `seen` |
| `press` | its thumb and index finger meet | |
| `release` | they part, or the hand is lost | `why`: `opened`, `lost`, `camera silent` or another reason |
| `scroll` | with `--real-scroll` | `lines` |
| `grip` | the other hand takes hold (`--two-hands`) | |
| `grip_end` | it lets go | `why`; `thrown`: empty, `LEFT`, `RIGHT`, `UP` or `DOWN` |

A `press` is always followed by a `release` before the next `press`, and a `grip` by a
`grip_end`. A listener that connects in between hears the present state first.
