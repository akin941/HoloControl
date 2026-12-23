# Finding a way out: back, turn, forth

Status: chosen by the builder on 2026-12-23 from the owner's standing instruction to go on
without asking (`docs/WORK_QUEUE.md`, item 14). Simulator only, like all of the vehicle layer.

## Intent

A vehicle that stands before a wall or a person should not stand there for ever when the
ground behind it is free. A car, which cannot turn on the spot, got stuck in most cluttered
places: it only knew how to drive forwards.

## How

- `vehicle/maneuver.py` looks for a way over places **and headings**, in movements the
  vehicle can really make: ahead and back, straight or in its tightest bend, or turning on
  the spot. Going back costs a little more, changing direction half a length.
- The planner asks for it only when the vehicle has stood still for three seconds with
  somewhere to go, or when the goal lies inside its turning circle, round which it used to
  drive for ever. As soon as it is headed along the way again, the usual planner takes over.
- It thinks in portions, 100 places in each control step, while the vehicle stands.
- **The governor has not changed and still has the last word.** It judges backwards like
  forwards: only where the ground was seen free within the last seconds, only so fast that
  it can stop, and with the same distance from people. The search follows the same rules so
  that what it finds is allowed; where it is mistaken the vehicle stops, and it looks again.

## What came of it

Simulator, lidar all round, the same seeds:

| | before | after |
|---|---|---|
| car, random clutter: reached the goal | 8 of 20 | 31 of 31 |
| rover, random clutter | 17 of 19 | 30 of 30 |
| seven tight places made by hand (garage, dead-end alley, nose at a wall, goal straight behind in a street, slot too narrow to turn, someone close in front in a corridor and in the open) | 0 of 7 | 7 of 7 |

## Limits

- **A vehicle that is blind behind does not go back.** That is the governor's rule and stays
  so. A car with only a nose scanner still ends as `blocked`.
- What nothing recognizes behind it is an obstacle, not a person: it keeps its margin, not
  the half metre it keeps from people. Look backwards with a detector too, as the examples do.
- It remembers 12 m around it. Backing out of a longer dead end it forgets the end, and may
  drive in once more.
- Boats and drones turn on the spot in the simulator, so they back out like the rover; a
  drone does not use that it could go sideways.
- Someone who walks is taken to stand where they are while the way is looked for.
