# Remembering the house, and going after somebody

Status: chosen by the builder on 2026-12-23 from the owner's standing instruction to go on
without asking (`docs/WORK_QUEUE.md`, items 19 and 20). Simulator only.

## Memory

The governor's grid holds 12 m around the vehicle. That is right for what must not be hit,
where only what was seen lately counts, and wrong for choosing a way: out of a dead end 20 m
long, the vehicle forgot its end and drove in again.

- `vehicle/memory.py` keeps walls in cells of 0.2 m, 40 m to each side, on the corrected map,
  so that they stay in place although the vehicle's own count drifts.
- **Every look counts for or against a wall.** Light that brushes along a wall from afar seems
  to pass through it, so such a look counts little; from near, or beside nothing else, it
  counts much. Somebody who walks by is forgotten after a few looks, an opened door once it
  is seen from within 4 m.
- From it comes the shortest way to the goal, worked out in portions beside the control step
  (`_Sweeps`: whole rows at once, about a quarter of a second in all). The planner heads for
  the last place on it that lies in the grid, and takes remembered walls into account.
- **A remembered wall is dear, not closed.** If there is no other way the vehicle goes and
  looks again, instead of giving up because of what it once saw.
- It speaks only when there is a detour to make: with nothing remembered in between, the
  planner does better by itself. What moves is never remembered as a wall.
- It stays with the way chosen unless another one is a quarter shorter.
- **The governor never hears of it** (a test makes sure). A wrong memory costs time only.

It is kept while the program runs and written nowhere: a plan of the owner's home is
personal, and keeping one needs their decision.

Simulated houses of 16 rooms (24 m x 24 m, one way through, doors 1.2 m), a rover from one
corner to the other, 300 s at most:

| | without memory | with it |
|---|---|---|
| goal reached | houses 3 and 5 of 1 to 5; twice stuck, once out of time | houses 1 to 8, in 60 to 170 s |
| dead end 20 m long, goal behind its end | gave up after 296 s | 118 s |
| doors 0.9 m wide, tighter for a rover that wants 0.6 m | not tried | houses 1 and 3; not house 5, out of time |

**Doors as narrow as real ones are the weak spot:** it gets through, with several attempts at
each. In random clutter 60 of 60 rover runs and 60 of 60 car runs arrived, shortly before the
last changes to the memory.

## Following

`[follow]` in a scenario instead of a goal: the vehicle goes after whoever is nearest in
front when it starts, and keeps the distance asked for (`vehicle/follower.py`,
`examples/sim/follow.toml`).

- **It follows a place that moves like a person, never a particular person.** No picture,
  face or clothes. If two people walk through each other it may go on after the wrong one.
- One sighting far from where they should be is not believed, two are.
- Gone from sight, it goes to where they were last and a little further, looks round once,
  and then stands until told again.
- Near people the governor allows 0.25 m/s, so somebody who walks faster than about 0.4 m/s
  gets ahead, and is waited for or lost. That is the price of not frightening anybody, and
  it is the owner's to change (`BEING_*` in `config.py`).

## Doorways

Two things found on the way: a manoeuvre the governor refuses is no longer tried again at
once, another beginning is; and a passage that is only just too narrow by the planner's
coarse measure is dear, not closed, since the governor measures exactly.

## Tried and left out: stepping aside

A vehicle that stands may be run into by somebody who looks out for nobody. A part that
moved it out of their way was built and measured, with four people crossing a rover's way
blindly: in 28 pairs of runs it was touched 9 times instead of 11, which is no difference,
arrived 14 times instead of 17 and took 7 seconds longer. By the time something is near, the
governor rightly refuses most motion, and earlier than that nobody knows whether they will
come. In no run did it touch anybody with more than 0.02 m/s of its own.
