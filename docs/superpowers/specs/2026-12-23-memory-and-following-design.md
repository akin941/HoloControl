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

Doors as narrow as real ones needed more: see Doorways.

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

- A manoeuvre the governor refuses is no longer tried again at once, another beginning is.
- A passage that is only just too narrow by the planner's coarse measure is dear, not
  closed, since the governor measures exactly.
- **Stuck before a narrow passage it lines up** (`vehicle/doorway.py`, 2026-12-29): to a place
  right in front of it, turn, look again from there, straight through. A way that bends
  towards a door leads into it at a slant, and a slanting box is wider than a straight one.
  Lining up before *every* narrow door was tried as well. It took longer (24 instead of 18 s
  for one door, half of 8 runs) and was less reliable, so it is done only when stuck.

- **It makes room before it turns.** Half out of a door the tail is still between the posts
  and the governor refuses to turn, rightly; 0.3 m straight on is all it takes.
- **A narrow place seen to be free is dear in the memory, not closed.** Its cells are 0.2 m
  wide, and a door of 0.9 m could vanish between them. What was never seen beside a wall
  stays closed: it is rather a bit of the wall that was not.
- A search that runs out of time goes as far as it got, instead of giving up.

The eight houses with doors 0.9 m wide, 300 s at most:

| | before | now |
|---|---|---|
| goal reached | houses 1, 3 and 7; three stuck, two out of time | all but house 8, which takes 350 s |

With doors 1.2 m wide all eight are reached as before (60 to 171 s). In random clutter 40 of 40
rover runs and 40 of 40 car runs arrive.

**It learns from what failed** (`vehicle/failures.py`): a place where the governor refused it
three times within a minute and a half is dear for that long, for the planner, the search and
the memory, and it takes another way if there is one. One car of 40 used to try a gap hardly
wider than itself again and again until it gave up. (Until 2026-12-29 this page said 60 of 60
cars; that had been measured before the last changes of the day and was no longer true.)

## Time

One control step has 50 ms. Three pieces of work were rewritten so that they give exactly
what they gave before (every command and position of three runs was compared, and
`tests/test_vehicle_speed.py` compares each with the plain way of doing it): finding the
nearest known points, the way on the coarse grid, and the lookup for a new scan. The memory
now works out the way again once a second instead of all the time, and the simulator draws
what stands still only once.

One core of the simulator's container, 8 s of driving, everything included (the simulated
world and sensors too):

| | before | now |
|---|---|---|
| house 3: half of the steps under / the longest | 45 / 143 ms | 20 / 94 ms |

Later the same day, thinking that can wait was moved to steps without a new scan
(`Planner.think_ahead`): the longest step in the first 25 s is now 55 ms, the simulated world
not counted, against 88 measured the same way before. Again 7 of 8 houses with 0.9 m doors
within 300 s (now it is house 2 that is not done in time), all 8 with 1.2 m doors, 40 of 40
cars and 40 of 40 rovers.
| furnished room | 39 / 86 ms | 17 / 50 ms |

## Tried and left out: stepping aside

A vehicle that stands may be run into by somebody who looks out for nobody. A part that
moved it out of their way was built and measured, with four people crossing a rover's way
blindly: in 28 pairs of runs it was touched 9 times instead of 11, which is no difference,
arrived 14 times instead of 17 and took 7 seconds longer. By the time something is near, the
governor rightly refuses most motion, and earlier than that nobody knows whether they will
come. In no run did it touch anybody with more than 0.02 m/s of its own.
