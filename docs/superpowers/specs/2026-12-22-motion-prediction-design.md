# Motion prediction for the vehicle layer

Status: chosen by the builder on 2026-12-22 under the owner's standing request to
continue with the recommended step.

## Intent

The vehicle stops before what it sees, but drives towards where someone is about
to walk. In the last large run every contact while driving was with something
that moved. It should slow down for where a thing will be, not only for where it
is.

## Approach

1. **Track what moves, extrapolate in a straight line (chosen).** Points are
   grouped, groups are followed over time, and a group counts as moving only if
   it stands where free space was seen a moment ago. The governor then checks each
   place on its way against where the moving things will be at that time.
2. **A learned predictor.** Better for people in crowds, but needs training data
   and hides its reasons. Not now.
3. **Slow down near everything.** Simple, but a room full of furniture would stop
   the vehicle.

## Rules

- Prediction can only add reasons to slow down. It never clears an obstacle and
  never lets the vehicle use a place because something "will have left".
- A thing's uncertainty grows with time: it may speed up, stop or turn.
- Only the time until the vehicle stands still counts. Once it stands, being
  walked into cannot be prevented by driving slower.
- If a thing cannot be followed, the vehicle behaves as before.

## Result

The same 320 random runs with a lidar and mostly moving obstacles, before and
after:

| | before | after |
|---|---|---|
| touched something moving while driving | 34 | 14 |
| ... of these at more than 0.3 m/s | 21 | 6 |
| walked into while standing | 45 | 71 |
| goal reached (of 160) | 114 | 104 |

The vehicle waits more, and the simulated walkers never look where they are
going, so more of them walk into it while it stands. The fastest remaining
contact was a car at 1.9 m/s.

The first version took the speed from the middle of what was visible. A boat
coming into view then seemed four times as fast, and the harbour example ended in
a contact. Now each side is followed and only what both share counts as motion.
The planner also avoids where a mover will be when the vehicle gets there. Over
the random runs neither made a measurable difference (13 and 16 contacts without
them); they fix the case above.

With more than 3,000 cells or 100 groups in one reading (rain, leaves, a dense
cloud) nothing is followed: the stop command must not wait.

## Limits

- The governor only slows down or stops. The planner goes round where it can, but
  nobody steps aside for someone who walks up to a standing vehicle.
- Something that goes straight away from the sensor counts as standing: its back
  is where its own shadow was, so nothing shows that the place used to be free.
  The vehicle is then more careful than it needs to be.
- Straight lines only: someone who turns towards the vehicle late is not foreseen.
