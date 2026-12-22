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
| touched something moving while driving | 34 | 13 |
| ... of these at more than 0.3 m/s | 21 | 7 |
| walked into while standing | 45 | 77 |
| goal reached (of 160) | 114 | 106 |

The vehicle waits more, and the simulated walkers never look where they are
going, so more of them walk into it while it stands.

## Limits

- It only slows down or stops. Stepping aside for someone is the planner's job
  and not part of this.
- Something that goes straight away from the sensor counts as standing: its back
  is where its own shadow was, so nothing shows that the place used to be free.
  The vehicle is then more careful than it needs to be.
- Straight lines only: someone who turns towards the vehicle late is not foreseen.
