# Driving with regard for people and animals

Status: proposed by the builder and confirmed by the owner ("go on") on 2026-12-22.

## Intent

Until now everything was an obstacle, a chair as well as a child. The camera
already says "person" and "animal" (`environment.py`). A vehicle that knows should
keep more distance and go slowly near them, before they move at all.

## Rules

1. **Knowing only ever adds caution.** The detector misses people and sees some that
   are not there. What it reports can slow the vehicle, never speed it up or free a
   place. Without a detector, or when it is wrong, everything the governor did
   before still holds.
2. **Speed by separation**, as for industrial robots (ISO/TS 15066): the vehicle may
   go only so fast that it could stand still `keep` metres before the person even if
   they had been walking straight at it at 1.6 m/s (ISO 13855) since they were last
   seen.
3. **Reduced speed.** At 0.25 m/s (ISO 10218-1) or less it may pass by closer than
   rule 2 allows, but not come nearer than `keep` to where they were seen. Moving away
   is allowed. At this speed it does not stop for someone who walks up to it: that
   is left to the lidar and its prediction of what moves.
4. **Memory.** Someone seen is minded for three seconds after the last sighting,
   because detectors blink. An older sighting from which someone could have walked to
   where they are seen now (that can be over 2 m) counts as the same person after
   0.7 s: otherwise every wrong distance would leave a ghost, and the vehicle would
   crawl among them. Two who were once in one picture stay two.
5. The planner goes round people near it with room to spare where it can. Those
   further off will have walked on by the time it gets there.
6. It is a person, never who.

The standards are where the numbers come from. **This is not a certified safety
function** and does not make the vehicle safe around people.

## Approaches

1. **A rule in the governor (chosen).** One place decides; it cannot be bypassed.
2. **Only in the planner.** Plain commands and a wrong plan would ignore people.
3. **A learned social model.** Needs data and hides its reasons.

## From picture to place

`sightings_from_picture` joins the detector's boxes with the distances of
`spatial/`. Without a distance whoever is recognized counts as close by: the height
of a box could be someone lying down nearby as well as someone standing far away.

## Result

The same random furnished worlds with up to three people in them who look out for
nobody, 60 seconds at most; rover and drone 24 runs each, car and boat 16. The
detectors overlook someone in 30 % of the pictures and are off by 14 % in distance.

| | fastest within 1 m of a person, without / with four detectors | goal reached in time | mean time to the goal |
|---|---|---|---|
| rover | 0.80 / 0.22 m/s | 20 / 12 of 24 | 18 / 46 s |
| drone | 1.83 m/s / never that near | 22 / 15 of 24 | 10 / 38 s |
| car | 2.35 / 0.30 m/s | 14 / 11 of 16 | 12 / 26 s |
| boat | 1.00 / 0.14 m/s | 11 / 5 of 16 | 25 / 45 s |

- **The price is time.** Most runs that did not arrive were still under way after 60
  seconds. An earlier version arrived clearly more often, but did not count how old a
  sighting was and broke rule 2.
- With one detector in front, people it did not see were still passed at up to 0.75 m/s
  (rover) and 1.70 m/s (drone). **It takes a view all round.**
- With people invented in 5 % of the pictures it hardly gets anywhere (rover 4 of 24,
  drone 8 of 24). False sightings cost much more than missed ones.
- Nobody was touched while driving with four detectors. Some people walked into the
  standing vehicle.
- To be quicker without being less careful it would have to know which way people walk;
  now everyone is taken to walk straight at it. `2026-12-23-search-design.md` does
  something about that.

## Limits

- A car at 4 m/s needs 7.4 m to keep rule 2 and a boat 10.8 m, plus what the person
  walks while the picture is worked on. A detector that sees 8 m lets them be too fast
  at first sight.
- Between two people within half a metre it may find no motion it is allowed. The
  planner backs away from someone close in front after three seconds, if it sees that
  the ground behind it is free (`2026-12-23-maneuver-design.md`).
- Two people who were never in one picture together can be taken for one if one of them
  is overlooked for longer than 0.7 s.
- Someone who is not recognized is an obstacle like any other.
- Everyone counts as able to walk at the vehicle at any moment, so in a crowd it hardly
  moves. That is the price of not guessing intentions.
- Running (more than 1.6 m/s) is not covered.
- Real pictures have not been tried. In the table the detector's misses are independent
  of each other; real ones come in rows. With 30 % missed in rows of four pictures, one
  camera and no lidar that sees them, rule 2 was broken in about 3 % of the runs in which
  one of two people walked at the vehicle, as often as if it had known who is who.
