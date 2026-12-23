# Work queue

On 2026-12-23 the owner asked for all remaining work in one order, to be carried out one
after the other without asking in between. This is that order. A finished item keeps its
line and gets its commit.

Order: first what could do harm, then what makes the owner's next try on the camera worth
more, then what they asked for, then the rest.

| # | What | Why here | State |
|---|---|---|---|
| 1 | Release a held real mouse button when the camera stops delivering | the one known way to a stuck button | done |
| 2 | Limits of the real cursor from the first display, not the one with the focus | wrong with several displays | done |
| 3 | A report on a two-handed recording: grips, throws, near misses, thresholds | one recording by the owner is then enough to tune | done |
| 4 | Holographic desktop: notes and pictures of the owner's, Turkish letters | turns a show into something to use | done |
| 5 | How far away a person is, from where their feet are in the picture | 14 % error of the depth model holds the vehicle up most | waits for real pictures. Measured in 60 worlds: 2.6 s saved per journey (1.4 to 4.0), so worth it. But behind a low table the edge of the table passes for the feet, and somebody 3 m away is taken to be 4.5 m away. Whether hidden feet can be told from visible ones cannot be tested without pictures from the camera that will do it |
| 6 | A flying vehicle that knows its height may use its scan to find people | the drone gains nothing so far | dropped: a drone that speeds up tilts by 10 degrees and more, so its scan is a metre too high or low 5 m away. Knowing the height is not enough; it needs a drone that reports its tilt |
| 7 | Holographic desktop with real depth | after the owner has something of their own on it | done |
| 8 | Tell other programs what the hands do (`--intents`) | the first step from the desktop to the owner's own robots; in the roadmap from the start | done |
| 9 | Steer the simulated vehicle with the hand | shows that step working, without anything real that could do harm | done |
| 10 | Independent safety review of all changes since the last one | the rule for everything that touches the mouse, windows or privacy | done: stopped twice, approved the third time, all findings closed |
| 11 | `--check`: permissions, models, camera, light and folders in one command | the owner tries everything in one go; nothing should fail for a missing permission | done |

**The queue is empty (2026-12-23).** What could be added now would be guesses on top of
guesses: nothing since September has been seen by a real camera. What the owner finds when
trying it comes next, in the order of what disturbs most.

## Waits for the owner

Nothing here is started without them.

- **Trying it on the Mac:** everything in `CAMERA_TESTS.md`. The most valuable are 1b (two
  hands, with `--trace`) and a real double-click in Finder.
- **`--real-windows`** has never moved a real window.
- **Decisions:** packaging (ADR 0001), whether anything may ever go to an assistant outside
  the Mac, recognizing *who* somebody is, any real vehicle, merging to `main`.
