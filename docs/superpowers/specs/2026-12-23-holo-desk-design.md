# The holographic desktop

Status: asked for by the owner on 2026-12-23 ("carry and use windows like Tony Stark", then
"holographic desktop"). What is on it is the builder's proposal; the owner decides after
trying it. `--holo`.

## Intent

A desktop that is made for hands: panels of light in a dark room, taken, carried,
stretched, turned and thrown. It is the place to enjoy and to judge the two-handed
gestures, and the seed of an interface that needs no other program's windows.

## Rules

1. **It touches nothing.** Everything is drawn by this program. It does not go with
   `--real-cursor`, and neither its model nor its view can import the parts that do.
2. **The camera's picture is not shown** unless asked for with `c`, and is never kept.
   Hands appear as lines of light.
3. **What is watching is named,** always, at the top: face, surroundings, distance, fire.
   The fire watch keeps saying that it is a hint and no alarm.
4. **The gestures are those of `--two-hands`,** with one new one: both hands turn what they
   hold like a wheel, after the first 8 degrees.
5. **Nothing gets lost.** A panel is either in the air or on the shelf.
6. **The owner's files are only read,** from one folder (`--desk`, or `desk` in
   `~/Library/Application Support/HoloControl`), and only those directly in it. Nothing of
   them is written, logged, traced or sent. A thread of its own reads them, so a slow disk
   or iCloud holds up nobody; notes end after 1000 lines, and pictures over 60 megapixels
   are not opened, however small the file is.

7. **Where the owner's head is counts only with `--face-tracking`,** which is named at the
   top like everywhere else. Three numbers are used for drawing and are kept nowhere, not
   even with `--trace-face`.

## Depth

With `--face-tracking` the screen is a window. The front panel lies in the screen, each
further one 5 cm behind the one before it, the end of the room 60 cm. What lies deeper
moves along with the head, by the geometry of a window 31 cm wide, and one can look at the
model from the side, from above and from below. A press or a grip counts for what is seen
at that place. How one usually sits is learnt within 20 seconds and is where nothing is
shifted, so without a face the desktop is as flat as before. Both eyes see the same
picture: it is depth by moving, not by looking.

## What is on it

| Panel | shows | pressed | thrown to the side | thrown down |
|---|---|---|---|---|
| CLOCK | time, date | stopwatch: start, stop, back to nothing | fills that half | back, then to the shelf |
| MODEL | a solid of lines, turning slowly | the next shape | **spins** | the same |
| RADAR | whom and what `--environment` recognizes, where, and how far with `--spatial` | – | fills that half | the same |
| NOTES | the owner's `.txt` and `.md` files, page by page | next page; its left third: back | fills that half | the same |
| PICTURE | their `.jpg`, `.png` ... pictures | next picture; its left third: back | fills that half | the same |
| HANDS | what the hands are taken for | – | fills that half | the same |

The shelf at the bottom has a place for each: a press brings a panel out or to the front,
and puts it away if it was in front.

## Parts

- `gestures/two_hands.py`: `GripFrame.turn`.
- `app/holo_desk.py` (pure): a `VirtualDesk` with a shelf, a solid and a stopwatch.
- `app/desk_files.py`: the folder. `vision/letters.py`: any language's letters, with Pillow
  and DejaVu Sans, which were installed already.
- `vision/holo_view.py`: draws it, behind the same renderer seam as the debug view, so the
  frame loop does not change.

## Approaches

1. **Drawn with OpenCV (chosen).** Already there, no new dependency, about 20 ms a picture
   on a shared cloud computer.
2. **A 3D engine or the browser.** Real light and depth, but a new dependency, and the
   hands would have to travel to another process. The next step if the owner likes it.

## Known limits

- Only tried with drawn hands. The numbers for turning are guesses.
- HEIC pictures, as an iPhone makes them, cannot be read; the panel says so.
- Notes cannot be written with the hands.
- Where MediaPipe says the head is has not been checked with a real face; if the scene
  moves the wrong way, a sign is wrong.
- The RADAR knows left and right only as wide as the picture is, and near and far only
  after `--distance-calibrate`.

## Not yet

Music, several desks, two pictures for two eyes.

## What it remembers (2026-12-23)

When it is closed it keeps where every panel was, which of them were put away, which note
and picture were open and which solid was shown (`app/desk_layout.py`, `desk_layout.json` in
HoloControl's folder): numbers and the panels' own names, no names or contents of the
owner's files. `--tidy-desk` begins in the usual order. A file that does not describe this
desktop is not used.
