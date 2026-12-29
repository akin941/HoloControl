"""Gesture bench: a guided, labelled recording of real use, and its scorecard.

Tuning gestures on an unlabelled trace means guessing what the user meant.
The bench removes the guess: the live loop shows one instruction at a time
("single click 10 times", "drag 5 times", ...) and writes the active stage
name into every trace frame (``bench_stage``). ``holocontrol-bench-eval``
then replays that trace through the CURRENT code and scores each stage
against what the instruction asked for, so a change can be measured on the
owner's own hand without another camera session.

With ``--two-hands`` the script is another one, for taking, throwing and stretching
windows, and ``holocontrol-hands-eval`` scores it.

Pure: no clock, no I/O. The loop passes elapsed seconds in.
"""

from __future__ import annotations

from dataclasses import dataclass

from holocontrol.bench_words import ENGLISH_HEADS, TURKISH, TURKISH_HEADS


@dataclass(frozen=True)
class BenchStage:
    name: str
    instruction: str
    seconds: float
    target: int = 0
    """How many of the stage's gesture the instruction asks for (0: none)."""


PREP_SECONDS = 4.0
"""A labelled "prep" gap before every stage, excluded from scoring, so the
user can read the instruction and settle before it counts."""

STAGES: tuple[BenchStage, ...] = (
    BenchStage("rest", "Rest your hand in view, relaxed. Do not pinch, do not make a fist.", 15.0),
    BenchStage("move", "Move the cursor around in big slow circles. No pinch, no fist.", 15.0),
    BenchStage("click", "SINGLE CLICK 10 times: pinch and release, about once a second.", 25.0, 10),
    BenchStage(
        "double",
        "DOUBLE CLICK 8 times: two quick pinches, then pause about 2 seconds.",
        35.0,
        8,
    ),
    BenchStage(
        "drag",
        "DRAG 5 times: pinch, move your hand about 10 cm, release, pause.",
        35.0,
        5,
    ),
    BenchStage(
        "clutch",
        "CLUTCH 5 times: make a fist, move the fist, open the hand, move on.",
        30.0,
        5,
    ),
    BenchStage("hold", "PRESS AND HOLD 3 times: pinch, keep still 2 s, release.", 25.0, 3),
    BenchStage(
        "drag_fist",
        "DRAG then DROP WITH A FIST 4 times: pinch, move, close into a fist, open.",
        35.0,
        4,
    ),
    BenchStage("rest_end", "Rest your hand again. Do not pinch, do not make a fist.", 10.0),
)

_TAKE = "Pinch with the OTHER hand to take a window,"
TWO_HANDS_STAGES: tuple[BenchStage, ...] = (
    BenchStage("both_rest", "Both hands open in view, relaxed. Move them about a little. No pinch.", 12.0),
    BenchStage(
        "beside", "Other hand open in view. SINGLE CLICK 6 times with the hand that moves the cursor.",
        18.0, 6,
    ),
    BenchStage(
        "carry", f"CARRY 8 times: {_TAKE} move it calmly with the first, hold still, open the other hand.",
        48.0, 8,
    ),
    *(
        BenchStage(
            f"throw_{way}", f"THROW {way.upper()} 5 times: {_TAKE} swing the first hand {way}, "
            "open the other in mid-swing.", 25.0, 5,
        )
        for way in ("left", "right", "up", "down")
    ),
    BenchStage(
        "stretch", f"STRETCH 4 times: {_TAKE} pinch with the first too, pull apart, open both.",
        30.0, 4,
    ),
    BenchStage("both_end", "Both hands open again. No pinch.", 8.0),
)
"""With ``--two-hands``; scored by ``holocontrol-hands-eval``. "The other hand" is the one
that does not move the cursor."""


def stages_for(two_hands: bool) -> tuple[BenchStage, ...]:
    return TWO_HANDS_STAGES if two_hands else STAGES


@dataclass(frozen=True)
class BenchPosition:
    stage: str
    """Stage name, "prep" between stages, or "done" after the last one."""
    upcoming: BenchStage | None
    """The stage being prepared for or running (None once done)."""
    remaining: float
    """Seconds left in the current stage or prep gap."""
    index: int
    """1-based index of ``upcoming`` (0 once done)."""


def total_seconds(stages: tuple[BenchStage, ...] = STAGES) -> float:
    return sum(PREP_SECONDS + s.seconds for s in stages)


def position(elapsed: float, stages: tuple[BenchStage, ...] = STAGES) -> BenchPosition:
    """Where the bench is ``elapsed`` seconds after it started."""
    t = max(0.0, elapsed)
    for i, stage in enumerate(stages, start=1):
        if t < PREP_SECONDS:
            return BenchPosition("prep", stage, PREP_SECONDS - t, i)
        t -= PREP_SECONDS
        if t < stage.seconds:
            return BenchPosition(stage.name, stage, stage.seconds - t, i)
        t -= stage.seconds
    return BenchPosition("done", None, 0.0, 0)


def overlay_lines(
    pos: BenchPosition, stages: tuple[BenchStage, ...] = STAGES, language: str = "en"
) -> tuple[str, ...]:
    """The instruction lines the live overlay shows."""
    turkish = language == "tr"
    name, ready, now, done = TURKISH_HEADS if turkish else ENGLISH_HEADS
    if pos.upcoming is None:
        return (done,)
    task = pos.upcoming.instruction
    if turkish:
        task = TURKISH.get(pos.upcoming.name, task)
    head = (ready if pos.stage == "prep" else now).format(pos.remaining)
    return (f"{name} {pos.index}/{len(stages)}  {head}", task)
