"""A live camera that stops delivering frames must not leave a button held.

Every release decision is made in ``Session.step``, which runs once per NEW
frame, so an unplugged camera or a stalled driver used to bypass all of them
and the OS button stayed down. The loop tests here drive the real
``run_loop`` with a fake clock, camera, tracker and in-memory backends: no
camera, no MediaPipe, no OS event.
"""

from __future__ import annotations

import numpy as np

from holocontrol import config
from holocontrol.app import loop, outputs
from holocontrol.app.session import Session
from holocontrol.gestures.types import CalibrationProfile
from holocontrol.platform.base import ScreenGeometry
from holocontrol.replay import load_trace, replay
from holocontrol.synthetic import FingerStates, make_hand, make_hand_3d
from holocontrol.vision.landmarks import Hand

DT = 1.0 / 30.0
POS = (500.0, 500.0)
LIMIT = config.CAMERA_SILENCE_RELEASE_SECONDS

LEFT_PROFILE = CalibrationProfile(
    contact_enter_2d=0.2974, contact_exit_2d=0.3699, local_gap_enter=1.0,
    min_pose_score=0.771, pose_min_margin=0.15,
)
RIGHT_PROFILE = CalibrationProfile(
    contact_enter_2d=0.35, contact_exit_2d=0.50, local_gap_enter=0.8,
    middle_contact_enter_2d=0.35, middle_contact_exit_2d=0.50, middle_local_gap_enter=0.8,
)


def index_hand(shape: str, dx: float = 0.0) -> Hand:
    return make_hand_3d(shape, offset=(dx, 0.0), handedness="RIGHT")


def middle_hand(gap: float) -> Hand:
    return make_hand(FingerStates(), thumb_gap=gap, thumb_anchor="middle")


# ------------------------------------------------------------------ #
# The live loop
# ------------------------------------------------------------------ #


class FakeTime:
    """Stands in for the ``time`` module inside loop.py."""

    def __init__(self) -> None:
        self.now = 100.0
        self.stall_at: float | None = None

    def monotonic(self) -> float:
        return self.now

    perf_counter = monotonic

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        if self.stall_at is not None and self.now >= self.stall_at:
            self.stall_at = None
            self.now += LIMIT + 0.05  # the OS did not schedule us in time


class Script:
    """Camera frames on a timeline: ``frames`` deliver, ``silence`` does not."""

    def __init__(self) -> None:
        self.t = 100.0
        self.items: list[tuple[float, list[Hand]]] = []

    def frames(self, hands: list[Hand], n: int) -> Script:
        for _ in range(n):
            self.t += DT
            self.items.append((self.t, hands))
        return self

    def silence(self, seconds: float) -> Script:
        """The next frame arrives ``seconds`` after the previous one."""
        self.t += seconds - DT
        return self


class Run:
    """What one scripted ``run_loop`` posted, before its own shutdown."""

    def __init__(self) -> None:
        self.left: list[tuple[float, str]] = []
        self.right: list[tuple[float, str]] = []

    @property
    def left_names(self) -> list[str]:
        return [name for _t, name in self.left]

    @property
    def right_names(self) -> list[str]:
        return [name for _t, name in self.right]


def drive(monkeypatch, script: Script, *, profile=LEFT_PROFILE, trace_path=None, stall_at=None) -> Run:
    clock = FakeTime()
    clock.stall_at = stall_at
    run = Run()
    ended = False
    end_t = script.t + DT

    class FakeCamera:
        def __init__(self, device: int = 0) -> None:
            self.sequence = 0
            self.current: tuple[np.ndarray | None, float] = (None, 0.0)

        def latest(self):
            nonlocal ended
            while self.sequence < len(script.items) and script.items[self.sequence][0] <= clock.now:
                self.current = (np.zeros((8, 8, 3), np.uint8), script.items[self.sequence][0])
                self.sequence += 1
            if clock.now > end_t:
                # Shutdown posts its own defensive UP; what matters here is
                # what was posted while the loop was running.
                ended = True
                raise KeyboardInterrupt
            return (*self.current, self.sequence)

        def close(self) -> None:
            pass

    class FakeTracker:
        def detect(self, frame, t_ms: int):
            return next(hands for t, hands in script.items if int(t * 1000) == t_ms)

        def close(self) -> None:
            pass

    class LeftBackend(outputs.DryRunButtonOutput):
        def left_down(self, click_state: int = 1) -> None:
            run.left.append((clock.now, f"DOWN({click_state})"))

        def left_up(self, click_state: int = 1) -> None:
            if not ended:
                run.left.append((clock.now, "UP"))

    class RightBackend(outputs.DryRunRightButtonOutput):
        def right_down(self, click_state: int = 1) -> None:
            run.right.append((clock.now, f"DOWN({click_state})"))

        def right_up(self, click_state: int = 1) -> None:
            if not ended:
                run.right.append((clock.now, "UP"))

    monkeypatch.setattr(loop, "time", clock)
    monkeypatch.setattr(loop, "Camera", FakeCamera)
    monkeypatch.setattr(loop, "HandTracker", FakeTracker)
    monkeypatch.setattr(loop, "DryRunButtonOutput", LeftBackend)
    monkeypatch.setattr(loop, "DryRunRightButtonOutput", RightBackend)
    monkeypatch.setattr(
        "holocontrol.platform.macos_cursor.read_screen_geometry",
        lambda: ScreenGeometry(origin_x=0.0, origin_y=0.0, width=1000.0, height=800.0),
    )
    code = loop.run_loop(
        0, False, False,
        profile=profile,
        real_cursor_dry_run=True,
        real_left_click=True,
        real_right_click=profile is RIGHT_PROFILE,
        headless=True,
        hud=False,
        trace_path=str(trace_path) if trace_path else None,
    )
    assert code == 0
    assert ended, "the script must run to its end"
    return run


def left_held() -> Script:
    return Script().frames([index_hand("open_pinch")], 9).frames([index_hand("pinch")], 6)


def right_held() -> Script:
    return Script().frames([middle_hand(0.60)], 9).frames([middle_hand(0.05)], 10)


def test_left_button_is_released_once_when_the_camera_goes_silent(monkeypatch):
    script = left_held()
    last_frame_t = script.t
    run = drive(monkeypatch, script.silence(5.0))
    assert run.left_names == ["DOWN(1)", "UP"]
    released_after = run.left[-1][0] - last_frame_t
    assert LIMIT < released_after <= LIMIT + 0.01


def test_right_button_is_released_once_when_the_camera_goes_silent(monkeypatch):
    script = right_held()
    last_frame_t = script.t
    run = drive(monkeypatch, script.silence(5.0), profile=RIGHT_PROFILE)
    assert run.right_names == ["DOWN(1)", "UP"]
    assert LIMIT < run.right[-1][0] - last_frame_t <= LIMIT + 0.01


def test_nothing_more_is_posted_when_frames_return_and_the_fingers_open(monkeypatch):
    """The pinch is still closed when the picture comes back: it must neither
    press again nor, on opening, post a second UP."""
    script = left_held().silence(2.0)
    script.frames([index_hand("pinch")], 10).frames([index_hand("open_pinch")], 10)
    assert drive(monkeypatch, script).left_names == ["DOWN(1)", "UP"]


def test_a_new_pinch_works_after_the_camera_comes_back(monkeypatch):
    script = left_held().silence(2.0)
    script.frames([index_hand("open_pinch")], 9).frames([index_hand("pinch")], 4)
    script.frames([index_hand("open_pinch")], 9)
    assert drive(monkeypatch, script).left_names == ["DOWN(1)", "UP", "DOWN(1)", "UP"]


def test_a_gap_shorter_than_the_limit_keeps_the_drag(monkeypatch):
    script = left_held()
    for _ in range(4):
        script.silence(LIMIT * 0.95).frames([index_hand("pinch")], 3)
    assert drive(monkeypatch, script).left_names == ["DOWN(1)"]


def test_a_loop_that_oversleeps_does_not_blame_a_healthy_camera(monkeypatch):
    """Frames kept arriving while the loop was stalled: that is not silence."""
    script = left_held()
    stall_at = script.t + DT / 2
    script.frames([index_hand("pinch")], 30)
    assert drive(monkeypatch, script, stall_at=stall_at).left_names == ["DOWN(1)"]


def test_a_right_pinch_still_closed_when_frames_return_posts_nothing_more(monkeypatch):
    script = right_held().silence(2.0)
    script.frames([middle_hand(0.05)], 10).frames([middle_hand(0.60)], 10)
    run = drive(monkeypatch, script, profile=RIGHT_PROFILE)
    assert run.right_names == ["DOWN(1)", "UP"]
    assert "DOWN(1)" not in run.left_names


def test_a_silent_camera_with_no_button_held_posts_nothing(monkeypatch):
    script = Script().frames([index_hand("open_pinch")], 9).silence(3.0)
    script.frames([index_hand("open_pinch")], 5)
    run = drive(monkeypatch, script)
    assert run.left == []


def test_the_trace_of_a_silent_release_replays_identically(monkeypatch, tmp_path):
    """Without a record of the release, a replay would keep the pinch held
    where the live session had dropped it, and --verify would diverge."""
    path = tmp_path / "silence.jsonl"
    script = left_held().silence(2.0)
    script.frames([index_hand("pinch", dx=-0.2)], 10).frames([index_hand("open_pinch")], 6)
    drive(monkeypatch, script, trace_path=path)

    header, frames = load_trace(path)
    assert len(frames) == len(script.items) + 1
    result, metrics = replay(header, frames, verify=True)
    assert result.mismatches == []
    assert result.counters.get("emergency_up") == 1
    assert metrics.emergency_releases == 1

    # The hand came back 0.2 of the picture away: no movement was sent for it.
    released = next(i for i, f in enumerate(frames) if not f["hands"])
    assert frames[released]["button"]["state"] == "UP"
    back = frames[released:released + 11]
    assert all(not f["output"]["emit"] for f in back)


# ------------------------------------------------------------------ #
# The Session decision
# ------------------------------------------------------------------ #


class Drive:
    def __init__(self) -> None:
        self.session = Session(profile=LEFT_PROFILE, button_enabled=True, mirror=False)
        self.t = 0.0
        self.seq = 0

    def run(self, hands: list[Hand], n: int) -> list:
        out = []
        for _ in range(n):
            self.t += DT
            self.seq += 1
            out.append(self.session.step(hands, self.t, DT, self.seq, cursor_position=POS))
        return out

    def silent(self, seconds: float):
        return self.session.release_if_camera_silent(self.t + seconds, self.t, self.seq)


def pressed() -> Drive:
    d = Drive()
    d.run([index_hand("open_pinch")], 9)
    d.run([index_hand("pinch")], 6)
    assert d.session.button is not None and d.session.button.is_down
    return d


def test_the_release_is_an_ordinary_emergency_frame_with_its_own_reason():
    d = pressed()
    frame = d.silent(LIMIT + 0.001)
    assert frame is not None
    assert frame.emergency == "camera silent"
    assert (frame.button_event, frame.button_state) == ("NONE", "UP")
    assert frame.interaction == "NO_HAND"
    assert not d.session.button.is_down
    assert d.silent(LIMIT + 1.0) is None  # nothing left to release


def test_no_decision_is_made_below_the_limit():
    d = pressed()
    assert d.silent(LIMIT - 0.001) is None
    assert d.session.button.is_down


def test_the_release_drops_the_double_click_history():
    d = Drive()
    d.run([index_hand("open_pinch")], 9)
    d.run([index_hand("pinch")], 3)
    d.run([index_hand("open_pinch")], 4)
    second = d.run([index_hand("pinch")], 3)
    assert [f.click_state for f in second if f.button_event == "LEFT_DOWN"] == [2]
    assert d.silent(LIMIT + 0.001) is not None
    assert not d.session.clicks.has_pending
    d.t += LIMIT + 0.001
    d.run([index_hand("open_pinch")], 6)
    third = d.run([index_hand("pinch")], 3)
    down = next(f for f in third if f.button_event == "LEFT_DOWN")
    assert (down.click_state, down.double_click_reason) == (1, "CLEARED_ABORT")


def test_the_cursor_does_not_move_when_the_hand_returns_elsewhere():
    d = pressed()
    before = d.run([index_hand("pinch")], 1)[0].cursor.position
    assert d.silent(LIMIT + 0.001) is not None
    d.t += 1.0
    back = d.run([index_hand("open_pinch", dx=-0.25)], 1)[0]
    assert back.cursor.position == before
    assert (back.cursor.cursor_dx, back.cursor.cursor_dy) == (0.0, 0.0)


def test_the_limit_is_past_the_dropout_grace():
    """Inside the grace, Session would bridge the missing hand, not release it."""
    assert config.HAND_DROPOUT_GRACE_SECONDS < LIMIT < 0.5
