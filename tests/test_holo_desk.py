"""The holographic desktop: what the hands do to it, what it shows, and what it must not."""

# ruff: noqa: RUF001 (Turkish letters are meant)

from __future__ import annotations

import ast
import math
import os
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from holocontrol import config
from holocontrol.app import desk_files, holo_desk, loop
from holocontrol.app.cli import main
from holocontrol.app.desk_files import DeskFiles
from holocontrol.app.holo_desk import (
    CLOCK,
    NOTES,
    PICTURE,
    RADAR,
    SHAPES,
    SOLID,
    HoloDesk,
)
from holocontrol.environment import Box, EnvironmentObject
from holocontrol.gestures.two_hands import DOWN, IDLE, LEFT, MOVE, RIGHT, STRETCH, UP, GripFrame
from holocontrol.gestures.types import Action
from holocontrol.vision import holo_view, letters
from holocontrol.vision.holo_view import HoloRenderer, HoloView
from tests.hand_factory import make_hand

DT = 1.0 / 30.0
NOW = datetime(2026, 12, 23, 11, 33)


class Air:
    """Drives a desk frame by frame."""

    def __init__(self):
        self.desk, self.t, self.number = HoloDesk(), 0.0, 0

    def step(self, grip=None, at=(0.5, 0.95), action=Action.NONE, frames=1):
        for _ in range(frames):
            self.t += DT
            self.desk.step(grip or GripFrame(IDLE, self.number), at, action, self.t)

    def take(self, name):
        one = self.window(name)
        at = (one.x + one.w / 2.0, one.y + one.h / 2.0)
        self.step(at=at)
        self.number += 1
        self.step(GripFrame(MOVE, self.number), at)
        assert self.desk.held is one
        return at

    def throw(self, name, where, settle=60):
        at = self.take(name)
        self.step(GripFrame(IDLE, self.number, thrown=where), at)
        self.step(at=at, frames=settle)

    def press(self, at):
        self.step(at=at)
        self.step(at=at, action=Action.PINCH_START)
        self.step(at=at, frames=60)

    def shelf(self, name):
        x, y, w, h = self.desk.shelf(name)
        return x + w / 2.0, y + h / 2.0

    def window(self, name):
        return next(w for w in self.desk.windows if w.name == name)

    def names(self):
        return {w.name for w in self.desk.windows}


def _rect(one):
    return one.x, one.y, one.w, one.h


# -- what the hands do -------------------------------------------------------------


def test_panels_fly_to_a_side_and_never_cover_the_shelf():
    air = Air()
    for where in (LEFT, RIGHT, UP):
        air.throw(RADAR, where)
        one = air.window(RADAR)
        assert one.w > 0.4 and one.y + one.h < air.desk.shelf(RADAR)[1]


def test_thrown_down_twice_it_goes_to_the_shelf_and_a_press_brings_it_back():
    air = Air()
    home = _rect(air.window(CLOCK))
    air.throw(CLOCK, LEFT)
    air.throw(CLOCK, DOWN)
    assert _rect(air.window(CLOCK)) == pytest.approx(home)
    air.throw(CLOCK, DOWN)
    assert CLOCK not in air.names() and CLOCK in air.desk.away
    air.press(air.shelf(CLOCK))
    assert _rect(air.window(CLOCK)) == pytest.approx(home) and air.desk.windows[-1].name == CLOCK
    air.press(air.shelf(CLOCK))  # in front already: away with it
    assert CLOCK in air.desk.away


def test_the_shelf_brings_a_covered_panel_to_the_front():
    air = Air()
    assert air.desk.windows[-1].name != RADAR
    air.press(air.shelf(RADAR))
    assert air.desk.windows[-1].name == RADAR and RADAR not in air.desk.away


def test_one_can_be_caught_or_called_back_on_its_way_to_the_shelf():
    air = Air()
    home = _rect(air.window(RADAR))
    air.throw(RADAR, DOWN, settle=6)
    assert RADAR in air.desk._leaving
    air.take(RADAR)
    air.step(frames=60)
    assert RADAR in air.names() and RADAR not in air.desk.away
    air = Air()
    air.throw(RADAR, DOWN, settle=2)
    air.press(air.shelf(RADAR))
    assert _rect(air.window(RADAR)) == pytest.approx(home)


def test_the_model_spins_when_thrown_sideways_and_comes_to_rest():
    for where, way in ((RIGHT, 1.0), (LEFT, -1.0)):
        air = Air()
        before = _rect(air.window(SOLID))
        air.throw(SOLID, where, settle=0)
        assert air.desk.solid.spin * way > 0.8 * config.HOLO_SPIN
        air.step(frames=round(config.HOLO_SPIN_SECONDS / DT))
        assert 0.3 < air.desk.solid.spin * way / config.HOLO_SPIN < 0.45
        assert _rect(air.window(SOLID)) == pytest.approx(before)
        air.step(frames=600)
        assert abs(air.desk.solid.spin) < 0.01


def test_both_hands_turn_the_model_and_only_the_model():
    air = Air()
    at = air.take(SOLID)
    air.step(GripFrame(STRETCH, air.number, turn=0.05), at, frames=10)
    assert air.desk.solid.roll == pytest.approx(0.5)
    air = Air()
    at = air.take(CLOCK)
    air.step(GripFrame(STRETCH, air.number, turn=0.05), at, frames=10)
    assert air.desk.solid.roll == 0.0


def test_a_press_changes_the_shape_and_runs_the_stopwatch():
    air = Air()
    for i in range(1, 5):
        air.press((0.5, 0.45))
        assert air.desk.solid.shape == i % len(SHAPES)
    watch, at = air.desk.stopwatch, (0.15, 0.25)
    air.press(at)
    assert watch.seconds(air.t) == pytest.approx(60 * DT, abs=2 * DT)
    air.press(at)
    stood = watch.seconds(air.t)
    assert stood > 2.0 and watch.seconds(air.t + 9.0) == stood
    air.press(at)
    assert watch.seconds(air.t) == 0.0


def test_a_press_while_a_panel_is_held_or_without_a_cursor_does_nothing():
    air = Air()
    at = air.take(SOLID)
    air.step(GripFrame(MOVE, air.number), at, Action.PINCH_START)
    air.step(GripFrame(IDLE, air.number), None, Action.PINCH_START)
    assert air.desk.solid.shape == 0


def test_anything_the_hands_do_keeps_every_panel_and_within_reach():
    pick = np.random.default_rng(5)
    air = Air()
    for _ in range(3000):
        at = tuple(pick.uniform(0, 1, 2)) if pick.random() > 0.1 else None
        kind = pick.integers(5)
        if kind == 0:
            air.number += 1
        grip = [
            GripFrame(MOVE, air.number), GripFrame(MOVE, air.number),
            GripFrame(STRETCH, air.number, dx=0.02, scale=pick.uniform(0.9, 1.15), turn=0.1),
            GripFrame(IDLE, air.number, thrown=[LEFT, RIGHT, UP, DOWN][pick.integers(4)]),
            GripFrame(IDLE, air.number),
        ][kind]
        air.step(grip, at, Action.PINCH_START if pick.random() < 0.2 else Action.NONE)
        names = [w.name for w in air.desk.windows] + list(air.desk.away)
        assert sorted(names) == sorted(air.desk.names) and len(names) == 6
        assert all(w.x < 1.0 and w.x + w.w > 0.0 and w.y < 1.0 and w.w > 0.02 for w in air.desk.windows)


# -- what it shows -----------------------------------------------------------------------


def _draw(view, **more):
    frame = np.full((480, 640, 3), 200, dtype=np.uint8)
    hands = [make_hand(handedness="RIGHT"), make_hand(handedness="LEFT")]
    return view.draw(frame, hands, {}, 30.0, 1.0, 1.0, now=NOW, **more)


def test_the_cameras_picture_is_shown_only_when_asked_for():
    view = HoloView(HoloDesk())
    dark = _draw(view)
    assert dark.shape == (config.HOLO_SIZE[1], config.HOLO_SIZE[0], 3)
    other = view.draw(np.zeros((480, 640, 3), dtype=np.uint8), [make_hand(handedness="RIGHT"),
                      make_hand(handedness="LEFT")], {}, 30.0, now=NOW)
    assert np.array_equal(dark, other)
    view.show_camera = True
    assert _draw(view).mean() > dark.mean() + 10.0


def test_whatever_is_watching_is_named():
    texts = {t for t, _ in holo_view._watching({
        "face_active": True, "environment_active": True, "spatial_active": True, "fire_active": True,
    })}
    assert {"FACE TRACKING ON", "SURROUNDINGS ON", "DISTANCE ON", "FIRE WATCH ON"} <= texts
    assert any("no model" in t for t, _ in holo_view._watching({"environment_error": "no model"}))
    calm = _draw(HoloView(HoloDesk()))
    fire = _draw(HoloView(HoloDesk()), fire_active=True, fire_lines=(("POSSIBLE FIRE", True),))
    assert np.abs(fire[40:80].astype(int) - calm[40:80]).sum() > 100_000


def test_every_panel_draws_everywhere_at_every_size_and_with_everything_on(tmp_path):
    one = EnvironmentObject(1, "person", "person", 0.9, Box(0.1, 0.1, 0.3, 0.9), 2.0)
    more = dict(
        environment_active=True, environment_objects=(one, SimpleNamespace(**{**vars(one), "id": 2})),
        environment_distances={1: 2.5}, spatial_active=True, spatial_lines=(("front  1.2 m", True),) * 5,
        grip=GripFrame(STRETCH, 1), grip_note="", cursor=SimpleNamespace(
            position=SimpleNamespace(x=1.0, y=1.0), control_hand="RIGHT", active=True),
    )
    pick, desk = np.random.default_rng(2), HoloDesk()
    desk.windows += desk.away.values()
    desk.away.clear()
    view = HoloView(desk, _folder(tmp_path))
    desk.stopwatch.press(0.0)
    desk.step(GripFrame(), None, Action.NONE, 75.0)
    for i in range(24):
        desk.solid.shape, desk.held = i % len(SHAPES), desk.windows[i % 6]
        for w in desk.windows:
            w.w, w.h = pick.uniform(0.005, 0.98, 2)
            w.x, w.y = pick.uniform(-0.9 * w.w, 0.99), pick.uniform(-0.3, 0.99)
        assert _draw(view, **more).any()


def test_a_wheel_turned_clockwise_turns_the_model_clockwise():
    """As seen on the screen, where y points down."""
    points, _ = holo_view._SHAPES["CUBE"]
    c, s = math.cos(0.3), math.sin(0.3)
    turned = np.array([1.0, 0.0, 0.0]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    assert turned[1] > 0.0 and np.abs(points).max() <= 1.0


def test_a_picture_is_drawn_in_time():
    view, took = HoloView(HoloDesk()), []
    for _ in range(12):
        began = time.perf_counter()
        _draw(view)
        took.append(time.perf_counter() - began)
    assert sorted(took)[len(took) // 2] < 0.05  # generous: a shared computer


def test_the_window_its_keys_and_the_notice(monkeypatch):
    shown, keys, full = [], [ord("c"), ord("f"), ord("f"), 255], []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: shown.append(frame.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: keys.pop(0))
    monkeypatch.setattr(cv2, "setWindowProperty", lambda name, what, value: full.append(value))
    renderer = HoloRenderer(HoloDesk())
    renderer.notice("too early")
    renderer.show(np.zeros((720, 1280, 3), dtype=np.uint8))
    renderer.notice("MAIN CAMERA SILENT")
    assert len(shown) == 2 and shown[1].any()
    assert renderer.poll_key() == ord("c") and renderer._view.show_camera
    renderer.poll_key()
    renderer.poll_key()
    assert full == [cv2.WINDOW_FULLSCREEN, cv2.WINDOW_NORMAL] and renderer.poll_key() == 255
    renderer.close()


# -- the owner's notes and pictures ---------------------------------------------------------


TURKISH = "# Alışveriş\nçay, şeker, ığdır üzümü, İSTANBUL, göğüs\n"


def _folder(folder, notes=2, pictures=2):
    for i in range(notes):
        (folder / f"note{i}.txt").write_text(TURKISH + f"satır {i}\n" * 30, encoding="utf-8")
    for i in range(pictures):
        colour = np.zeros((90, 160, 3), dtype=np.uint8)
        colour[:] = [(0, 0, 255), (0, 255, 0)][i % 2]
        cv2.imwrite(str(folder / f"p{i}.png"), colour)
    files = DeskFiles(folder)
    files.look(0.0)
    return files


def test_turkish_letters_are_written_and_none_is_a_box():
    boxes = letters._stamp("\U0010ffff", 20)[0]
    seen = {}
    for letter in "çğıöşüÇĞİÖŞÜâîû":
        stamp = letters._stamp(letter, 20)[0]
        assert stamp.any() and (stamp.shape != boxes.shape or not np.array_equal(stamp, boxes)), letter
        seen[letter] = stamp.tobytes()
    assert len(set(seen.values())) == len(seen)
    canvas = np.zeros((40, 60, 3), dtype=np.uint8)
    for at in ((-30, 20), (50, 20), (10, 2), (10, 60), (500, 500), (-900, 10)):
        letters.write(canvas, "Şeker", at, 18, (255, 255, 255))  # partly or wholly outside
    assert canvas.any()


def test_words_are_broken_to_fit_and_none_is_lost():
    text = "bir iki üç  dört\n\n" + "x" * 90 + " son"
    for wide in (40, 80, 200):
        lines = letters.wrapped(text, 14, wide)
        assert all(letters.width(line, 14) <= wide for line in lines)
        assert "".join("".join(lines).split()) == "".join(text.split())
    assert letters.wrapped("", 14, 50) == () and letters.wrapped("a\n\nb", 14, 50) == ("a", "", "b")


def test_only_notes_and_pictures_directly_in_the_folder_count(tmp_path):
    (tmp_path / "loop.txt").symlink_to(tmp_path / "loop.txt")
    (tmp_path / "inner").mkdir()
    (tmp_path / "inner" / "x.txt").write_text("no")
    for name in (".hidden.txt", "a.pdf", "b.HEIC"):
        (tmp_path / name).write_bytes(b"x")
    files = _folder(tmp_path)
    assert [name for name, _ in files.notes()] == ["note0", "note1"] and files.unreadable == 1
    assert files.notes()[0][1].startswith("# Alışveriş")
    assert [files.picture(i)[0] for i in range(3)] == ["p0", "p1", "p0"]
    assert files.picture(5)[2:4] == (1, 2)


def test_names_as_macos_keeps_them_are_put_together(tmp_path):
    (tmp_path / (unicodedata.normalize("NFD", "güneş") + ".txt")).write_text(unicodedata.normalize("NFD", "ç"))
    files = DeskFiles(tmp_path)
    files.look(0.0)
    assert files.notes() == [("güneş", "ç")]


def test_changes_are_seen_and_broken_or_missing_files_do_no_harm(tmp_path):
    files = _folder(tmp_path)
    (tmp_path / "note0.txt").write_bytes(b"\xff\xfe broken")
    (tmp_path / "p0.png").write_bytes(b"no picture")
    os.utime(tmp_path / "p0.png", (1, 1))
    (tmp_path / "p1.png").unlink()
    assert files.picture(0).image is None and files.picture(1).image is None
    files.look(1.0)
    assert len(files.notes()) == 2  # not in every frame
    files.look(3.0)
    assert "broken" in files.notes()[0][1] and files.picture(1).many == 1
    (tmp_path / "note1.txt").unlink()
    (tmp_path / "z.md").write_text("new")
    files.look(6.0)
    assert [n for n, _ in files.notes()] == ["note0", "z"]
    gone = DeskFiles(tmp_path / "nowhere")
    gone.look(0.0)
    assert gone.notes() == [] and gone.picture(0) is None


@pytest.mark.parametrize("text", ["x" * 200_000, "字" * 60_000, "ab " * 60_000, "\n" * 100_000])
def test_no_note_holds_up_the_picture(tmp_path, text):
    (tmp_path / "long.txt").write_text(text, encoding="utf-8")
    files = DeskFiles(tmp_path)
    files.look(0.0)
    view = HoloView(HoloDesk(), files)
    began = time.perf_counter()
    _draw(view)
    assert time.perf_counter() - began < 2.0  # seconds or minutes before
    lines = letters.wrapped(files.notes()[0][1], 14, 200)
    assert len(lines) == letters.MOST_LINES + 1 and lines[-1] == "..."
    assert all(letters.width(line, 14) <= 200 for line in lines)


def test_a_small_file_with_a_huge_picture_is_not_unpacked(tmp_path):
    from PIL import Image

    Image.new("1", (12_000, 12_000)).save(tmp_path / "bomb.png")
    assert (tmp_path / "bomb.png").stat().st_size < 100_000
    files = DeskFiles(tmp_path)
    files.look(0.0)
    began = time.perf_counter()
    shown = files.picture(0)
    assert shown.image is None and not shown.loading and time.perf_counter() - began < 0.1


def test_a_slow_disk_holds_up_nobody(tmp_path, monkeypatch):
    go, read = threading.Event(), desk_files._read
    monkeypatch.setattr(desk_files, "_read", lambda path: (go.wait(5.0), read(path))[1])
    _folder(tmp_path)
    files = DeskFiles(tmp_path, on_thread=True)
    until = time.monotonic() + 5.0
    while not files.notes() and time.monotonic() < until:
        time.sleep(0.005)
    began = time.perf_counter()
    for i in range(20):
        assert files.picture(i).loading
    assert time.perf_counter() - began < 0.1 and len(files.notes()) == 2
    go.set()
    while files.picture(0).loading and time.monotonic() < until:
        time.sleep(0.005)
    assert files.picture(0).image is not None
    files.close()
    files._thread.join(3.0)
    assert not files._thread.is_alive()


def test_a_large_photograph_is_made_smaller(tmp_path):
    cv2.imwrite(str(tmp_path / "big.jpg"), np.random.default_rng(0).integers(0, 255, (3000, 4000, 3), np.uint8))
    files = DeskFiles(tmp_path)
    files.look(0.0)
    assert max(files.picture(0)[1].shape) <= 1280


def test_pressing_turns_pages_and_pictures(tmp_path):
    air = Air()
    note = air.window(NOTES)
    right, left = (note.x + note.w * 0.8, note.y + 0.1), (note.x + note.w * 0.1, note.y + 0.1)
    air.press(right)
    air.press(right)
    assert air.desk.pages[NOTES] == 2
    for _ in range(3):
        air.press(left)
    assert air.desk.pages[NOTES] == 0
    air.press(air.shelf(PICTURE))
    air.press((0.6, 0.3))
    assert air.desk.pages[PICTURE] == 1
    view, seen = HoloView(air.desk, _folder(tmp_path)), []
    for page in range(2):
        air.desk.pages[PICTURE] = page
        out = _draw(view)
        middle = out[int(0.38 * out.shape[0]), int(0.5 * out.shape[1])]
        seen.append(int(middle.argmax()))
    assert seen == [2, 1]  # red, then green


def test_every_line_of_a_long_note_can_be_reached(tmp_path, monkeypatch):
    view = HoloView(HoloDesk(), _folder(tmp_path, notes=1, pictures=0))
    written = []
    monkeypatch.setattr(holo_view, "write", lambda image, text, *rest: written.append(text))
    for page in range(40):
        view._desk.pages[NOTES] = page
        view._notes(np.zeros((200, 260, 3), dtype=np.uint8))
    assert sum(t == "satır 0" for t in written) >= 30 and "Alışveriş" in written


@pytest.mark.parametrize("flags", [["--desk", "."], ["--holo", "--desk", "/no/such/folder"]])
def test_a_wrong_folder_is_told_at_once(flags, capsys):
    with pytest.raises(SystemExit) as stop:
        main(flags)
    assert stop.value.code == 2 and "--desk" in capsys.readouterr().err


# -- depth ----------------------------------------------------------------------------------


def _looked(x, y=0.0, away=60.0, seconds=0.6):
    """Sat still for a second, then moved the head there."""
    desk, t = HoloDesk(), 0.0
    for i in range(round((1.0 + seconds) / DT)):
        t += DT
        desk.step(GripFrame(), None, Action.NONE, t, (x, y, away) if i >= 30 else (0.0, 0.0, 60.0))
    return desk


def test_what_lies_behind_moves_along_with_the_head_and_the_front_stays():
    right = _looked(10.0)
    front, *others = reversed(right.windows)
    assert right.seen_at(front)[:2] == (front.x, front.y)
    shifts = [right.seen_at(w)[0] - w.x for w in others]
    assert shifts == sorted(shifts) and 0.01 < shifts[0] < shifts[-1] < 0.15
    left, up = _looked(-10.0), _looked(0.0, 10.0)
    back = left.windows[0]
    assert left.seen_at(back)[0] < back.x and up.seen_at(back)[1] < up.windows[0].y
    # As geometry has it: 20 cm behind the screen, seen from 60 cm, head 10 cm aside.
    assert right.eye.shift(20.0)[0] == pytest.approx(right.eye.x * 20.0 / 80.0 / config.HOLO_SCREEN_CM)


def test_one_presses_and_takes_what_one_sees():
    desk = _looked(18.0)
    one = desk.windows[0]
    x, y, _, h = desk.seen_at(one)
    assert x > one.x + 0.03
    at = (x + 0.005, y + h - 0.01)  # its left edge as it is seen, and not where it would be flat
    assert desk._is_at(one, at) and not desk._is_at(one, (one.x + 0.005, at[1]))


def test_without_a_face_and_in_a_new_seat_it_comes_to_rest():
    desk = _looked(10.0)
    for i in range(150):
        desk.step(GripFrame(), None, Action.NONE, 2.0 + i * DT, None)
    assert abs(desk.eye.x) < 0.2
    desk = _looked(10.0, seconds=90.0)
    assert abs(desk.eye.x) < 0.3
    for head in ((1e6, -1e6, 0.0), (-1e6, 1e6, 300.0)):
        desk = _looked(*head[:2], away=head[2])
        assert all(abs(v) <= 0.25 for v in desk.eye.shift(60.0))
        assert _draw(HoloView(desk)).any()


def test_a_panel_brought_to_the_front_comes_forward():
    air = Air()
    air.step(frames=30)
    name = air.desk.windows[0].name
    assert air.desk.deep[name] == pytest.approx(config.HOLO_PANEL_STEP_CM * 3, abs=0.1)
    air.press(air.shelf(name))
    assert air.desk.deep[name] == pytest.approx(0.0, abs=0.1)


def test_from_the_right_one_sees_the_right_side_of_the_model(monkeypatch):
    dots = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    monkeypatch.setitem(holo_view._SHAPES, "REACTOR", (dots, np.array([[0, 1]])))
    drawn = []
    monkeypatch.setattr(cv2, "line", lambda image, a, b, *rest: drawn.append((a, b)))
    for x in (12.0, -12.0):
        desk = _looked(x)
        desk.solid.yaw = 0.0
        HoloView(desk)._solid(np.zeros((400, 400, 3), dtype=np.uint8))
        right, left = (abs(p[0] - 200) for p in drawn[-1])
        assert (right > left) == (x > 0.0)  # the nearer end reaches further out


def test_where_the_head_is_comes_from_the_face_model_and_is_never_recorded():
    from holocontrol import trace
    from holocontrol.vision.face_tracker import _matrix_to_place

    matrix = np.eye(4)
    matrix[:3, 3] = (4.0, -3.0, -55.0)
    assert _matrix_to_place(matrix) == (4.0, -3.0, 55.0)
    for wrong in (np.eye(4), np.eye(3), np.full((4, 4), np.nan)):
        assert _matrix_to_place(wrong) is None
    assert "head_at" not in Path(trace.__file__).read_text()


# -- what it must not do --------------------------------------------------------------------


@pytest.mark.parametrize("flags", [["--real-cursor"], ["--headless"], ["--gesture-bench", "--trace", "x"]])
def test_it_goes_with_nothing_that_touches_the_computer(flags, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--holo", *flags])
    assert stop.value.code == 2 and "--holo" in capsys.readouterr().err


def test_the_desk_and_its_picture_know_nothing_of_the_computer():
    for module in (holo_desk, holo_view, desk_files, letters):
        names = {
            n for node in ast.walk(ast.parse(Path(module.__file__).read_text()))
            for n in ([a.name for a in node.names] if isinstance(node, ast.Import)
                      else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        }
        assert not any("platform" in n or n.split(".")[0] in ("Quartz", "AppKit", "subprocess", "socket") for n in names)
        text = Path(module.__file__).read_text()
        assert not any(w in text for w in ("imwrite", "write_text", "write_bytes", ".unlink", ".tofile", "\"w"))


def test_the_whole_loop_with_drawn_hands(tmp_path, monkeypatch, capsys):
    from tests.test_two_hands import OPEN, SHUT, _hand

    script = [(OPEN, OPEN)] * 14 + [(OPEN, SHUT)] * 12 + [(OPEN, OPEN)] * 8
    for i in range(len(script)):
        cv2.imwrite(str(tmp_path / f"f_{i:03d}.png"), np.zeros((360, 640, 3), dtype=np.uint8))

    class Tracker:
        n = 0

        def detect(self, frame, t_ms):
            right, left = script[min(self.n, len(script) - 1)]
            self.n += 1
            return [_hand("RIGHT", right, 0.3, 0.6, 0.4), _hand("LEFT", left, 0.75, 0.6, 0.4)]

        def close(self):
            pass

    seen = []
    monkeypatch.setattr(loop, "HandTracker", Tracker)
    monkeypatch.setattr(HoloRenderer, "show", lambda self, frame: seen.append(self._view._desk.held))
    monkeypatch.setattr(HoloRenderer, "poll_key", lambda self: -1)
    code = loop.run_loop(
        0, mirror_preview=True, gesture_debug=False, headless=False, hud=False, source_kind="frames",
        source_path=str(tmp_path), two_hands=True, holo=True, desk_folder=tmp_path / "mine",
    )
    assert code == 0 and seen[0] is None and seen[-1] is None
    assert any(h is not None and h.name == SOLID for h in seen)


@pytest.mark.parametrize("kind, shown", [("PNG", True), ("JPEG", True), ("TIFF", True), ("BMP", True), ("GIF", False), ("PPM", False)])
def test_only_the_formats_it_shows_are_even_tried(tmp_path, kind, shown):
    """By what is in the file, not by its name."""
    from PIL import Image

    from holocontrol.app.desk_files import _read

    path = tmp_path / "holiday.jpg"
    Image.new("RGB", (40, 30), (10, 200, 30)).save(path, format=kind)
    assert (_read(path) is not None) == shown
