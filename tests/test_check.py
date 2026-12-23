"""``--check``: what it says, and that it leaves everything alone."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from holocontrol.app import check
from holocontrol.app.check import MISSING, NOTE, OK, Finding
from holocontrol.app.cli import main
from holocontrol.vision import model_store


class Camera:
    def __init__(self, rate=30.0, level=120, pictures=10_000):
        self.rate, self.level, self.pictures = rate, level, pictures
        self.began, self.closed = time.monotonic(), False

    def latest(self):
        n = min(self.pictures, int((time.monotonic() - self.began) * self.rate))
        if n == 0:
            return None, 0.0, 0
        return np.full((48, 64, 3), self.level, np.uint8), self.began + n / self.rate, n

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _no_model(monkeypatch, tmp_path):
    monkeypatch.setattr(model_store, "MODEL_PATH", tmp_path / "none")
    monkeypatch.setenv("HOLOCONTROL_HOME", str(tmp_path / "own"))


def _status(findings):
    return {f.what: f.status for f in findings}


@pytest.mark.parametrize("camera, camera_is, light_is", [
    (Camera, OK, OK), (lambda: Camera(rate=12.0), NOTE, OK), (lambda: Camera(level=12), OK, NOTE),
    (lambda: Camera(level=240), OK, NOTE),
])
def test_the_camera_and_the_light(camera, camera_is, light_is):
    one = camera()
    found = check.check_camera(0, 0.5, lambda device: one)
    assert _status(found) == {"camera": camera_is, "light": light_is} and one.closed
    assert all(f.do for f in found if f.status != OK)


def test_a_camera_that_cannot_be_opened_or_gives_nothing(monkeypatch):
    def refused(device):
        raise RuntimeError("not allowed")

    (found,) = check.check_camera(0, 0.1, refused)
    assert found.status == MISSING and "not allowed" in found.detail
    clock = [0.0]
    monkeypatch.setattr(check, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + 0.5)))
    silent = Camera(pictures=0)
    (found,) = check.check_camera(0, 0.1, lambda device: silent)
    assert found.status == MISSING and silent.closed


def test_models_here_damaged_and_not_here(tmp_path, monkeypatch):
    spec = model_store.HAND_LANDMARKER
    good = b"x" * 10
    (tmp_path / spec.filename).write_bytes(good)
    assert check.check_models(folder=tmp_path)[0].status == MISSING
    monkeypatch.setattr(model_store, "sha256_of", lambda path: spec.sha256)
    first, *others = check.check_models(folder=tmp_path)
    assert first.status == OK and all(f.status == NOTE and "fetch" in f.do for f in others)
    assert len(others) == len(model_store.MODELS) - 1 == len(check._NEEDED_FOR) - 1


def test_fetching_only_when_asked(tmp_path, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(model_store, "ensure_model", lambda spec, folder: asked.append(spec.key))
    check.check_models(folder=tmp_path)
    assert asked == []
    assert all(f.status == OK for f in check.check_models(True, tmp_path)) and len(asked) == len(model_store.MODELS)

    def fails(spec, folder):
        raise RuntimeError("no network")

    monkeypatch.setattr(model_store, "ensure_model", fails)
    assert all(f.status == MISSING for f in check.check_models(True, tmp_path))


@pytest.mark.parametrize("trusted, status", [(True, OK), (False, NOTE)])
def test_a_mac_with_and_without_the_permission(monkeypatch, trusted, status):
    def rect(w, h):
        return SimpleNamespace(origin=SimpleNamespace(x=0, y=0), size=SimpleNamespace(width=w, height=h))

    screen = SimpleNamespace(visibleFrame=lambda: rect(1512, 900), frame=lambda: rect(1512, 982))
    kit = SimpleNamespace(NSScreen=SimpleNamespace(screens=lambda: [screen]))
    monkeypatch.setitem(sys.modules, "AppKit", kit)
    monkeypatch.setitem(sys.modules, "ApplicationServices", SimpleNamespace(AXIsProcessTrusted=lambda: trusted))
    for module in ("macos_cursor", "macos_windows"):
        monkeypatch.setattr(f"holocontrol.platform.{module}.is_macos", lambda: True)
    found = _status(check.check_mac("Darwin"))
    assert found == {"macOS": OK, "displays": OK, "Accessibility": status}


def test_broken_mac_parts_do_not_end_the_check(monkeypatch):
    monkeypatch.setitem(sys.modules, "AppKit", None)
    assert check.check_mac("Darwin")[-1].status == MISSING


def test_the_own_folder(tmp_path, monkeypatch):
    (tmp_path / "own" / "desk").mkdir(parents=True)
    (tmp_path / "own" / "desk" / "a.txt").write_text("a")
    found = check.check_folders()
    assert "1 notes, 0 pictures" in next(f.detail for f in found if f.what == "holographic desktop")
    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("HOLOCONTROL_HOME", str(tmp_path / "file"))
    assert check.check_folders()[0].status == MISSING


def test_the_whole_command(monkeypatch, capsys):
    monkeypatch.setattr(check, "check_camera", lambda device: [Finding(OK, "camera", f"number {device}")])
    monkeypatch.setattr(check, "check_program", lambda: [Finding(OK, "Python")])
    monkeypatch.setattr(check, "check_models", lambda fetch: [Finding(NOTE, "model", str(fetch), "fetch it")])
    assert main(["--check", "fetch", "--device", "2"]) == 0
    out = capsys.readouterr().out
    assert "number 2" in out and "True" in out and "-> fetch it" in out and "Ready, with" in out
    monkeypatch.setattr(check, "check_program", lambda: [Finding(MISSING, "Python", "", "help")])
    assert main(["--check"]) == 1
    assert "1 missing" in capsys.readouterr().out


@pytest.mark.parametrize("content", [b"", b"damaged"])
def test_a_broken_model_is_neither_deleted_nor_fetched(tmp_path, monkeypatch, content):
    path = tmp_path / "hand.task"
    path.write_bytes(content)
    monkeypatch.setattr(model_store, "MODEL_PATH", path)
    monkeypatch.setattr(model_store, "ensure_model", lambda *a: pytest.fail("fetched"))
    check.check_camera(0, 0.3, lambda device: Camera())
    assert path.read_bytes() == content
