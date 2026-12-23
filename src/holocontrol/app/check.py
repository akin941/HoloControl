"""``--check``: is everything there before a session begins?

Looks at the program, the permissions, the models, the camera and the folders, and says
what to do about whatever is missing. No mouse event, no window, no picture kept, and nothing
downloaded unless asked for with ``--check fetch``. It only makes HoloControl's own folder
if that is not there yet.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from holocontrol import config

OK, NOTE, MISSING = "ok", "note", "MISSING"
"""``note``: something will not work as well, or only a part that may not be wanted."""


@dataclass(frozen=True)
class Finding:
    status: str
    what: str
    detail: str = ""
    do: str = ""
    """What helps."""


def check_program() -> list[Finding]:
    out = []
    want, have = "3.12", platform.python_version()
    out.append(
        Finding(OK, "Python", have) if have.startswith(want)
        else Finding(MISSING, "Python", f"{have}, needs {want}", "start with 'uv run', not with python")
    )
    try:
        version = importlib.metadata.version("mediapipe")
        out.append(
            Finding(OK, "MediaPipe", version) if version == "0.10.21"
            else Finding(MISSING, "MediaPipe", f"{version}: later ones send usage data", "uv sync --extra dev --extra spatial")
        )
    except importlib.metadata.PackageNotFoundError:
        out.append(Finding(MISSING, "MediaPipe", "not installed", "uv sync --extra dev --extra spatial"))
    if importlib.util.find_spec("onnxruntime") is None:
        out.append(Finding(NOTE, "distance (--spatial)", "not installed", "uv sync --extra dev --extra spatial"))
    else:
        out.append(Finding(OK, "distance (--spatial)", "installed"))
    return out


def check_mac(system: str = "") -> list[Finding]:
    if (system or platform.system()) != "Darwin":
        return [Finding(NOTE, "macOS", "this is another system: no real mouse, no real windows")]
    out = [Finding(OK, "macOS", f"{platform.mac_ver()[0]} on {platform.machine()}")]
    try:
        from holocontrol.platform.macos_cursor import read_screen_geometry
        from holocontrol.platform.macos_windows import accessibility_granted, displays

        found = displays()
        each = ", ".join(f"{a.w:.0f} x {a.h:.0f}" for a in found)
        all_of_it = read_screen_geometry()
        out.append(
            Finding(OK, "displays", f"{len(found)}: {each}; together {all_of_it.width:.0f} x {all_of_it.height:.0f}")
            if found else Finding(MISSING, "displays", "macOS names none", "start it from a terminal on the Mac itself")
        )
        out.append(
            Finding(OK, "Accessibility", "allowed: clicks and real windows will work") if accessibility_granted()
            else Finding(
                NOTE, "Accessibility", "not allowed: no clicks, no real windows; the rest works",
                "System Settings > Privacy & Security > Accessibility: switch on the app you type this in, then start it again",
            )
        )
    except Exception as exc:  # whatever is broken there, the other checks still help
        out.append(Finding(MISSING, "macOS parts", f"{type(exc).__name__}: {exc}", "uv sync --extra dev --extra spatial"))
    return out


_NEEDED_FOR = {
    "hand_landmarker": "everything", "face_landmarker": "--face-tracking", "object_detector": "--environment",
    "depth_indoor": "--spatial", "image_embedder": "--fire-watch",
}


def check_models(fetch: bool = False, folder: Path | None = None) -> list[Finding]:
    from holocontrol.vision import model_store

    folder, out = folder or model_store.CACHE_DIR, []
    for spec in model_store.MODELS.values():
        what, size = f"model for {_NEEDED_FOR[spec.key]}", f"{spec.size_bytes / 1e6:.0f} MB"
        path = folder / spec.filename
        try:
            if path.exists() and model_store.sha256_of(path) != spec.sha256:
                out.append(Finding(MISSING, what, "the file is damaged", f"delete {path}, then --check fetch"))
            elif path.exists():
                out.append(Finding(OK, what, f"here, {size}"))
            elif fetch:
                print(f"fetching the {what}, {size} ...", flush=True)
                model_store.ensure_model(spec, folder)
                out.append(Finding(OK, what, f"fetched, {size}"))
            else:
                out.append(Finding(NOTE, what, f"not here yet, {size}", "uv run holocontrol --check fetch, or it comes on first use"))
        except (OSError, RuntimeError) as exc:
            out.append(Finding(MISSING, what, str(exc), "is there a network?"))
    return out


def check_camera(device: int, seconds: float = 2.0, open_camera: Callable[[int], object] | None = None) -> list[Finding]:
    """Looks at a few pictures and lets go of them again."""
    if open_camera is None:
        from holocontrol.vision.camera import Camera

        open_camera = Camera
    try:
        camera = open_camera(device)
    except Exception as exc:
        return [Finding(MISSING, "camera", str(exc), "see above; another camera: --device 1")]
    times: list[float] = []
    frame, last = None, -1
    try:
        until = time.monotonic() + seconds + 3.0  # it may need a moment to wake up
        while time.monotonic() < until and (len(times) < 5 or times[-1] - times[0] < seconds):
            picture, t, sequence = camera.latest()  # type: ignore[attr-defined]
            if picture is not None and sequence != last:
                frame, last = picture, sequence
                times.append(t)
            time.sleep(0.002)
    finally:
        camera.close()  # type: ignore[attr-defined]
    if frame is None or len(times) < 5:
        return [Finding(MISSING, "camera", "it opens but gives no pictures", "close other programs that use it, or try --device 1")]
    rate = (len(times) - 1) / max(1e-6, times[-1] - times[0])
    height, width = frame.shape[:2]
    out = [
        Finding(OK, "camera", f"{width} x {height}, {rate:.0f} pictures a second") if rate >= 24.0
        else Finding(NOTE, "camera", f"{width} x {height}, only {rate:.0f} pictures a second", "more light: a camera slows down in the dark")
    ]
    bright = float(np.mean(frame))
    if bright < 45.0:
        out.append(Finding(NOTE, "light", f"dark (brightness {bright:.0f} of 255)", "a lamp in front of you, no window behind you"))
    elif bright > 215.0:
        out.append(Finding(NOTE, "light", f"glaring (brightness {bright:.0f} of 255)", "less light into the camera"))
    else:
        out.append(Finding(OK, "light", f"brightness {bright:.0f} of 255"))
    out += _hands(frame)
    return out


def _hands(frame: np.ndarray) -> list[Finding]:
    """How long finding the hands takes on this computer."""
    from holocontrol.vision import model_store

    path = model_store.MODEL_PATH
    # Only with a whole one: the tracker would delete a damaged one and fetch another.
    if not path.exists() or model_store.sha256_of(path) != model_store.HAND_LANDMARKER.sha256:
        return []
    try:
        from holocontrol.vision.hand_tracker import HandTracker

        tracker, took = HandTracker(model_path=path), []
        try:
            for i in range(12):
                began = time.perf_counter()
                tracker.detect(frame, (i + 1) * 33)
                took.append(1000.0 * (time.perf_counter() - began))
        finally:
            tracker.close()
    except Exception as exc:
        return [Finding(MISSING, "finding hands", f"{type(exc).__name__}: {exc}", "uv sync --extra dev --extra spatial")]
    typical = float(np.median(took[2:]))
    return [
        Finding(OK, "finding hands", f"{typical:.0f} ms a picture") if typical < 25.0
        else Finding(NOTE, "finding hands", f"{typical:.0f} ms a picture: tight for 30 a second", "close other programs, plug in the power")
    ]


def check_folders() -> list[Finding]:
    from holocontrol.app import paths
    from holocontrol.app.desk_files import DeskFiles
    from holocontrol.app.settings import list_profiles

    out, folder = [], paths.support_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not os.access(folder, os.W_OK):
            raise OSError("it cannot be written to")
        out.append(Finding(OK, "own folder", str(folder)))
    except OSError as exc:
        return [Finding(MISSING, "own folder", f"{folder}: {exc}", "check its rights in Finder")]
    names = list_profiles()
    out.append(
        Finding(OK, "profiles", ", ".join(names)) if names
        else Finding(NOTE, "profiles", "none yet", "use --pinch-profile FILE, or uv run holocontrol --calibrate-all")
    )
    files = DeskFiles(paths.default_desk_folder())
    files.look(0.0)
    many = files.picture(0)
    detail = f"{len(files.notes())} notes, {many.many if many is not None else 0} pictures in {files.folder}"
    if files.unreadable:
        detail += f"; {files.unreadable} HEIC pictures cannot be read"
    out.append(Finding(OK, "holographic desktop", detail))
    socket = paths.intent_socket_path()
    if len(os.fsencode(socket)) > 103:  # what macOS allows
        out.append(Finding(NOTE, "--intents", f"the path is too long for macOS: {socket}", "--intents /tmp/hands.sock"))
    return out


def render(findings: Iterable[Finding]) -> str:
    lines = []
    for f in findings:
        lines.append(f"  {f.status:8s}{f.what:28s}{f.detail}")
        if f.do and f.status != OK:
            lines.append(f"{'':38s}-> {f.do}")
    return "\n".join(lines)


def run_check(device: int, *, fetch: bool = False) -> int:
    """Prints as it goes, as the camera and the models take a moment."""
    print("HoloControl looks whether everything is there. It keeps no picture and moves nothing.\n")
    everything: list[Finding] = []
    for look in (
        check_program, check_mac, check_folders, lambda: check_models(fetch), lambda: check_camera(device),
    ):
        found = look()
        everything += found
        print(render(found), flush=True)
    missing = sum(f.status == MISSING for f in everything)
    notes = sum(f.status == NOTE for f in everything)
    print()
    if missing:
        print(f"{missing} missing: this has to be put right first.")
        return 1
    print("Ready." if not notes else f"Ready, with {notes} notes.")
    print("Start with: uv run holocontrol --cursor-debug --two-hands")
    return 0


if __name__ == "__main__":
    sys.exit(run_check(config.CAMERA_DEVICE))
