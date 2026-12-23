"""Renderer seam (T21): the frame loop draws through one of two adapters.

This module deliberately imports NOTHING from OpenCV or the debug view: it
is the one thing headless mode can import safely.  ``select_renderer``
still reaches for ``holocontrol.vision.debug_view`` (and, through it, cv2)
when a window is actually wanted, but that import happens only on the
non-headless branch, so choosing headless never touches OpenCV's window
machinery.

Every renderer exposes the same five-method surface used by ``app/loop.py``:
``draw`` (returns the annotated frame, or ``None`` when there is nothing to
show), ``show`` (present it), ``notice`` (write over the last picture when no
new one comes), ``poll_key`` (read a key, -1 if none), and
``close`` (release any window resources; safe to call more than once).
"""

from __future__ import annotations

from typing import Any, Protocol


class Renderer(Protocol):
    def draw(self, *args: Any, **kwargs: Any) -> Any: ...
    def show(self, frame: Any) -> None: ...
    def notice(self, text: str) -> None: ...
    def poll_key(self) -> int: ...
    def close(self) -> None: ...


class NullRenderer:
    """Renders nothing.  Used in headless mode so the loop has no branches."""

    def draw(self, *args: Any, **kwargs: Any) -> None:
        return None

    def show(self, frame: Any) -> None:
        pass

    def notice(self, text: str) -> None:
        pass

    def poll_key(self) -> int:
        return -1

    def close(self) -> None:
        pass


def select_renderer(*, headless: bool, profile: Any = None, holo_desk: Any = None, desk_files: Any = None) -> Renderer:
    """Pick the renderer for this run.

    ``headless=True`` never imports ``holocontrol.vision.debug_view`` (and
    so never imports cv2 for window purposes); the camera/video backend and
    the control-server preview encoder still import cv2 on their own for
    their own, window-independent reasons -- this seam only covers the
    debug window. ``holo_desk``: draw that instead of the debug view, with
    ``desk_files`` for the owner's notes and pictures.
    """
    if headless:
        return NullRenderer()
    if holo_desk is not None:
        from holocontrol.vision.holo_view import HoloRenderer

        return HoloRenderer(holo_desk, desk_files)
    from holocontrol.vision.debug_view import CvRenderer

    return CvRenderer(profile=profile)
