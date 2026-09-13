"""Always-on-top status panel (macOS AppKit) -- T21.

Shows whether HoloControl currently controls the mouse. A camera that can
click needs a visible, unambiguous indicator that does not depend on the
preview window, which is why this exists separately from DebugView.

Windowing only: this file posts no events and requests no permission.  It
is the second file (after ``macos_cursor.py``) allowed to import a macOS
framework, and it imports AppKit lazily inside functions, in the same style.

There is no NSApplication run loop here: the caller drives ``update()`` once
per frame from its own loop.  Cocoa views repaint correctly from plain
attribute assignment as long as the assignment happens on the main thread
(true here -- update() is always called from the same thread that owns the
loop), so no ``performSelectorOnMainThread_`` marshalling is needed.  What
*is* needed is nudging the run loop to actually flush the drawing: creating
an ``NSPanel`` starts no run loop of its own, so ``NSApp.updateWindows()``
is called once per ``update()`` to make the pending redraw actually happen
before the next frame's camera work blocks the thread again.
"""

from __future__ import annotations

import contextlib

_STATE_COLORS = {
    # Mirrors DebugView._draw_control_banner's palette (RGB 0-255, this
    # module converts to NSColor's 0-1 float components).
    "ENGAGED": (60, 180, 60),
    "ENGAGING": (200, 160, 40),
    "DISENGAGING": (200, 120, 40),
    "DISENGAGED": (60, 60, 200),
}
_DEFAULT_COLOR = (90, 90, 90)

_PANEL_WIDTH = 220.0
_PANEL_HEIGHT = 70.0
_MARGIN = 16.0


def hud_frame_for_corner(
    corner: str, screen_width: float, screen_height: float,
    *, width: float = _PANEL_WIDTH, height: float = _PANEL_HEIGHT, margin: float = _MARGIN,
) -> tuple[float, float, float, float]:
    """Pure geometry: (x, y, width, height) in AppKit's bottom-left-origin
    screen space for one of the four corners. No AppKit import needed, so
    this is testable on a machine with no display.
    """
    if corner == "top-right":
        x, y = screen_width - width - margin, screen_height - height - margin
    elif corner == "top-left":
        x, y = margin, screen_height - height - margin
    elif corner == "bottom-right":
        x, y = screen_width - width - margin, margin
    elif corner == "bottom-left":
        x, y = margin, margin
    else:
        raise ValueError(f"unknown HUD corner: {corner!r}")
    return (x, y, width, height)


class MacOSHud:
    """A borderless, non-activating, click-through status panel.

    Every AppKit name is resolved lazily inside methods so importing this
    module never requires AppKit to be installed or a display to be
    attached -- only constructing an instance does.
    """

    def __init__(self, *, corner: str = "top-right") -> None:
        import AppKit

        self._corner = corner
        self._closed = False

        screen = AppKit.NSScreen.mainScreen()
        screen_frame = screen.frame() if screen is not None else AppKit.NSMakeRect(0, 0, 1440, 900)
        x, y, w, h = hud_frame_for_corner(
            corner, screen_frame.size.width, screen_frame.size.height
        )
        rect = AppKit.NSMakeRect(x, y, w, h)

        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect,
            AppKit.NSWindowStyleMaskBorderless,
            AppKit.NSBackingStoreBuffered,
            False,
        )
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        # NSNonactivatingPanelMask: never takes keyboard focus from the
        # application the user is actually working in.
        panel.setStyleMask_(panel.styleMask() | AppKit.NSNonactivatingPanelMask)
        # Never intercepts a click meant for the app underneath -- a HUD
        # that swallowed clicks would be a very confusing bug in a program
        # whose whole purpose is clicking.
        panel.setIgnoresMouseEvents_(True)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorStationary
        )

        content = AppKit.NSView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, w, h))
        content.setWantsLayer_(True)
        content.layer().setBackgroundColor_(AppKit.NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.92).CGColor())
        content.layer().setCornerRadius_(10.0)
        panel.setContentView_(content)

        state_label = AppKit.NSTextField.alloc().initWithFrame_(AppKit.NSMakeRect(10, 36, w - 20, 24))
        _configure_label(state_label, AppKit, bold=True, size=16)
        content.addSubview_(state_label)

        hint_label = AppKit.NSTextField.alloc().initWithFrame_(AppKit.NSMakeRect(10, 16, w - 20, 16))
        _configure_label(hint_label, AppKit, bold=False, size=11)
        content.addSubview_(hint_label)

        progress = AppKit.NSProgressIndicator.alloc().initWithFrame_(AppKit.NSMakeRect(10, 8, w - 20, 4))
        progress.setStyle_(AppKit.NSProgressIndicatorStyleBar)
        progress.setIndeterminate_(False)
        progress.setMinValue_(0.0)
        progress.setMaxValue_(1.0)
        content.addSubview_(progress)

        panel.orderFrontRegardless()

        self._panel = panel
        self._state_label = state_label
        self._hint_label = hint_label
        self._progress = progress

    def update(
        self,
        *,
        state: str,
        hint: str,
        progress: float,
        fps: float,
        control_hand: str | None,
        face_active: bool = False,
    ) -> None:
        if self._closed:
            return
        import AppKit

        color = _STATE_COLORS.get(state, _DEFAULT_COLOR)
        r, g, b = (c / 255.0 for c in color)
        self._state_label.setStringValue_(state)
        self._state_label.setTextColor_(AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(r, g, b, 1.0))

        hand_note = f"  ({control_hand})" if control_hand else ""
        face_note = "  FACE: ON" if face_active else ""
        self._hint_label.setStringValue_(f"{hint}{hand_note}  {fps:.0f} fps{face_note}")

        show_progress = 0.0 < progress < 1.0
        self._progress.setHidden_(not show_progress)
        if show_progress:
            self._progress.setDoubleValue_(max(0.0, min(1.0, progress)))

        # No NSApplication run loop is running here (the caller drives its
        # own camera loop), so a plain attribute/property update on the view
        # is not guaranteed to actually flush to the screen on its own.
        # updateWindows() is the documented, cheap way to force the pending
        # redraw once per call without spinning up a full run loop.
        AppKit.NSApp.updateWindows() if AppKit.NSApp is not None else None

    def close(self) -> None:
        """Safe to call more than once; never raises during teardown."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._panel.close()


def _configure_label(label, appkit, *, bold: bool, size: float) -> None:
    label.setBezeled_(False)
    label.setDrawsBackground_(False)
    label.setEditable_(False)
    label.setSelectable_(False)
    font = (
        appkit.NSFont.boldSystemFontOfSize_(size)
        if bold
        else appkit.NSFont.systemFontOfSize_(size)
    )
    label.setFont_(font)
    label.setTextColor_(appkit.NSColor.whiteColor())
