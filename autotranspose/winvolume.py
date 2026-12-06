"""Endpoint volume, and the volume keys redirected to the device you hear.

With a virtual cable as the default output device, every app feeds the cable
automatically -- which is what makes this usable for any source, not just one
app. The cost is that the keyboard's volume keys act on the default device, so
they change the *detector's input feed* instead of the loudness, and the
engine's level matching then fights the change. Fixing that properly means
taking the keys over: swallow them, and apply them to the output endpoint.

The hook is a plain Win32 low-level keyboard hook. It needs a running message
loop, which Qt already provides, and it is removed when the app stops, so the
keys behave normally again the moment autotranspose is not running.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import POINTER, cast, wintypes

# comtypes calls CoInitializeEx at import time and asks for an STA by default.
# `soundcard` may already have put this thread in the MTA, and the second call
# then fails with "Cannot change thread mode after it is set" -- which is what
# happens when the GUI is reached through the CLI, because cli.py imports
# devices (and so soundcard) first. Joining the MTA instead works from either
# import order. Must be set before comtypes is first imported, so it is checked.
if "comtypes" not in sys.modules:
    sys.coinit_flags = 0  # COINIT_MULTITHREADED

from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# Windows moves the volume by 2 percentage points per key press.
STEP = 0.02

VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
WH_KEYBOARD_LL = 13
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
HC_ACTION = 0


class EndpointVolume:
    """Volume control for one render endpoint, found by friendly name."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._vol = None
        for dev in AudioUtilities.GetAllDevices():
            if dev.FriendlyName == name and "Active" in str(dev.state):
                iface = dev._dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._vol = cast(iface, POINTER(IAudioEndpointVolume))
                break

    @property
    def ok(self) -> bool:
        return self._vol is not None

    def level(self) -> float:
        if self._vol is None:
            return 0.0
        return float(self._vol.GetMasterVolumeLevelScalar())

    def set_level(self, value: float) -> float:
        if self._vol is None:
            return 0.0
        value = max(0.0, min(1.0, value))
        self._vol.SetMasterVolumeLevelScalar(value, None)
        return value

    def nudge(self, steps: int) -> float:
        return self.set_level(self.level() + steps * STEP)

    def muted(self) -> bool:
        return bool(self._vol.GetMute()) if self._vol is not None else False

    def set_muted(self, muted: bool) -> None:
        if self._vol is not None:
            self._vol.SetMute(bool(muted), None)

    def toggle_mute(self) -> bool:
        new = not self.muted()
        self.set_muted(new)
        return new


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


_HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_long, ctypes.c_int, wintypes.WPARAM, ctypes.c_void_p
)


class VolumeKeyHook:
    """Swallows the three volume keys and reports them to a callback.

    `on_change(kind, value)` is called with ("level", 0.0-1.0) or
    ("mute", bool). Anything the callback raises is swallowed: an exception
    escaping a Win32 hook procedure would take the message loop with it.
    """

    def __init__(self, on_change=None) -> None:
        self.on_change = on_change
        self.target: EndpointVolume | None = None
        self._handle = None
        self._proc = _HOOKPROC(self._callback)
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def set_target(self, name: str | None) -> None:
        self.target = EndpointVolume(name) if name else None
        if self.target is not None and not self.target.ok:
            self.target = None

    def install(self) -> bool:
        if self._handle:
            return True
        self._user32.SetWindowsHookExW.restype = wintypes.HHOOK
        self._user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int,
            _HOOKPROC,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ]
        self._handle = self._user32.SetWindowsHookExW(
            WH_KEYBOARD_LL, self._proc, None, 0
        )
        return bool(self._handle)

    def remove(self) -> None:
        if self._handle:
            self._user32.UnhookWindowsHookEx(self._handle)
            self._handle = None

    def _callback(self, code, wparam, lparam):
        try:
            if code == HC_ACTION and wparam in (WM_KEYDOWN, WM_SYSKEYDOWN):
                kb = ctypes.cast(lparam, POINTER(_KBDLLHOOKSTRUCT)).contents
                vk = kb.vkCode
                if vk in (VK_VOLUME_UP, VK_VOLUME_DOWN, VK_VOLUME_MUTE):
                    if self.target is not None:
                        self._apply(vk)
                        return 1  # swallow it: the default device must not move
        except Exception:
            pass
        return self._user32.CallNextHookEx(None, code, wparam, lparam)

    def _apply(self, vk: int) -> None:
        try:
            if vk == VK_VOLUME_MUTE:
                muted = self.target.toggle_mute()
                if self.on_change:
                    self.on_change("mute", muted)
                return
            level = self.target.nudge(1 if vk == VK_VOLUME_UP else -1)
            if self.target.muted() and level > 0:
                self.target.set_muted(False)
            if self.on_change:
                self.on_change("level", level)
        except Exception:
            pass


__all__ = ["EndpointVolume", "VolumeKeyHook", "STEP"]
