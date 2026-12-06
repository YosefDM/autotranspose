"""Tray-icon GUI: a small pop-up panel over the same Engine the TUI drives.

The engine already publishes everything a view needs once per analysis cycle
(`Engine.status`), so this module only paints and polls -- it holds no audio
logic of its own. Keeping it that way is deliberate: the TUI and the GUI must
never disagree about what the engine is doing.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

# Import order matters and is measured, not alphabetical. `devices` pulls in
# soundcard, `winvolume` pulls in comtypes, and only one order works: soundcard
# initialises COM for itself and raises outright if comtypes got there first,
# while comtypes can be made to join the apartment soundcard established (see
# the coinit_flags note in winvolume). So soundcard first, always.
from . import autoroute, devices, winaudio
from .engine import Engine, EngineConfig
from .winvolume import VolumeKeyHook  # isort:skip  (must follow devices)

# ---------------------------------------------------------------- palette

BG = QColor("#121316")
BG_SETTINGS = QColor("#16181c")
BORDER = QColor("#2a2c31")
INK = QColor("#f5f6f7")
INK_DIM = QColor("#8a8f98")
INK_MID = QColor("#c9cdd3")
TRACK = QColor("#23252a")
GREEN = QColor("#3ecf8e")
AMBER = QColor("#e8b33e")
RED = QColor("#e8564a")
ACCENT = QColor("#6aa9ff")

STATUS_COLOUR = {
    "locked": GREEN,
    "listening": AMBER,
    "manual": ACCENT,
    "silent": INK_DIM,
    "starting": INK_DIM,
    "bypassed": INK_DIM,
}

RADIUS = 16
PANEL_W = 320

CONFIG_PATH = Path.home() / "AppData" / "Local" / "autotranspose" / "gui.json"


def _font(size: int, weight: QFont.Weight = QFont.Weight.Normal, spacing: float = 0.0) -> QFont:
    f = QFont("Segoe UI Variable Display")
    if not QFontMetrics(f).height():  # pragma: no cover - font fallback
        f = QFont("Segoe UI")
    f.setPixelSize(size)
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


# ---------------------------------------------------------------- settings file


@dataclass
class GuiSettings:
    capture: str | None = None
    output: str | None = None

    @classmethod
    def load(cls) -> "GuiSettings":
        try:
            raw = json.loads(CONFIG_PATH.read_text("utf-8"))
        except (OSError, ValueError):
            return cls()
        return cls(capture=raw.get("capture"), output=raw.get("output"))

    def save(self) -> None:
        try:
            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_PATH.write_text(
                json.dumps({"capture": self.capture, "output": self.output}, indent=2),
                "utf-8",
            )
        except OSError:
            pass  # a GUI that cannot save its window prefs must still run


VIRTUAL_HINTS = ("vb-audio", "cable", "virtual", "voicemeeter")


def _is_virtual(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in VIRTUAL_HINTS)


def pick_devices(
    settings: GuiSettings,
) -> tuple[devices.Device | None, devices.Device | None, str | None]:
    """Choose what to listen to and what to play to.

    The capture side wants the device every app will be feeding. With a virtual
    cable installed that is the cable, regardless of what the current default
    output happens to be -- picking "loopback of the default output" is wrong
    here, because this app makes the cable the default itself, and before it
    does so the default is still the speakers.

    The output side must never be the captured device (that howls) and should
    not be another virtual device, which nobody can hear.
    """
    sources = devices.list_capture_sources()
    outs = devices.list_outputs()
    if not sources:
        return None, None, "No capture device found."
    if not outs:
        return None, None, "No output device found."

    cap = None
    if settings.capture:
        cap = next((d for d in sources if d.name == settings.capture), None)
    if cap is None:
        loopbacks = [d for d in sources if d.is_loopback]
        cap = next((d for d in loopbacks if _is_virtual(d.name)), None)
        if cap is None:
            try:
                cap = devices.resolve_capture("default")
            except Exception:
                cap = loopbacks[0] if loopbacks else sources[0]

    out = None
    if settings.output:
        out = next((d for d in outs if d.name == settings.output), None)
    if out is None:
        audible = [d for d in outs if d.name != cap.name and not _is_virtual(d.name)]
        if not audible:
            audible = [d for d in outs if d.name != cap.name]
        try:
            current = devices.default_output().name
        except Exception:
            current = None
        out = next((d for d in audible if d.name == current), None) or (
            audible[0] if audible else None
        )

    if out is None:
        return cap, None, "Only one audio device: playing to it would feed back."
    if out.name == cap.name:
        return cap, out, "Capture and output are the same device - it will howl."
    return cap, out, None


# ---------------------------------------------------------------- widgets


class Meter(QWidget):
    """Input level, drawn as one rounded bar so it reads at a glance."""

    def __init__(self) -> None:
        super().__init__()
        self._db = -100.0
        self.setFixedHeight(6)

    def set_db(self, db: float) -> None:
        if abs(db - self._db) > 0.2:
            self._db = db
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TRACK)
        p.drawRoundedRect(r, 3, 3)

        frac = max(0.0, min(1.0, (self._db + 60.0) / 60.0))
        if frac <= 0.001:
            return
        fill = QRectF(r)
        fill.setWidth(r.width() * frac)
        grad = QLinearGradient(r.topLeft(), r.topRight())
        grad.setColorAt(0.0, GREEN)
        grad.setColorAt(0.78, GREEN)
        grad.setColorAt(0.92, AMBER)
        grad.setColorAt(1.0, RED)
        p.setBrush(grad)
        p.drawRoundedRect(fill, 3, 3)


class Dot(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._colour = INK_DIM
        self.setFixedSize(8, 8)

    def set_colour(self, colour: QColor) -> None:
        if colour != self._colour:
            self._colour = colour
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._colour)
        p.drawEllipse(self.rect())


class Pill(QPushButton):
    """Small flat toggle: auto / manual."""

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setFont(_font(11, QFont.Weight.DemiBold, 0.4))
        self.setFixedHeight(22)
        self._on = True
        self._restyle()

    def set_on(self, on: bool) -> None:
        if on != self._on:
            self._on = on
            self._restyle()

    def _restyle(self) -> None:
        if self._on:
            fg, bg, bd = "#121316", "#6aa9ff", "#6aa9ff"
        else:
            fg, bg, bd = "#8a8f98", "transparent", "#2a2c31"
        self.setStyleSheet(
            "QPushButton{color:%s;background:%s;border:1px solid %s;"
            "border-radius:11px;padding:0 10px;}"
            "QPushButton:hover{border-color:#3d4047;}" % (fg, bg, bd)
        )


class IconButton(QPushButton):
    def __init__(self, glyph: str, tip: str) -> None:
        super().__init__(glyph)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self.setToolTip(tip)
        self.setFixedSize(24, 24)
        self.setFont(_font(13))
        self.setStyleSheet(
            "QPushButton{color:#8a8f98;background:transparent;border:none;}"
            "QPushButton:hover{color:#f5f6f7;}"
        )


class Card(QWidget):
    """Rounded translucent background with a hairline border."""

    def __init__(self, colour: QColor = BG) -> None:
        super().__init__()
        self._colour = colour

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, RADIUS, RADIUS)
        p.fillPath(path, self._colour)
        p.setPen(QPen(BORDER, 1))
        p.drawPath(path)


# ---------------------------------------------------------------- panel


class Panel(Card):
    """The pop-up itself: frameless, shadowed, dismissed when it loses focus."""

    closed = Signal()

    def __init__(self, app: "TrayApp") -> None:
        super().__init__(BG)
        self.app = app
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedWidth(PANEL_W)

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(34)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 190))
        self.setGraphicsEffect(shadow)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 16)
        root.setSpacing(0)

        # --- title row
        top = QHBoxLayout()
        top.setSpacing(4)
        title = QLabel("autotranspose")
        title.setFont(_font(11, QFont.Weight.DemiBold, 0.6))
        title.setStyleSheet("color:#8a8f98;")
        top.addWidget(title)
        top.addStretch(1)
        self.gear = IconButton("⚙", "Devices")
        self.gear.clicked.connect(self.app.toggle_settings)
        top.addWidget(self.gear)
        close = IconButton("✕", "Hide")
        close.clicked.connect(self.hide)
        top.addWidget(close)
        root.addLayout(top)
        root.addSpacing(14)

        # --- the number
        self.shift = QLabel("0")
        self.shift.setFont(_font(46, QFont.Weight.DemiBold))
        self.shift.setStyleSheet("color:#f5f6f7;")
        self.shift.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self.shift)

        self.shift_sub = QLabel("no shift")
        self.shift_sub.setFont(_font(11, QFont.Weight.Normal, 0.8))
        self.shift_sub.setStyleSheet("color:#8a8f98;")
        self.shift_sub.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self.shift_sub)
        root.addSpacing(14)

        # --- nudge row
        nudge = QHBoxLayout()
        nudge.setSpacing(8)
        nudge.addStretch(1)
        down = IconButton("−", "Shift down one semitone")
        down.clicked.connect(lambda: self.app.nudge(-1))
        nudge.addWidget(down)
        self.auto_pill = Pill("AUTO")
        self.auto_pill.clicked.connect(self.app.toggle_auto)
        nudge.addWidget(self.auto_pill)
        up = IconButton("+", "Shift up one semitone")
        up.clicked.connect(lambda: self.app.nudge(1))
        nudge.addWidget(up)
        nudge.addStretch(1)
        root.addLayout(nudge)
        root.addSpacing(16)

        # --- key line
        self.keyline = QLabel("waiting for audio")
        self.keyline.setFont(_font(13))
        self.keyline.setStyleSheet("color:#c9cdd3;")
        self.keyline.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self.keyline)

        self.coverage = QLabel("")
        self.coverage.setFont(_font(11))
        self.coverage.setStyleSheet("color:#8a8f98;")
        self.coverage.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self.coverage)
        root.addSpacing(16)

        # --- meter
        self.meter = Meter()
        root.addWidget(self.meter)
        root.addSpacing(12)

        # --- status row
        bottom = QHBoxLayout()
        bottom.setSpacing(7)
        self.dot = Dot()
        bottom.addWidget(self.dot)
        self.status = QLabel("starting")
        self.status.setFont(_font(11, QFont.Weight.Normal, 0.3))
        self.status.setStyleSheet("color:#8a8f98;")
        bottom.addWidget(self.status)
        bottom.addStretch(1)
        self.volume = QLabel("")
        self.volume.setFont(_font(11, QFont.Weight.Normal, 0.3))
        self.volume.setStyleSheet("color:#6d727a;")
        bottom.addWidget(self.volume)
        self.power = IconButton("⏻", "Stop")
        self.power.clicked.connect(self.app.toggle_running)
        bottom.addWidget(self.power)
        root.addLayout(bottom)

        # --- settings (hidden until the gear is clicked)
        self.settings_box = QWidget()
        sv = QVBoxLayout(self.settings_box)
        sv.setContentsMargins(0, 14, 0, 0)
        sv.setSpacing(6)
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet("background:#2a2c31;")
        sv.addWidget(line)
        sv.addSpacing(8)
        for label, attr in (("LISTEN TO", "capture_box"), ("PLAY TO", "output_box")):
            cap = QLabel(label)
            cap.setFont(_font(9, QFont.Weight.DemiBold, 0.8))
            cap.setStyleSheet("color:#6d727a;")
            sv.addWidget(cap)
            box = QComboBox()
            box.setFont(_font(11))
            box.setCursor(Qt.CursorShape.PointingHandCursor)
            box.setStyleSheet(
                "QComboBox{color:#c9cdd3;background:#1c1e23;border:1px solid #2a2c31;"
                "border-radius:7px;padding:5px 8px;}"
                "QComboBox:hover{border-color:#3d4047;}"
                "QComboBox::drop-down{border:none;width:16px;}"
                "QComboBox QAbstractItemView{color:#c9cdd3;background:#1c1e23;"
                "border:1px solid #2a2c31;selection-background-color:#2a2c31;"
                "outline:none;}"
            )
            setattr(self, attr, box)
            sv.addWidget(box)
            sv.addSpacing(4)
        self.apply_btn = QPushButton("Apply and restart")
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.setFont(_font(11, QFont.Weight.DemiBold))
        self.apply_btn.setFixedHeight(28)
        self.apply_btn.setStyleSheet(
            "QPushButton{color:#121316;background:#6aa9ff;border:none;border-radius:8px;}"
            "QPushButton:hover{background:#7eb5ff;}"
        )
        self.apply_btn.clicked.connect(self.app.apply_devices)
        sv.addSpacing(4)
        sv.addWidget(self.apply_btn)
        self.settings_box.setVisible(False)
        root.addWidget(self.settings_box)

        self.warning = QLabel("")
        self.warning.setFont(_font(10))
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color:#e8b33e;")
        self.warning.setVisible(False)
        root.addSpacing(8)
        root.addWidget(self.warning)

    # -- placement and dismissal

    def pop_up_near_tray(self) -> None:
        screen = QGuiApplication.screenAt(QGuiApplication.primaryScreen().availableGeometry().center())
        screen = screen or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        self.adjustSize()
        x = area.right() - self.width() - 12
        y = area.bottom() - self.height() - 12
        self.move(QPoint(int(x), int(y)))
        self.show()
        self.raise_()
        self.activateWindow()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().focusOutEvent(event)
        if not self.settings_box.isVisible():
            self.hide()


# ---------------------------------------------------------------- tray app


def tray_pixmap(shift: int, colour: QColor, running: bool) -> QPixmap:
    """Icon that states the shift, so the tray alone answers 'what key?'."""
    size = 32
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1c1e23") if running else QColor("#15161a"))
    p.drawRoundedRect(QRectF(0.5, 0.5, size - 1, size - 1), 8, 8)
    p.setPen(QPen(colour, 1.4))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(QRectF(0.5, 0.5, size - 1, size - 1), 8, 8)
    text = "--" if not running else ("0" if shift == 0 else f"{shift:+d}")
    f = _font(16 if len(text) < 3 else 13, QFont.Weight.DemiBold)
    p.setFont(f)
    p.setPen(QPen(colour))
    p.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    return pm


class TrayApp:
    def __init__(self) -> None:
        self.settings = GuiSettings.load()
        self.engine: Engine | None = None
        self.capture: devices.Device | None = None
        self.output: devices.Device | None = None
        self.warning: str | None = None
        self._last_icon_key: tuple | None = None
        # Taking the cable as the default output is what makes this work for any
        # source rather than one app at a time; the volume keys are redirected so
        # they still change what you hear instead of the detector's input feed.
        self._prev_default: str | None = None
        self._prev_default_name: str | None = None
        self._claimed = False
        self._atexit = None
        self.keys = VolumeKeyHook(self._volume_changed)
        self._volume_text = ""

        self.panel = Panel(self)
        self.tray = QSystemTrayIcon()
        self.tray.setIcon(QIcon(tray_pixmap(0, INK_DIM, False)))
        self.tray.setToolTip("autotranspose")
        self.tray.activated.connect(self._tray_clicked)

        menu = QMenu()
        menu.setStyleSheet(
            "QMenu{color:#c9cdd3;background:#1c1e23;border:1px solid #2a2c31;padding:4px;}"
            "QMenu::item{padding:5px 18px;border-radius:5px;}"
            "QMenu::item:selected{background:#2a2c31;}"
        )
        menu.addAction("Show panel", self.show_panel)
        self.run_action = menu.addAction("Stop", self.toggle_running)
        menu.addSeparator()
        menu.addAction("Quit", self.quit)
        self.tray.setContextMenu(menu)
        self.tray.show()

        # A previous instance that was killed outright may have left the
        # default output on the cable; undo that before choosing devices.
        try:
            autoroute.restore_pending()
        except Exception:
            pass

        self.fill_device_boxes()
        self.start_engine()

        self.timer = QTimer()
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)

    # -- engine lifecycle

    def start_engine(self) -> None:
        self.capture, self.output, self.warning = pick_devices(self.settings)
        if self.capture is None or self.output is None:
            self.show_panel()
            return
        cfg = EngineConfig(
            # The values tonight's diagnostics asked for: the shifter clipped at
            # unity gain, GC pauses stalled the audio thread, and a 12-block ring
            # left playback starved when capture jittered.
            output_gain=0.8,
            gc_freeze=True,
            ring_blocks=24,
        )
        self._claim_default_output()
        try:
            self.engine = Engine(self.capture, self.output, cfg)
            self.engine.start()
            self.keys.set_target(self.output.name)
            if not self.keys.install():
                self.warning = "Could not take over the volume keys."
            else:
                self._volume_text = "vol %.0f%%" % (
                    (self.keys.target.level() * 100) if self.keys.target else 0
                )
        except Exception as exc:  # a dead device must not kill the tray
            self.engine = None
            self.keys.remove()
            self._restore_system()
            self.warning = str(exc)
            self.show_panel()

    def _claim_default_output(self) -> None:
        """Make the captured device the default output, recoverably.

        Routing every app through the cable is the whole point -- it is what
        makes this work for a browser, 24Six, anything, instead of one app you
        have to configure by hand. But it changes a real system setting, so the
        undo goes on disk as well as in memory: `atexit` does not run when a
        process is killed outright, and leaving someone's default output on a
        silent virtual cable is the worst failure this program can have.
        """
        if self.capture is None or not self.capture.is_loopback:
            return
        try:
            current = devices.default_output()
            if current.name == self.capture.name:
                self._claimed = True  # already routed; we still own the restore
                self._prev_default = None
                self._prev_default_name = None
            else:
                self._prev_default = current.id
                self._prev_default_name = current.name
                autoroute.save_pending_restore(
                    {
                        "pid": os.getpid(),
                        "unmute_id": None,
                        "unmute_name": None,
                        "default_id": current.id,
                        "default_name": current.name,
                    }
                )
                winaudio.set_default_output(self.capture.id)
                self._claimed = True
            if self._atexit is None:
                self._atexit = atexit.register(self._restore_system)
        except Exception as exc:
            self.warning = f"Could not set the default output: {exc}"

    def _restore_system(self) -> None:
        """Put the audio settings back the way a normal machine looks.

        Restores the remembered default where there is one. Where there is not
        -- the cable was already the default when we started, e.g. straight
        after installing it -- "back to normal" still has to mean a device the
        user can actually hear, so fall back to the output device.
        """
        if not self._claimed:
            return
        self._claimed = False
        try:
            if self._prev_default:
                winaudio.set_default_output(self._prev_default)
            else:
                current = devices.default_output()
                if _is_virtual(current.name) and self.output is not None:
                    winaudio.set_default_output(self.output.id)
        except Exception:
            pass
        self._prev_default = None
        self._prev_default_name = None
        autoroute.clear_pending_restore()
        if self._atexit is not None:
            atexit.unregister(self._restore_system)
            self._atexit = None

    def _volume_changed(self, kind: str, value) -> None:
        if kind == "mute":
            self._volume_text = "muted" if value else ""
        else:
            self._volume_text = f"vol {value * 100:.0f}%"

    def stop_engine(self) -> None:
        self.keys.remove()
        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
            self.engine = None
        self._restore_system()
        self._volume_text = ""

    def toggle_running(self) -> None:
        if self.engine is not None:
            self.stop_engine()
        else:
            self.warning = None
            self.start_engine()
        self.refresh()

    def apply_devices(self) -> None:
        cap = self.panel.capture_box.currentData()
        out = self.panel.output_box.currentData()
        self.settings.capture = cap
        self.settings.output = out
        self.settings.save()
        self.stop_engine()
        self.warning = None
        self.start_engine()
        self.refresh()

    def quit(self) -> None:
        self.stop_engine()
        self.tray.hide()
        QApplication.quit()

    # -- shift controls

    def nudge(self, delta: int) -> None:
        if self.engine is not None:
            self.engine.nudge(delta)
            self.refresh()

    def toggle_auto(self) -> None:
        if self.engine is not None:
            self.engine.toggle_auto()
            self.refresh()

    # -- view

    def fill_device_boxes(self) -> None:
        try:
            sources = devices.list_capture_sources()
            outs = devices.list_outputs()
        except Exception:
            return
        for box, items, chosen in (
            (self.panel.capture_box, sources, self.settings.capture),
            (self.panel.output_box, outs, self.settings.output),
        ):
            box.clear()
            for d in items:
                box.addItem(d.name, d.name)
            if chosen:
                idx = box.findData(chosen)
                if idx >= 0:
                    box.setCurrentIndex(idx)

    def toggle_settings(self) -> None:
        box = self.panel.settings_box
        box.setVisible(not box.isVisible())
        if box.isVisible():
            self.fill_device_boxes()
        self.panel.adjustSize()
        self.panel.pop_up_near_tray()

    def show_panel(self) -> None:
        self.panel.pop_up_near_tray()

    def _tray_clicked(self, reason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self.panel.isVisible():
                self.panel.hide()
            else:
                self.show_panel()

    def refresh(self) -> None:
        p = self.panel
        running = self.engine is not None
        self.run_action.setText("Stop" if running else "Start")
        p.power.setToolTip("Stop" if running else "Start")

        if not running:
            p.shift.setText("--")
            p.shift_sub.setText("stopped")
            p.keyline.setText("not listening")
            p.coverage.setText("")
            p.meter.set_db(-100.0)
            p.dot.set_colour(INK_DIM)
            p.status.setText("stopped")
            p.auto_pill.set_on(False)
            p.volume.setText("")
            self._set_warning(self.warning)
            self._set_icon(0, INK_DIM, False)
            return

        st = self.engine.status
        d = st.decision
        shift = st.applied_shift

        p.shift.setText("0" if shift == 0 else f"{shift:+d}")
        if shift == 0:
            p.shift_sub.setText("no shift")
        else:
            p.shift_sub.setText(
                "semitone%s %s" % ("" if abs(shift) == 1 else "s", "up" if shift > 0 else "down")
            )

        if d.key_name and d.key_name != "--":
            target = "C major / A minor"
            p.keyline.setText(f"{d.key_name}  →  {target}" if shift else f"{d.key_name}")
        else:
            p.keyline.setText("waiting for audio" if d.status in ("starting", "silent") else "listening")

        if d.white_now > 0:
            gain = d.white_best - d.white_now
            extra = f"   best +{gain * 100:.0f}" if gain > 0.005 else ""
            p.coverage.setText(f"{d.white_now * 100:.0f}% on white keys{extra}")
        else:
            p.coverage.setText("")

        p.meter.set_db(st.input_dbfs)
        colour = STATUS_COLOUR.get(d.status, INK_DIM)
        p.dot.set_colour(colour)
        label = "manual" if d.manual else d.status
        if d.status == "listening" and d.heard_seconds:
            label = f"listening  {d.heard_seconds:.0f}s"
        elif d.status == "locked" and d.changes:
            label = f"locked  {d.changes} change{'s' if d.changes != 1 else ''}"
        p.status.setText(label)
        p.auto_pill.set_on(not d.manual)
        p.volume.setText(self._volume_text)

        self._set_warning(st.error or self.warning)
        self._set_icon(shift, colour, True)
        self.tray.setToolTip(
            f"autotranspose  -  {d.status}  -  shift {shift:+d}" if running else "autotranspose"
        )

    def _set_warning(self, text: str | None) -> None:
        self.panel.warning.setVisible(bool(text))
        self.panel.warning.setText(text or "")
        if text:
            self.panel.adjustSize()

    def _set_icon(self, shift: int, colour: QColor, running: bool) -> None:
        key = (shift, colour.name(), running)
        if key != self._last_icon_key:
            self._last_icon_key = key
            self.tray.setIcon(QIcon(tray_pixmap(shift, colour, running)))


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv or sys.argv)
    app.setQuitOnLastWindowClosed(False)
    if not QSystemTrayIcon.isSystemTrayAvailable():
        print("No system tray on this desktop.", file=sys.stderr)
        return 2
    tray = TrayApp()
    tray.show_panel()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
