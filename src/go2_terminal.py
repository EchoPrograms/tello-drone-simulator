"""Qt terminal emulator and a private SSH PTY. No external terminal window."""

import fcntl
import os
import pty
import signal
import struct
import subprocess
import termios
from collections import deque
from itertools import groupby

import pyte
from PySide6 import QtCore as Q
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from lab_style import mono
from tello_paths import RUNS

Qt = Q.Qt
COLORS = dict(
    zip(
        "black red green brown blue magenta cyan white brightblack brightred brightgreen "
        "brightbrown brightblue brightmagenta brightcyan brightwhite".split(),
        "#252a30 #f18b81 #96ca8c #deb86c #83b4ea #dca4d6 #86ced1 #d8dce0 "
        "#959fa8 #ffa897 #b9e4a6 #ffdd85 #a6cbff #efb9ed #a0eff0 #ffffff".split(),
    )
)
SPECIAL = {
    Qt.Key_Return: b"\r",
    Qt.Key_Enter: b"\r",
    Qt.Key_Backspace: b"\x7f",
    Qt.Key_Escape: b"\x1b",
    Qt.Key_Tab: b"\t",
    Qt.Key_Backtab: b"\x1b[Z",
    Qt.Key_Insert: b"\x1b[2~",
    Qt.Key_Delete: b"\x1b[3~",
    Qt.Key_PageUp: b"\x1b[5~",
    Qt.Key_PageDown: b"\x1b[6~",
}
ARROWS = {
    Qt.Key_Up: "A",
    Qt.Key_Down: "B",
    Qt.Key_Right: "C",
    Qt.Key_Left: "D",
    Qt.Key_Home: "H",
    Qt.Key_End: "F",
}


class Screen(pyte.Screen):
    def __init__(self, cols, rows, send):
        self.history = deque(maxlen=3000)
        self.saved = None
        self.send = send
        super().__init__(cols, rows)

    def resize(self, lines=None, columns=None):
        rows = lines or self.lines
        # Drop unused space below the prompt first. Move only displaced
        # lines into scrollback and never let old rows reappear on growth.
        if rows < self.lines:
            shift = max(0, self.cursor.y + 1 - rows)
            if self.saved is None:
                self.history.extend(self.buffer[i] for i in range(shift))
            retained = [self.buffer[i + shift] for i in range(rows)]
            self.buffer.clear()
            self.buffer.update(enumerate(retained))
            self.cursor.y -= shift
            self.lines = rows
            self.set_margins()
        super().resize(rows, columns)
        self.ensure_hbounds()
        self.ensure_vbounds()

    def write_process_input(self, data):
        self.send(data.encode())

    def index(self):
        if self.saved is None and self.cursor.y == self.lines - 1 and not self.margins:
            self.history.append(self.buffer[0])
        super().index()

    def set_mode(self, *modes, **kw):
        if kw.get("private") and 1049 in modes and self.saved is None:
            self.saved = self.buffer, self.cursor, self.history
            self.buffer = pyte.Screen(self.columns, self.lines).buffer
            self.history = deque()
            self.cursor = pyte.screens.Cursor()
        super().set_mode(*modes, **kw)

    def reset_mode(self, *modes, **kw):
        if kw.get("private") and 1049 in modes and self.saved is not None:
            self.buffer, self.cursor, self.history = self.saved
            self.saved = None
            self.ensure_hbounds()
            self.ensure_vbounds()
        super().reset_mode(*modes, **kw)


class Terminal(W.QAbstractScrollArea):
    status = Q.Signal(str)

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Interactive Ubuntu shell on simulated Go2")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setFrameShape(W.QFrame.NoFrame)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.face = mono()
        self.face.setPixelSize(14)
        fm = G.QFontMetrics(self.face)
        self.dx, self.dy, self.baseline = (
            fm.horizontalAdvance("M"),
            fm.height() + 2,
            fm.ascent(),
        )
        self.fd = self.proc = self.selection = None
        self.pending = bytearray()
        self.screen = Screen(80, 18, self.send)
        self.timer = Q.QTimer(self)
        self.timer.timeout.connect(self.pump)
        self.message = "Start the Ubuntu host from Go2 to open a shell."

    def size_grid(self):
        w, h = self.viewport().width(), self.viewport().height()
        if not self.isVisible():
            return 80, 10
        return max(8, (w - 12) // self.dx), max(2, (h - 6) // self.dy)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "screen"):
            return
        cols, rows = self.size_grid()
        if (cols, rows) != (self.screen.columns, self.screen.lines):
            self.screen.resize(rows, cols)
            self.verticalScrollBar().setRange(0, len(self.screen.history))
            self.verticalScrollBar().setValue(len(self.screen.history))
            self.selection = None
            if self.fd is not None:
                self.winsize()
                if self.proc.poll() is None:
                    self.proc.send_signal(signal.SIGWINCH)

    def winsize(self):
        fcntl.ioctl(
            self.fd,
            termios.TIOCSWINSZ,
            struct.pack("HHHH", self.screen.lines, self.screen.columns, 0, 0),
        )

    def login(self):
        if self.proc is not None:
            return
        self.screen = Screen(*self.size_grid(), self.send)
        self.stream = pyte.ByteStream(self.screen)
        self.selection = None
        self.verticalScrollBar().setRange(0, 0)
        self.message = "Connecting to unitree@go2…"
        self.status.emit("Connecting")
        self.fd, slave = pty.openpty()
        try:
            self.winsize()
            self.proc = subprocess.Popen(
                [
                    "ssh",
                    "-tt",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "EscapeChar=none",
                    "-F",
                    str(RUNS / "robot/config"),
                    "go2",
                    "exec bash -l",
                ],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
                env=dict(os.environ, TERM="xterm-256color"),
            )
        except OSError as exc:
            self.disconnect(str(exc))
            return
        finally:
            os.close(slave)
        os.set_blocking(self.fd, False)
        self.timer.start(16)
        self.viewport().update()

    def disconnect(self, message="Disconnected"):
        self.timer.stop()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None
        self.pending.clear()
        self.status.emit(message)
        self.message = (
            "" if self.screen.buffer else message + " · Open Go2 to start the host."
        )
        self.viewport().update()

    def pump(self):
        # Bound the per-tick parsing cost. The PTY provides backpressure.
        try:
            if self.pending:
                try:
                    n = os.write(self.fd, self.pending)
                    del self.pending[:n]
                except BlockingIOError:
                    pass  # Drain echoed output so a large paste cannot deadlock.
            chunk = os.read(self.fd, 4096)
        except BlockingIOError:
            return
        except OSError:
            chunk = b""
        if not chunk:
            self.disconnect("SSH session closed")
            return
        if self.message:
            self.message = ""
            if self.proc.poll() is None:
                self.status.emit("unitree@go2")
        self.stream.feed(chunk)
        bar = self.verticalScrollBar()
        follow = bar.value() == bar.maximum()
        bar.setRange(0, len(self.screen.history))
        bar.setPageStep(self.screen.lines)
        if follow:
            bar.setValue(bar.maximum())
        self.viewport().update()

    def send(self, data):
        if self.proc is not None:
            self.pending.extend(data)

    def event(self, event):
        if event.type() == Q.QEvent.ShortcutOverride:
            event.accept()
            return True
        if event.type() == Q.QEvent.KeyPress:
            self.keyPressEvent(event)
            return True
        return super().event(event)

    def keyPressEvent(self, e):
        key, mods = e.key(), e.modifiers()
        ctrl = mods & Qt.ControlModifier
        shift = mods & Qt.ShiftModifier
        if ctrl and shift and key == Qt.Key_C:
            self.copy()
            return
        if ctrl and shift and key == Qt.Key_V:
            self.paste()
            return
        if shift and key in (Qt.Key_PageUp, Qt.Key_PageDown):
            bar = self.verticalScrollBar()
            bar.setValue(
                bar.value() + self.screen.lines * (-1 if key == Qt.Key_PageUp else 1)
            )
            return
        if key in ARROWS:
            prefix = "O" if (1 << 5) in self.screen.mode else "["
            if ctrl:
                prefix = "[1;5"
            data = ("\x1b" + prefix + ARROWS[key]).encode()
        elif ctrl and 64 <= key <= 95:
            data = bytes([key - 64])
        elif Qt.Key_F1 <= key <= Qt.Key_F12:
            i = key - Qt.Key_F1
            data = (
                b"\x1bO" + bytes([80 + i])
                if i < 4
                else f"\x1b[{(15, 17, 18, 19, 20, 21, 23, 24)[i - 4]}~".encode()
            )
        else:
            data = SPECIAL.get(key, e.text().encode())
        if data:
            self.selection = None
            self.verticalScrollBar().setValue(len(self.screen.history))
            self.send((b"\x1b" if mods & Qt.AltModifier else b"") + data)

    def paste(self):
        text = W.QApplication.clipboard().text().replace("\x1b", "")
        if (2004 << 5) in self.screen.mode:
            text = "\x1b[200~" + text + "\x1b[201~"
        self.send(text.encode())

    def cell(self, event):
        p = event.position()
        return (
            self.verticalScrollBar().value() + max(0, int((p.y() - 3) // self.dy)),
            min(self.screen.columns, max(0, round((p.x() - 6) / self.dx))),
        )

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.selection = (self.cell(e), self.cell(e))
            self.viewport().update()

    def mouseMoveEvent(self, e):
        if self.selection and e.buttons() & Qt.LeftButton:
            self.selection = self.selection[0], self.cell(e)
            self.viewport().update()

    def line(self, row):
        n = len(self.screen.history)
        return self.screen.history[row] if row < n else self.screen.buffer[row - n]

    def copy(self):
        if self.selection:
            (a, x), (b, y) = sorted(self.selection)
            lines = []
            for row in range(a, b + 1):
                line = self.line(row)
                lines.append(
                    "".join(
                        line[i].data
                        for i in range(
                            x if row == a else 0, y if row == b else self.screen.columns
                        )
                    ).rstrip()
                )
            W.QApplication.clipboard().setText("\n".join(lines))

    def contextMenuEvent(self, event):
        menu = W.QMenu(self)
        menu.addAction("Copy   Ctrl+Shift+C", self.copy).setEnabled(
            bool(self.selection)
        )
        menu.addAction("Paste   Ctrl+Shift+V", self.paste).setEnabled(
            self.proc is not None
        )
        menu.exec(event.globalPos())

    def paintEvent(self, event):
        p = G.QPainter(self.viewport())
        p.setFont(self.face)
        background, foreground = "#15191d", "#e0e5e9"
        p.fillRect(self.viewport().rect(), G.QColor(background))
        p.setPen(G.QColor(foreground))
        if self.message:
            p.drawText(6, self.baseline + 3, self.message)
            return
        screen = self.screen
        top = self.verticalScrollBar().value()
        bounds = sorted(self.selection) if self.selection else None
        for n in range(screen.lines):
            row, y = top + n, 3 + n * self.dy
            line = self.line(row)

            def style(i, line=line, row=row):
                cell = line[i]
                selected = bounds and bounds[0] <= (row, i) < bounds[1]
                return (
                    cell.fg,
                    cell.bg,
                    cell.reverse,
                    cell.bold,
                    cell.underscore,
                    selected,
                )

            end = min(screen.columns, max(line, default=-1) + 1)
            for (fg, bg, rev, bold, under, selected), group in groupby(
                range(end), style
            ):
                ids = list(group)
                x = 6 + ids[0] * self.dx
                fg = foreground if fg == "default" else COLORS.get(fg, "#" + fg)
                bg = background if bg == "default" else COLORS.get(bg, "#" + bg)
                if rev:
                    fg, bg = bg, fg
                if selected:
                    fg, bg = "#ffffff", "#385c7c"
                if bg != background:
                    p.fillRect(x, y, len(ids) * self.dx, self.dy, G.QColor(bg))
                font = G.QFont(self.face)
                font.setBold(bold)
                font.setUnderline(under)
                p.setFont(font)
                p.setPen(G.QColor(fg))
                # Qt lays out strings with fractional advances. The PTY, caret
                # and selection use integer cells, so anchor each glyph to its
                # own column, including after wide characters or ANSI changes.
                for i in ids:
                    glyph = line[i].data
                    if glyph and (glyph != " " or under):
                        p.drawText(6 + i * self.dx, y + self.baseline, glyph)
        cursor = screen.cursor
        row = cursor.y + len(screen.history) - top
        if self.proc and not cursor.hidden and row < screen.lines:
            p.fillRect(
                6 + cursor.x * self.dx,
                3 + row * self.dy,
                2,
                self.dy,
                G.QColor(foreground),
            )
