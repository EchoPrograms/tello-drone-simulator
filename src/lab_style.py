"""Shared workstation palette, control sizes and data tables."""

from pathlib import Path

from PySide6 import QtWidgets as W, QtCore as Q, QtGui as G

DARK = dict(
    base="#1b1e21",
    panel="#23272b",
    field="#171a1d",
    line="#3b4147",
    text="#e2e6e9",
    dim="#b4bec6",
    selected="#345673",
    focus="#82b8df",
    surface="#30353a",
    inactive="#929ca5",
    warning="#ffcb73",
    error="#ff998f",
    hover="#353c42",
)
LIGHT = dict(
    base="#e7eaed",
    panel="#f5f6f7",
    field="#ffffff",
    line="#b9c2ca",
    text="#1d252e",
    dim="#415463",
    selected="#335f82",
    focus="#11609c",
    surface="#e9edf0",
    inactive="#646f79",
    warning="#8a4600",
    error="#a0251c",
    hover="#dce5eb",
)
SPACE = 4
RADIUS = 2


def theme(light):
    t = LIGHT if light else DARK
    Q.QDir.setSearchPaths("labicons", [str(Path(__file__).resolve().parent)])
    app = W.QApplication.instance()
    palette = app.style().standardPalette()
    for role, key in (
        ("Window", "panel"),
        ("Button", "panel"),
        ("Base", "field"),
        ("AlternateBase", "base"),
        ("Text", "text"),
        ("WindowText", "text"),
        ("ButtonText", "text"),
        ("Highlight", "selected"),
    ):
        palette.setColor(getattr(G.QPalette, role), G.QColor(t[key]))
    palette.setColor(G.QPalette.HighlightedText, G.QColor("white"))
    app.setPalette(palette)
    css = """
    QWidget {background:$panel;color:$text;font-size:13px;}
    QToolTip {background:$field;color:$text;border:1px solid $line;padding:4px;}
    QPushButton,QComboBox,QLineEdit,QSpinBox,QKeySequenceEdit {padding:3px 7px; border:1px solid $line; border-radius:$radius; min-height:18px;}
    QPushButton {background:$surface;}
    QPushButton[tool="true"] {background:transparent;border-color:transparent;padding:3px 8px;}
    QFrame#toolDivider {background:$line; border:0;}
    QWidget#toolRow {background:$panel;}
    QLineEdit,QComboBox,QSpinBox {background:$field; selection-background-color:$selected;selection-color:white;}
    QComboBox {padding-right:18px;}
    QPushButton:enabled:hover,QComboBox:enabled:hover,QListWidget::item:hover {background:$hover;}
    QPushButton[tool="true"]:enabled:hover {background:$hover;}
    QPushButton[tool="true"]:enabled:pressed {background:$selected;color:white;}
    QPushButton:checked,QPushButton:enabled:pressed,QListWidget::item:selected,QMenu::item:selected {background:$selected;color:white;}
    QPushButton:checked:hover {background:$selected;color:white;border-color:$focus;}
    QPushButton:checked {border-bottom:2px solid $focus;padding-bottom:2px;}
    QWidget:disabled {color:$inactive;}
    QPushButton:disabled,QComboBox:disabled {color:$inactive;}
    QPushButton:disabled:checked {background:$surface;border-color:$line;}
    QPushButton:focus,QComboBox:focus,QLineEdit:focus,QListWidget:focus,QTreeWidget:focus,QSpinBox:focus,QTabBar:focus,QTableWidget:focus,QCheckBox:focus {border:1px solid $focus;}
    QTabBar::tab {padding:5px 12px;color:$dim;border-bottom:2px solid transparent;}
    QTabBar::tab:selected {background:$field;color:$text;border-bottom:2px solid $focus;}
    QTabWidget::pane {border:0;}
    QListWidget,QTableWidget,QTreeWidget,QPlainTextEdit {background:$field;border:0;selection-background-color:$selected;selection-color:white;alternate-background-color:$base;}
    QListWidget,QTableWidget,QTreeWidget {border:1px solid transparent;}
    QHeaderView::section {background:$base;color:$dim;border:0;padding:3px 6px;border-right:1px solid $line;}
    QListWidget::item {padding:5px 6px;}
    QLabel#heading {max-height:20px;font-weight:600;padding:2px 0;}
    QLabel#muted {color:$dim;}
    QLabel#critical {color:$error;}
    QMenuBar {border-bottom:1px solid $line;}
    QMenuBar::item {padding:4px 8px;}
    QMenuBar::item:selected {background:$hover;}
    QMenu {border:1px solid $line;}
    QMenu::item {padding:5px 20px;}
    QSplitter::handle {background:$line;}
    QSplitter::handle:hover {background:$focus;}
    QTreeWidget::item {padding:3px 5px;}
    QTreeWidget::item:!selected:hover {background:$hover;}
    QTreeWidget::item:selected {background:$selected;color:white;}
    QCheckBox {spacing:6px; border:1px solid transparent; padding:2px;}
    QCheckBox::indicator {width:14px; height:14px; background:$field; border:1px solid $dim; border-radius:$radius;}
    QCheckBox::indicator:checked {image:url(labicons:checkmark.svg); background:$selected; border-color:$focus;}
    QCheckBox::indicator:checked:disabled {background:#5c6872; border-color:$inactive;}
    QCheckBox::indicator:unchecked:hover {background:$hover; border-color:$focus;}
    QCheckBox::indicator:unchecked:disabled {background:$surface; border-color:$inactive;}
    """
    for k, v in dict(t, radius=f"{RADIUS}px").items():
        css = css.replace("$" + k, v)
    app.setStyleSheet(css)
    for w in app.allWidgets():
        if isinstance(w, W.QPushButton) and w.property("transport"):
            transport_icon(w, w.property("transport"))


def mono():
    f = G.QFontDatabase.systemFont(G.QFontDatabase.FixedFont)
    f.setStyleHint(G.QFont.Monospace)
    return f


class Readings(W.QTableWidget):
    def __init__(self, headers, rows):
        super().__init__(rows, len(headers))
        self.setHorizontalHeaderLabels(headers)
        self.verticalHeader().hide()
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.verticalHeader().setMinimumSectionSize(19)
        self.verticalHeader().setDefaultSectionSize(22)
        self.horizontalHeader().setMinimumSectionSize(72)
        self.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        for r in range(rows):
            for k in range(len(headers)):
                cell = W.QTableWidgetItem()
                cell.setTextAlignment(
                    Q.Qt.AlignRight | Q.Qt.AlignVCenter
                    if k
                    else Q.Qt.AlignLeft | Q.Qt.AlignVCenter
                )
                if k:
                    cell.setFont(mono())
                self.setItem(r, k, cell)

    def update_row(self, r, values):
        for k, value in enumerate(values):
            cell = self.item(r, k)
            if cell.text() != value:
                cell.setText(value)
                cell.setToolTip(value)


def toolbar(*items):
    """Compact groups with a shared baseline and stable keyboard focus."""
    bar = W.QWidget()
    bar.setObjectName("toolRow")
    bar.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
    layout = W.QHBoxLayout(bar)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    for i, item in enumerate(items):
        if item is None:
            rule = W.QFrame()
            rule.setObjectName("toolDivider")
            rule.setFixedSize(1, 16)
            # Text buttons already include a horizontal inset.
            layout.addSpacing(3 if isinstance(items[i - 1], W.QPushButton) else 10)
            layout.addWidget(rule)
            layout.addSpacing(3 if isinstance(items[i + 1], W.QPushButton) else 10)
            continue
        if isinstance(item, str):
            item = W.QLabel(item)
            item.setContentsMargins(3, 0, 4, 0)
        if isinstance(item, W.QPushButton):
            item.setProperty("tool", True)
            item.setFocusPolicy(Q.Qt.TabFocus)
            item.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        layout.addWidget(item)
    if not any(
        isinstance(w, W.QLabel)
        and w.sizePolicy().horizontalPolicy() == W.QSizePolicy.Expanding
        for w in items
    ):
        layout.addStretch(1)
    return bar


def transport_icon(button, kind):
    """Monochrome transport symbols, rendered at double density."""
    button.setProperty("transport", kind)
    icon = G.QIcon()
    tokens = (
        DARK
        if W.QApplication.palette().color(G.QPalette.Window).lightness() < 128
        else LIGHT
    )
    for mode, color in (
        (G.QIcon.Normal, tokens["text"]),
        (G.QIcon.Disabled, tokens["inactive"]),
    ):
        pm = G.QPixmap(32, 32)
        pm.fill(Q.Qt.transparent)
        pm.setDevicePixelRatio(2)
        pen = G.QPainter(pm)
        pen.setRenderHint(G.QPainter.Antialiasing)
        ink = G.QColor(color)
        pen.setPen(G.QPen(ink, 1.5, Q.Qt.SolidLine, Q.Qt.RoundCap, Q.Qt.RoundJoin))
        if kind == "play":
            pen.setBrush(ink)
            pen.drawPolygon(
                G.QPolygon([Q.QPoint(4, 3), Q.QPoint(12, 8), Q.QPoint(4, 13)])
            )
        elif kind == "pause":
            for x in (4, 10):
                pen.fillRect(x, 3, 3, 10, ink)
        elif kind == "land":
            pen.drawLine(8, 2, 8, 10)
            pen.drawLine(4, 6, 8, 10)
            pen.drawLine(8, 10, 12, 6)
            pen.drawLine(3, 13, 13, 13)
        elif kind == "reset":
            pen.drawArc(Q.QRectF(2.5, 2.5, 11, 11), 200 * 16, 302 * 16)
            pen.drawLine(2, 1, 2, 5)
            pen.drawLine(2, 5, 6, 5)
        pen.end()
        icon.addPixmap(pm, mode)
    button.setIcon(icon)
    button.setIconSize(Q.QSize(16, 16))
    return button
