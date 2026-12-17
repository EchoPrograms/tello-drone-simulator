"""Shared workstation palette, control sizes and data tables."""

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
    ok="#236345",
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
    ok="#236345",
    warning="#8a4600",
    error="#a0251c",
    hover="#dce5eb",
)
SPACE = 4
RADIUS = 2


def theme(light):
    t = LIGHT if light else DARK
    app = W.QApplication.instance()
    palette = app.style().standardPalette()
    for role, key in (
        ("Window", "panel"),
        ("Button", "panel"),
        ("Base", "field"),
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
    QPushButton,QComboBox,QLineEdit,QSpinBox,QKeySequenceEdit {padding:4px 6px; border:1px solid $line; border-radius:$radius; min-height:17px;}
    QLineEdit,QComboBox,QSpinBox {background:$field; selection-background-color:$selected;selection-color:white;}
    QComboBox {padding-right:18px;}
    QPushButton:hover,QComboBox:hover,QListWidget::item:hover {background:$hover;}
    QPushButton:pressed,QPushButton:checked,QListWidget::item:selected,QMenu::item:selected {background:$selected;color:white;}
    QPushButton#run:enabled {background:$ok;color:white;border:1px solid $ok;font-weight:600;}
    QPushButton#land:enabled {color:$error;}
    QWidget:disabled {color:$dim;}
    QPushButton:disabled,QComboBox:disabled {color:$dim;border-color:$panel;}
    QPushButton:focus,QComboBox:focus,QLineEdit:focus,QListWidget:focus,QSpinBox:focus,QTabBar:focus,QTableWidget:focus,QCheckBox:focus,QPushButton#run:focus {border:1px solid $focus;}
    QTabBar::tab {padding:5px 12px;color:$dim;border-bottom:2px solid transparent;}
    QTabBar::tab:selected {background:$field;color:$text;border-bottom:2px solid $focus;}
    QTabWidget::pane {border:0;}
    QListWidget,QTableWidget,QPlainTextEdit {background:$field;border:0;selection-background-color:$selected;selection-color:white;alternate-background-color:$base;}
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
    QCheckBox {spacing:5px;}
    """
    for k, v in dict(t, radius=f"{RADIUS}px").items():
        css = css.replace("$" + k, v)
    app.setStyleSheet(css)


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
