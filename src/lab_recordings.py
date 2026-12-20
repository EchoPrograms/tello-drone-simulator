"""Local recording library. Read summaries only until a flight is opened."""

import json
from datetime import datetime
from PySide6 import QtCore as Q, QtWidgets as W
from lab_dialogs import button
from lab_style import toolbar
from tello_paths import RUNS


def clock(seconds):
    minutes, tenths = divmod(round(max(0, seconds) * 10), 600)
    return f"{minutes:02d}:{tenths / 10:04.1f}"


def recordings(root):
    for path in sorted(root.glob("flight-*"), reverse=True):
        try:
            meta = json.loads((path / "meta.json").read_text())
            if (
                not isinstance(meta, dict)
                or not meta.get("frames")
                or not (path / "instruments.jsonl").exists()
            ):
                continue
            names = meta.get("routines", [meta["formation"]])
            label = " / ".join(dict.fromkeys(names)) or "Session"
            if meta.get("capture") == "clip":
                label = f"{label} · clip"
            date = datetime.fromtimestamp((path / "frames.jsonl").stat().st_mtime)
            video = meta.get("camera_frames")
            if video is None:
                video = next((path / "video").glob("*.jpg"), None)
            yield (
                path,
                [
                    label,
                    date.strftime("%Y-%m-%d  %H:%M:%S"),
                    clock(meta["duration"]),
                    str(meta["frames"]),
                    "Yes" if video else "No",
                    str(meta.get("commit", ""))[:9],
                ],
            )
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            continue


class Library(W.QWidget):
    def __init__(self, lab):
        super().__init__()
        self.lab = lab
        e = lab.engine
        self.auto = W.QCheckBox("Auto-record routines")
        self.auto.setChecked(e.record or lab.prefs.get("auto_record", False))
        e.record = self.auto.isChecked()
        self.auto.toggled.connect(self.set_auto)
        self.video = W.QCheckBox("Include down cameras")
        self.video.setToolTip(
            "Save JPEGs from airborne drones with new recordings. Uses extra disk space."
        )
        self.video.setChecked(lab.c["record_video"])
        self.video.toggled.connect(self.set_video)
        self.open = button("Open selected", self.activate)
        self.browse = lab.hint(button("Browse…", lab.open), "Open recording")
        self.export = button("Export MP4…", lab.export)
        self.status = W.QLabel()
        self.table = W.QTreeWidget()
        self.table.setAccessibleName("Saved recordings")
        self.table.setRootIsDecorated(False)
        self.table.setAlternatingRowColors(True)
        self.table.setUniformRowHeights(True)
        self.table.setHeaderLabels(
            [
                "Recording",
                "Saved locally",
                "Duration",
                "Frames",
                "Down cameras",
                "Revision",
            ]
        )
        for i in (2, 3):
            self.table.headerItem().setTextAlignment(i, Q.Qt.AlignCenter)
        self.table.header().setStretchLastSection(False)
        self.table.header().setSectionResizeMode(0, W.QHeaderView.Stretch)
        for i, width in enumerate([182, 100, 85, 130, 110], 1):
            self.table.setColumnWidth(i, width)
        self.table.itemActivated.connect(lambda *_: self.activate())
        bar = toolbar(
            self.open,
            self.browse,
            button("Refresh", self.refresh),
            self.export,
            None,
            self.auto,
            self.video,
        )
        box = W.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(3)
        box.addWidget(bar)
        box.addWidget(self.table, 1)
        box.addWidget(self.status)
        self.refresh()

    def set_auto(self, value):
        self.lab.engine.record = value
        self.lab.prefs["auto_record"] = value

    def set_video(self, value):
        import lab_config

        self.lab.c["record_video"] = value
        lab_config.save(lab_config.CONFIG, self.lab.c)
        self.lab.engine.post("record_video", value)

    def activate(self):
        item = self.table.currentItem()
        if item and self.open.isEnabled():
            self.lab.open(item.data(0, Q.Qt.UserRole))

    def refresh(self):
        self.table.clear()
        e = self.lab.engine
        self.latest = e.latest
        for path, fields in recordings(RUNS):
            item = W.QTreeWidgetItem(self.table, fields)
            item.setData(0, Q.Qt.UserRole, path)
            item.setToolTip(0, str(path))
            for i in (2, 3):
                item.setTextAlignment(i, Q.Qt.AlignCenter)
            if self.lab.review and self.lab.review.path == path:
                self.table.setCurrentItem(item)
        first = self.table.topLevelItem(0)
        if first and self.table.currentItem() is None:
            self.table.setCurrentItem(first)
        self.newest = first.data(0, Q.Qt.UserRole) if first else None
        self.sync()

    def sync(self):
        e = self.lab.engine
        busy = bool(e.recording or e.saving)
        allow = not busy and not e.active
        self.open.setEnabled(allow and bool(self.newest))
        self.browse.setEnabled(allow)
        self.video.setEnabled(not busy)
        self.export.setEnabled(bool(self.lab.review))
        if e.record_error:
            msg = e.record_error
        elif busy:
            msg = (
                "Saving…"
                if e.saving
                else "Recording simulation time. Stop and save to finish the clip."
            )
        elif e.active:
            msg = "End the active routine or manual flight before opening replay."
        elif self.lab.review:
            msg = f"Replaying {self.lab.review.path.name}    /    Export uses the current 3D view."
        elif not self.newest:
            msg = (
                "No saved recordings. Press Record to start a clip, then Stop and save."
            )
        else:
            msg = f"Double-click a recording to replay    /    {RUNS}"
        self.status.setText(msg)
        return allow
