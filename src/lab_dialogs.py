"""Editors for portable lab profiles and repository arguments."""

import json, shlex, copy
from PySide6 import QtWidgets as W, QtGui as G, QtCore as Q
from lab_config import ROOMS, OBJECTS, validate, room, defaults, exterior
from lab_study import revision, options
from tello_paths import RUNS, repository


def button(text, action):
    b = W.QPushButton(text)
    b.clicked.connect(lambda *_: action())
    return b


def combo(items, current=None):
    widget = W.QComboBox()
    widget.addItems(list(map(str, items)))
    if current is not None:
        widget.setCurrentText(str(current))
    return widget


def row(*widgets):
    box = W.QWidget()
    box.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Fixed)
    line = W.QHBoxLayout(box)
    line.setContentsMargins(0, 0, 0, 0)
    for w in widgets:
        line.addWidget(W.QLabel(w) if isinstance(w, str) else w)
    return box


def dialog_owner():
    # A transient parent lets tiling compositors float dialogs over their owner.
    app = W.QApplication.instance()
    return app.activeModalWidget() or app.activeWindow() or next(
        (w for w in app.topLevelWidgets() if isinstance(w, W.QMainWindow) and w.isVisible()),
        None,
    )


def dialog(title):
    d = W.QDialog(dialog_owner())
    d.setWindowModality(Q.Qt.WindowModal)
    d.finished.connect(d.deleteLater)
    d.setWindowTitle(title)
    d.resize(700, 610)
    d.box = W.QVBoxLayout(d)
    return d


def error(e):
    W.QMessageBox.warning(dialog_owner(), "Tello Lab", str(e))


def pick(caption, base=RUNS, pattern="*.json"):
    return W.QFileDialog.getOpenFileName(
        dialog_owner(), caption, str(base), pattern
    )[0]


CHOICES = dict(
    quality=["Fast", "Balanced", "Fine"],
    airflow=["indoor", "draft", "fan", "ac", "window"],
    network=["clean", "normal", "busy"],
    video_width=[320, 640, 960, 1280],
    physics_hz=[200, 300, 400, 500, 600, 800, 1000],
    floor=["Slate", "Checker", "Wood"],
    profile=["Realistic", "Perfect", "Measured", "Custom"],
    paint=["RED", "GREEN", "YELLOW", "BLUE", "BLACK"],
    model=["EDU", "Standard", "TT"],
)
CATEGORIES = {
    "General": ["profile", "render_fps"],
    "Appearance": ["skin", "floor"],
    "Graphics": ["quality", "video_width", "video_fps", "video_quality"],
    "Physics": ["physics_hz", "motor_lag", "drag", "wake", "surface", "bounce", "wear"],
    "Sensors": ["reflectivity", "sunlight", "noise", "delay_ms"],
    "Computer vision": ["camera_fps", "rolling_ms", "dirt", "drop", "video_ms"],
    "Lighting": ["overhead", "window"],
    "Environment": ["airflow", "snap"],
    "Communication": ["bandwidth", "buffer", "network"],
    "Battery": ["ambient"],
    "Safety": ["watchdog"],
    "Recording": ["record_video"],
    "Keyboard & controller": ["controller_gain", "deadzone"],
}
HELP = dict(
    snap="Metres per grid step. Zero disables snap.",
    wear="Scale for lasting blade damage",
    surface="Furniture, ceiling and wall force multiplier",
    video_ms="Additional stream delay in ms",
    bandwidth="Shared radio capacity in megabits per second",
    drop="Probability per downward frame, 0 to 1",
    dirt="Lens obstruction fraction, 0 to 1",
    watchdog="Seconds without commands before automatic descent",
    health="Remaining capacity fraction before cycle wear",
    profile="Perfect bypasses navigation. Measured requires imported flight samples.",
    bias="Gyroscope bias scale, radians per second",
    ambient="Ambient temperature in degrees Celsius",
    snap_grid="Grid size in metres",
    record_video="Save raw downward camera images during recording",
)


def settings(c):
    d = dialog("Lab settings   /   Apply resets the flight")
    data = copy.deepcopy(c)
    orig = defaults(c["hardware"])
    search = W.QLineEdit()
    search.setPlaceholderText("Find a setting or aircraft")
    scroll = W.QScrollArea()
    scroll.setWidgetResizable(True)
    page = W.QWidget()
    scroll.setWidget(page)
    form = W.QVBoxLayout(page)
    d.box.addWidget(search)
    d.box.addWidget(scroll)
    rows = []
    read = []
    for cat, keys in list(CATEGORIES.items()) + [
        ("Aircraft  /  " + k, list(v)) for k, v in data["hardware"].items()
    ]:
        aircraft = cat.split("  /  ")[-1]
        obj = data["hardware"].get(aircraft, data)
        base = orig["hardware"].get(aircraft, orig)
        title = W.QLabel(cat)
        title.setObjectName("heading")
        form.addWidget(title)
        for k in keys:
            val = obj[k]
            if k not in base or isinstance(val, dict):
                continue
            if k in CHOICES:
                w = combo(CHOICES[k], val)
                getter = w.currentText
                setter = w.setCurrentText
            elif type(val) == bool:
                w = W.QCheckBox()
                w.setChecked(val)
                getter = w.isChecked
                setter = w.setChecked
            else:
                w = W.QLineEdit(str(val))
                getter = w.text
                setter = w.setText

            def reset(setter=setter, v=base[k]):
                setter(v if type(v) == bool else str(v))

            read.append((obj, k, type(base[k]), getter))
            name = W.QLabel(k.replace("_", " ").capitalize())
            name.setMinimumWidth(180)
            w.setAccessibleName(cat + " " + name.text())
            r = row(name, w, button("Reset", reset))
            r.setToolTip(
                HELP.get(k, k.replace("_", " ") + "   /   default " + str(base[k]))
            )
            form.addWidget(r)
            rows.append(
                (
                    title,
                    r,
                    (cat + " " + k.replace("_", " ") + " " + r.toolTip()).lower(),
                )
            )

    def find(q):
        for t, r, k in rows:
            t.hide()
            r.setVisible(q.lower() in k)
        for t, r, k in rows:
            if q.lower() in k:
                t.show()

    search.textChanged.connect(find)

    def apply():
        try:
            for obj, k, cast, get in read:
                obj[k] = cast(get())
            if data["profile"] == "Measured" and not any(
                "fit" in h for h in data["hardware"].values()
            ):
                raise ValueError("Import a flight CSV from Research first")
            validate(data)
            d.accept()
        except ValueError as e:
            error(e)

    d.box.addWidget(row(button("Cancel", d.reject), button("Apply and reset", apply)))
    return data if d.exec() else None


class Plan(W.QWidget):
    def __init__(self, data, kind, update):
        super().__init__()
        self.data = data
        self.kind = kind
        self.selected = -1
        self.change = update
        self.setMinimumSize(440, 355)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#0c1520"))
        w, h, _ = self.data["dimensions"]
        self.scale = min(self.width() / w, self.height() / h) * 0.94
        p.translate(self.width() / 2, self.height() / 2)
        p.scale(self.scale, -self.scale)
        p.setPen(G.QPen(G.QColor("#698290"), 0.025))
        footprint = self.data.get("footprint")
        if footprint:
            for x,y,u,v in footprint:
                p.fillRect(Q.QRectF(x,y,u-x,v-y), G.QColor("#1c2a34"))
            p.setPen(G.QPen(G.QColor("#a7b6c0"), .06))
            for axis,at,lo,hi in exterior(footprint):
                p.drawLine(Q.QLineF(lo,at,hi,at) if axis else Q.QLineF(at,lo,at,hi))
        else:
            p.drawRect(Q.QRectF(-w / 2, -h / 2, w, h))
        p.fillRect(Q.QRectF(-1.5, -1.5, 3, 3), G.QColor("#244352"))
        for i, o in enumerate(self.data["objects"]):
            a, b, _ = o["size"]
            if o["kind"] == "Wall" and o["z"] > 2 and i != self.selected:
                p.drawRect(Q.QRectF(o["x"] - a/2, o["y"] - b/2, a, b))
                continue
            p.fillRect(
                Q.QRectF(o["x"] - a / 2, o["y"] - b / 2, a, b),
                G.QColor("#51debf" if i == self.selected else "#af925b"),
            )

    def point(self, e):
        return [
            (e.position().x() - self.width() / 2) / self.scale,
            (self.height() / 2 - e.position().y()) / self.scale,
        ]

    def inside(self, x, y):
        sections = self.data.get("footprint")
        return not sections or any(a <= x <= u and b <= y <= v for a,b,u,v in sections)

    def mousePressEvent(self, e):
        x, y = self.point(e)
        if not self.inside(x, y):
            self.selected = -1
            self.change()
            self.update()
            return
        items = self.data["objects"]
        self.selected = next(
            (
                i
                for i in reversed(range(len(items)))
                if abs(items[i]["x"] - x) < items[i]["size"][0] / 2 + 0.06
                and abs(items[i]["y"] - y) < items[i]["size"][1] / 2 + 0.06
            ),
            -1,
        )
        if e.button() == Q.Qt.RightButton:
            if self.selected >= 0:
                items.pop(self.selected)
                self.selected = -1
        elif self.selected < 0:
            k = self.kind.currentText()
            items.append(
                dict(
                    kind=k,
                    x=x,
                    y=y,
                    z=2.4 if k == "Light" else 0,
                    size=OBJECTS[k].copy(),
                )
            )
            self.selected = len(items) - 1
        self.change()
        self.update()

    def mouseMoveEvent(self, e):
        if self.selected >= 0:
            x, y = self.point(e)
            if not self.inside(x, y):
                return
            self.data["objects"][self.selected].update(x=round(x, 2), y=round(y, 2))
            self.change()
            self.update()


def editor(c):
    d = dialog("Room editor   /   metres")
    data = copy.deepcopy(c)
    rooms = combo(ROOMS, data["room"])
    kind = combo(OBJECTS)
    dims = W.QLineEdit()
    detail = W.QLineEdit()

    def update():
        dims.setText(json.dumps(data["dimensions"]))
        detail.setText(
            json.dumps(data["objects"][plan.selected]) if plan.selected >= 0 else ""
        )

    plan = Plan(data, kind, update)
    update()

    def replace(name):
        data.update(room(name))
        plan.selected = -1
        update()
        plan.update()

    rooms.currentTextChanged.connect(replace)

    def edit():
        try:
            candidate = copy.deepcopy(data)
            candidate["dimensions"] = json.loads(dims.text())
            if plan.selected >= 0:
                candidate["objects"][plan.selected] = json.loads(detail.text())
            validate(candidate)
            data.update(candidate)
            plan.update()
            return True
        except Exception as e:
            error(e)
            return False

    d.box.addWidget(row(rooms, "Width, depth, height", dims, button("Update", edit)))
    d.box.addWidget(
        row(
            kind,
            "Click to add or select    /    Drag to move    /    Right-click removes",
        )
    )
    d.box.addWidget(plan)
    d.box.addWidget(detail)
    d.box.addWidget(
        row(
            button("Cancel", d.reject),
            button("Apply room and reset", lambda: edit() and d.accept()),
        )
    )
    if d.exec():
        if data["room"] == "Low light":
            data.update(overhead=20, window=5)
        return data


def script():
    d = dialog("Add repository routine")
    files = combo(revision()["sha256"])
    name = W.QLineEdit()
    args = W.QLineEdit()
    d.box.addWidget(row(files, "Label", name))
    d.box.addWidget(row("Arguments", args))
    area = W.QScrollArea()
    area.setWidgetResizable(True)
    d.box.addWidget(area)

    def change(file):
        name.setText(file)
        args.clear()
        p = W.QWidget()
        area.setWidget(p)
        form = W.QFormLayout(p)
        try:
            opts = options(repository() / file)
        except Exception as e:
            error(e)
            return
        fields = []

        def collect():
            words = []
            for flag, w in fields:
                if isinstance(w, W.QCheckBox):
                    if w.isChecked():
                        words.append(flag)
                elif w.text():
                    if flag.startswith("-"):
                        words.append(flag)
                    words.append(w.text())
            args.setText(shlex.join(words))

        for flag, spec in opts.items():
            if spec.get("action") in ("store_true", "store_false"):
                w = W.QCheckBox()
                w.toggled.connect(collect)
            else:
                w = W.QLineEdit()
                w.setPlaceholderText(str(spec.get("choices", spec.get("default", ""))))
                w.textChanged.connect(collect)
            w.setToolTip(str(spec.get("help", "")))
            fields.append((flag, w))
            form.addRow(flag, w)

    files.currentTextChanged.connect(change)
    change(files.currentText())
    d.box.addWidget(
        row(button("Cancel", d.reject), button("Add to routines", d.accept))
    )
    if d.exec():
        return dict(file=files.currentText(), label=name.text(), args=args.text())
