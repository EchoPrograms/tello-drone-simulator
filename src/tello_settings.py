"""Portable Tello launcher layouts. Opening a layout never executes its code."""

import json
import re
import shlex
from tello_launch import MODES, DEMO, CIRCLE, FILES, RESEARCH, preset, resolve
import os
import tempfile
from pathlib import Path

from tello_paths import RUNS as ROOT
CONFIG = ROOT / "layout.json"
CAMERA_DEFAULTS = dict(
    camera_fps=10,
    overhead=90,
    window=75,
    glare=12,
    auto_exposure=True,
    shutter_ms=18,
    exposure=100,
)
CAMERA_LIMITS = {
    "camera_fps": ("Camera FPS", 5, 30),
    "overhead": ("Overhead %", 0, 150),
    "window": ("Window %", 0, 150),
    "glare": ("Glare %", 0, 60),
    "shutter_ms": ("Blur ms", 0, 40),
    "exposure": ("Exposure %", 25, 250),
}
NAV_DEFAULTS = dict(
    **CAMERA_DEFAULTS,
    position="realistic",
    hfov=70.0,
    ghosts=False,
    vision_debug=False,
    view="Both",
)
VIEWS = ("Both", "Raw", "Processed", "Threshold", "Flow")


def defaults(names):
    return dict(
        version=2, **NAV_DEFAULTS, control=MODES[0], scripts=[preset(n) for n in names]
    )


def lab_routines(data, go2=False):
    """Upgrade old Lab layouts once. Respect later removals and custom labels."""
    validate(data)
    if not data.get("crash_test_added"):
        items = data["scripts"]
        if not any(item["file"] == DEMO for item in items):
            items.insert(6, preset("collision-demo"))
        data["crash_test_added"] = True
    if go2 and not data.get("circle_added"):
        items = data["scripts"]
        if not any(item["file"] == CIRCLE for item in items):
            row = next((i+1 for i, item in enumerate(items) if item["file"] == DEMO), 6)
            items.insert(row, preset("circle-flyby"))
        data["circle_added"] = True
    return data


def validate(data):
    if (
        not isinstance(data, dict)
        or data.get("version") not in (1, 2)
        or data.get("control") not in MODES
        or not isinstance(data.get("scripts"), list)
    ):
        raise ValueError("Expected a Tello layout.")
    for key, value in NAV_DEFAULTS.items():
        data.setdefault(key, value)
    if (
        data["view"] not in VIEWS
        or data["position"] not in ("realistic", "perfect")
        or type(data["hfov"]) not in (float, int)
        or not 35 <= data["hfov"] <= 115
        or any(type(data[k]) is not bool for k in ("ghosts", "vision_debug"))
    ):
        raise ValueError(
            "Invalid positioning settings. Use a 35–115 degree horizontal FOV."
        )
    for key, (label, lo, hi) in CAMERA_LIMITS.items():
        if type(data[key]) is not int or not lo <= data[key] <= hi:
            raise ValueError(f"{label} must be an integer from {lo} to {hi}.")
    if type(data["auto_exposure"]) is not bool:
        raise ValueError("Invalid auto exposure setting")
    for item in data["scripts"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid script entry")
        label = item.get("label")
        if (
            not isinstance(label, str)
            or not label.strip()
            or not label.isascii()
            or not label.isprintable()
            or len(label) > 32
        ):
            raise ValueError("Use 1–32 printable ASCII characters for each name.")
        if data["version"] == 1:
            match = re.fullmatch(
                r"""run\(["']([a-z_-]+)["']\)""", str(item.get("source", "")).strip()
            )
            if not match:
                raise ValueError(
                    f"{label} is inline Python. Select a repository file instead."
                )
            item.clear()
            item.update(preset(match[1]), label=label)
        if (
            not isinstance(item.get("file"), str)
            or not isinstance(item.get("args"), str)
            or "\0" in item["args"]
        ):
            raise ValueError("Expected a script filename and arguments.")
        try:
            resolve(item, data["control"])
        except ValueError as exc:
            raise ValueError(f"{label} — {exc}") from exc
    data["version"] = 2
    return data


def read(path):
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Layout exceeds 4 MiB")
    return validate(json.loads(path.read_text()))


def load(names):
    try:
        return read(CONFIG) if CONFIG.exists() else defaults(names)
    except (OSError, ValueError, SyntaxError, RecursionError, OverflowError) as exc:
        print("Cannot read launcher layout. Using defaults.", exc)
        return defaults(names)


def save(path, data):
    content = json.dumps(validate(data), indent=2, ensure_ascii=False) + "\n"
    if len(content.encode()) > 4 * 1024 * 1024:
        raise ValueError("Layout exceeds 4 MiB")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as temp:
        temp.write(content)
    try:
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def edit(names, control, navigation=None):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Tello EDU  /  Flight launcher")
    root.geometry("1080x670")
    root.minsize(960, 610)
    root.columnconfigure(1, weight=1)
    root.rowconfigure(1, weight=1)
    data = load(names)
    data.update(navigation or {})
    items = data["scripts"]
    index = None
    saved = False
    mode = tk.StringVar(value=control)
    title = tk.StringVar()

    def bar(row, col, span=1, sticky="ew"):
        f = ttk.Frame(root)
        f.grid(row=row, column=col, columnspan=span, sticky=sticky, padx=12, pady=7)
        return f

    def button(frame, label, fn, side="left"):
        ttk.Button(frame, text=label, command=fn, width=len(label) + 2).pack(
            side=side, padx=2
        )

    header = bar(0, 0, 2)
    ttk.Label(header, text="Formation control", font=("Sans", 12, "bold")).pack(
        side="left"
    )
    for option in MODES:
        ttk.Radiobutton(
            header, text=option.capitalize(), variable=mode, value=option
        ).pack(side="left", padx=10)
    nav = bar(1, 0, 2)
    root.rowconfigure(1, weight=0)
    root.rowconfigure(3, weight=1)
    variables = {
        k: (tk.BooleanVar() if type(v) is bool else tk.StringVar())
        for k, v in NAV_DEFAULTS.items()
    }

    def set_nav(options):
        for k, var in variables.items():
            var.set(options.get(k, NAV_DEFAULTS[k]))

    set_nav(data)
    ttk.Label(nav, text="Position").pack(side="left")
    ttk.Combobox(
        nav,
        textvariable=variables["position"],
        values=["realistic", "perfect"],
        state="readonly",
        width=10,
    ).pack(side="left", padx=6)
    ttk.Checkbutton(nav, text="Ghosts [G]", variable=variables["ghosts"]).pack(
        side="left", padx=6
    )
    ttk.Checkbutton(nav, text="Camera [V]", variable=variables["vision_debug"]).pack(
        side="left", padx=6
    )
    ttk.Label(nav, text="Downward HFOV (estimated °)").pack(side="left", padx=4)
    ttk.Spinbox(nav, from_=35, to=115, textvariable=variables["hfov"], width=6).pack(
        side="left"
    )
    ttk.Combobox(
        nav, textvariable=variables["view"], values=VIEWS, state="readonly", width=12
    ).pack(side="left", padx=8)
    optics = bar(2, 0, 2)
    for key, (label, lo, hi) in CAMERA_LIMITS.items():
        ttk.Label(optics, text=label).pack(side="left", padx=(6, 3))
        ttk.Spinbox(optics, from_=lo, to=hi, textvariable=variables[key], width=4).pack(
            side="left"
        )
    ttk.Checkbutton(
        optics, text="Auto exposure", variable=variables["auto_exposure"]
    ).pack(side="left", padx=8)
    left = bar(3, 0, sticky="nsew")
    right = bar(3, 1, sticky="nsew")
    ttk.Label(left, text="Sidebar order   /   9 per page").pack(anchor="w", pady=7)
    listing = tk.Listbox(
        left, width=28, exportselection=False, activestyle="none", font=("Sans", 11)
    )
    listing.pack(fill="both", expand=True)
    row = ttk.Frame(right)
    row.pack(fill="x", pady=(0, 8))
    ttk.Label(row, text="Name  ").pack(side="left")
    entry = ttk.Entry(row, textvariable=title)
    entry.pack(side="left", fill="x", expand=True)
    script = tk.StringVar()
    arguments = tk.StringVar()
    helptext = tk.StringVar()
    preview = tk.StringVar()
    ttk.Label(right, text="Repository file    /    drone-swarm-research").pack(
        anchor="w", pady=(10, 4)
    )
    pathrow = ttk.Frame(right)
    pathrow.pack(fill="x")
    picker = ttk.Combobox(pathrow, textvariable=script, values=FILES, state="readonly")
    picker.pack(side="left", fill="x", expand=True)

    def browse():
        file = filedialog.askopenfilename(
            parent=root, initialdir=RESEARCH, filetypes=[("Python", "*.py")]
        )
        if not file:
            return
        try:
            path = Path(file).resolve().relative_to(RESEARCH)
        except ValueError:
            messagebox.showerror("Choose a repository file", str(RESEARCH), parent=root)
            return
        if index is None:
            add()
        script.set(path.as_posix())
        arguments.set("")
        title.set(path.stem[:32])

    if os.name != "nt":
        button(pathrow, "Browse", browse)
    ttk.Label(right, text="Command-line arguments").pack(anchor="w", pady=(16, 4))
    args_entry = ttk.Entry(right, textvariable=arguments, font=("Monospace", 11))
    args_entry.pack(fill="x")
    ttk.Label(right, textvariable=helptext, wraplength=520, justify="left").pack(
        anchor="w", pady=9
    )
    ttk.Label(right, text="Launch preview", font=("Sans", 11, "bold")).pack(
        anchor="w", pady=(8, 4)
    )
    tk.Label(
        right,
        textvariable=preview,
        bg="#12202e",
        fg="#edf6ff",
        font=("Monospace", 11),
        anchor="w",
        justify="left",
        wraplength=510,
        padx=10,
        pady=10,
    ).pack(fill="x")

    def current():
        return dict(
            label=title.get().strip(), file=script.get(), args=arguments.get().strip()
        )

    def refresh(*_):
        file = script.get()
        if not file:
            preview.set("Choose New to add a flight.")
            helptext.set("")
            return
        helptext.set(
            {
                "main.py": "Example   --formation column --preflight --staggered-takeoff\nOptional   --control centralized --scatter-first    |    Echelon supports --fleet-size 2",
                "hover_test.py": "Example   --ip 192.168.0.102   (simulated aircraft 2)",
                "movement_test.py": "This script takes no arguments.",
                CIRCLE: "Go2 Lab only. Visual lock, orbit and five simulated swoops.",
                DEMO: "Five simulated drones fly at full speed toward random mat points until stopped.",
                FILES[-1]: "Built-in simulator diagnostic. No arguments.",
            }.get(file, "Standalone Python file in the offline flight environment.")
        )
        try:
            _, _, words = resolve(current(), mode.get())
            preview.set(
                shlex.join(["python", file, *words])
                if file not in (DEMO, CIRCLE, FILES[-1])
                else file
            )
        except ValueError as exc:
            preview.set(str(exc))

    for var in (script, arguments, mode):
        var.trace_add("write", refresh)
    picker.bind("<<ComboboxSelected>>", lambda event: arguments.set(""))

    def commit():
        if index is not None:
            items[index] = current()
        data["control"] = mode.get()

    def show(i):
        nonlocal index
        index = min(i, len(items) - 1) if items else None
        listing.delete(0, "end")
        for j, item in enumerate(items):
            listing.insert("end", f"{j + 1:2}   {item['label']}")
        script.set("")
        arguments.set("")
        title.set("")
        if index is not None:
            listing.selection_set(index)
            listing.see(index)
            title.set(items[index]["label"])
            script.set(items[index]["file"])
            arguments.set(items[index]["args"])
        picker.config(state="disabled" if index is None else "readonly")
        for widget in (entry, args_entry):
            widget.config(state="disabled" if index is None else "normal")

    def select(event):
        if listing.curselection():
            i = listing.curselection()[0]
            if i != index:
                commit()
                show(i)

    listing.bind("<<ListboxSelect>>", select)

    def add(copy=False):
        commit()
        items.append(
            current()
            if copy and index is not None
            else dict(label="New flight", file="main.py", args="--formation diamond")
        )
        show(len(items) - 1)

    def move(delta):
        if index is not None and 0 <= index + delta < len(items):
            commit()
            items.insert(index + delta, items.pop(index))
            show(index + delta)

    def remove():
        if index is not None:
            items.pop(index)
            show(index)

    def action(kind):
        nonlocal saved
        commit()
        try:
            if kind in ("Export", "Save"):
                data.update({k: v.get() for k, v in variables.items()})
                data["hfov"] = float(data["hfov"])
                for key in CAMERA_LIMITS:
                    data[key] = int(data[key])
            if kind == "Defaults":
                items[:] = defaults(names)["scripts"]
                mode.set(MODES[0])
                set_nav(NAV_DEFAULTS)
                show(0)
            elif kind == "Import":
                file = filedialog.askopenfilename(
                    parent=root, initialdir=ROOT, filetypes=[("Layouts", "*.json")]
                )
                if file:
                    layout = read(Path(file))
                    items[:] = layout["scripts"]
                    mode.set(layout["control"])
                    set_nav(layout)
                    show(0)
            elif kind == "Export":
                file = filedialog.asksaveasfilename(
                    parent=root,
                    initialdir=ROOT,
                    initialfile="my-layout.json",
                    defaultextension=".json",
                )
                if file:
                    if Path(file).resolve() == CONFIG.resolve():
                        raise ValueError(
                            "Choose a different file for the exported copy."
                        )
                    save(Path(file), data)
            else:
                save(CONFIG, data)
                saved = True
                root.destroy()
        except tk.TclError:
            # The window manager can close the editor with a file picker open.
            if root.tk.call("info", "commands", "winfo") and root.winfo_exists():
                raise
        except (
            OSError,
            ValueError,
            SyntaxError,
            RecursionError,
            OverflowError,
        ) as error:
            messagebox.showerror("Layout error", str(error), parent=root)

    controls = bar(4, 0, 2)
    for label, fn in [
        ("New", add),
        ("Duplicate", lambda: add(True)),
        ("Remove", remove),
        ("Up", lambda: move(-1)),
        ("Down", lambda: move(1)),
    ]:
        button(controls, label, fn)
    for label in ("Export", "Import", "Defaults"):
        button(controls, label, lambda k=label: action(k), "right")
    footer = bar(5, 0, 2)
    ttk.Label(
        footer, text="Offline simulator   •   Layouts save file paths and arguments."
    ).pack(side="left")
    button(footer, "Save layout", lambda: action("Save"), "right")
    button(footer, "Cancel", root.destroy, "right")
    root.bind("<Control-s>", lambda event: action("Save"))
    show(0)
    root.mainloop()
    return 0 if saved else 2


if __name__ == "__main__":
    import sys

    raise SystemExit(edit(sys.argv[3:], sys.argv[1], json.loads(sys.argv[2])))
