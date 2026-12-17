"""Locations shared by the viewer, launcher and the settings subprocess."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "sim-runs"
CONFIG_DIR = (
    Path(os.environ.get("APPDATA", Path.home()))
    if os.name == "nt"
    else Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
) / "tello-simulator"
CONFIG = CONFIG_DIR / "repository.json"
REQUIRED = (
    "main.py",
    "preflight.py",
    "data/drone_catalog.json",
    "formations/formation_control.py",
    "formations/decentralized_planner.py",
    "formations/PID.py",
    "tello_sdk/global_config.py",
    "movement_test.py",
    "hover_test.py",
)


def validate_repo(folder):
    path = Path(folder).expanduser().resolve()
    missing = [item for item in REQUIRED if not (path / item).is_file()]
    if missing:
        raise ValueError(
            "Select the root of drone-swarm-research. Missing files\n"
            + "\n".join(missing)
        )
    try:
        data = json.loads(
            (path / "data/drone_catalog.json").read_text(encoding="utf-8")
        )
        if (
            not isinstance(data, dict)
            or len(data) != 5
            or any(
                not isinstance(row, dict)
                or not isinstance(row.get("color"), str)
                or row["color"].upper().removesuffix("-NEW")
                not in {"RED", "GREEN", "BLACK", "BLUE", "YELLOW"}
                or not row.get("serial_number")
                for row in data.values()
            )
        ):
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "Expected a five-drone catalog with colors and serial numbers."
        ) from exc
    return path


def saved_repo():
    try:
        path = json.loads(CONFIG.read_text(encoding="utf-8"))["repo"]
        return validate_repo(path)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_repo(path):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"repo": str(path)}, indent=2), encoding="utf-8")
    tmp.replace(CONFIG)


def pick_repo():
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    try:
        initial = saved_repo()
        if not initial:
            initial = next(
                (
                    p / "drone-swarm-research"
                    for p in ROOT.parents
                    if (p / "drone-swarm-research").is_dir()
                ),
                Path.home(),
            )
        while True:
            chosen = filedialog.askdirectory(
                parent=root,
                mustexist=True,
                initialdir=initial,
                title="Tello Simulator — Choose your trusted drone-swarm-research folder",
            )
            if not chosen:
                raise SystemExit(0)
            try:
                return validate_repo(chosen)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Invalid drone repository", str(exc), parent=root)
    finally:
        root.destroy()


def repository():
    # Tests and the settings process can supply a path without modifying preferences.
    if os.environ.get("TELLO_REPO"):
        return validate_repo(os.environ["TELLO_REPO"])
    path = saved_repo()
    if path is None:
        raise RuntimeError("Run the Tello launcher first or set TELLO_REPO.")
    return path
