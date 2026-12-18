"""Optional acceleration for the local Go2 runtime. See tools/go2-kernels."""

import importlib.util
import os
import sys
from pathlib import Path


def _load():
    # The local binary uses the bundled CPython and NumPy C APIs.
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 10):
        return None
    path = Path(__file__).resolve().parents[1] / "build/local/_go2_kernels.so"
    if os.environ.get("GO2_PYTHON_ONLY") == "1" or not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_go2_kernels", path)
        if spec is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    except (OSError, ImportError):
        return None


native = _load()
