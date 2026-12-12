# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Direct launchers for the native tools bundled in the wheel."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_PACKAGE_ROOT = Path(__file__).resolve().parent


def _exec_native(name: str) -> None:
    executable = _PACKAGE_ROOT / "_native" / "bin" / name
    if not executable.is_file():
        raise RuntimeError(f"bundled native executable is missing: {executable}")

    os.execv(executable, [name, *sys.argv[1:]])


def loom_port_main() -> None:
    _exec_native("loom-port")


def loom_model_inspect_main() -> None:
    _exec_native("loom-model-inspect")
