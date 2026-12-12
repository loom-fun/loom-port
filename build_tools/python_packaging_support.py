# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Standard-library support for Loom Port wheel staging."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex

REPOSITORY = Path(__file__).resolve().parents[1]


def package_version() -> str:
    data = json.loads((REPOSITORY / "version.json").read_text(encoding="utf-8"))
    value = data.get("package-version")
    if not isinstance(value, str) or not value:
        raise RuntimeError("version.json has no package-version")
    return value


def bazel_startup_options() -> list[str]:
    output_base = Path(
        os.environ.get(
            "LOOM_PORT_BAZEL_OUTPUT_BASE", REPOSITORY / "build" / "wheel-bazel-output"
        )
    ).resolve()
    output_base.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(os.environ.get("LOOM_PORT_BAZEL_STARTUP_OPTIONS", ""))
    return [f"--output_base={output_base}", *extra]


def bazel_command_options() -> list[str]:
    return shlex.split(os.environ.get("LOOM_PORT_BAZEL_OPTIONS", ""))


def bazel_invocation(
    executable: str, command: str, arguments: tuple[str, ...]
) -> list[str]:
    return [
        executable,
        *bazel_startup_options(),
        command,
        *bazel_command_options(),
        *arguments,
    ]
