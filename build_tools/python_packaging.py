# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Setuptools helpers for the wheel-only Loom Port distribution."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

from setuptools import Distribution
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

from build_tools.python_packaging_support import (
    REPOSITORY,
    bazel_invocation,
    package_version,
)

ASSET_TARGET = "//tools/loom-port:asset_bundle"

TARGETS = {
    "loom-port": "//:loom-port",
    "loom-model-inspect": "//:loom-model-inspect",
}


def _bazel() -> str:
    requested = os.environ.get("LOOM_PORT_BAZEL") or os.environ.get("BAZEL")
    if requested:
        executable = shutil.which(requested) or requested
        if Path(executable).is_file():
            return str(Path(executable).resolve())
        raise RuntimeError(f"Bazel is not executable: {requested}")
    for name in ("bazel", "bazelisk"):
        if executable := shutil.which(name):
            return executable
    raise RuntimeError("Bazel or Bazelisk is required to build the Loom Port wheel")


def _run_bazel(command: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        bazel_invocation(_bazel(), command, arguments),
        cwd=REPOSITORY,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )


def _target_output(target: str) -> Path:
    result = _run_bazel(
        "cquery",
        "-c",
        "opt",
        "--features=-thin_lto",
        "--output=files",
        target,
    )
    outputs = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(outputs) != 1:
        raise RuntimeError(f"expected one output for {target}, got {outputs!r}")
    output = Path(outputs[0])
    return (output if output.is_absolute() else REPOSITORY / output).resolve()


def stage_native_payload(build_lib: Path) -> None:
    native = build_lib / "loom_port" / "_native"
    if native.exists():
        shutil.rmtree(native)
    binary_dir = native / "bin"
    binary_dir.mkdir(parents=True)

    _run_bazel(
        "build",
        "-c",
        "opt",
        "--features=-thin_lto",
        *TARGETS.values(),
        ASSET_TARGET,
    )
    for installed_name, target in TARGETS.items():
        source = _target_output(target)
        destination = binary_dir / installed_name
        shutil.copy2(source, destination)
        destination.chmod(destination.stat().st_mode | 0o111)
    shutil.copy2(_target_output(ASSET_TARGET), binary_dir / "loom-port.assets")


class BazelBuildPy(build_py):
    def run(self) -> None:
        super().run()
        stage_native_payload(Path(self.build_lib))


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class Py3PlatformWheel(bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, platform_tag = super().get_tag()
        return "py3", "none", platform_tag
