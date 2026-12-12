#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Build the wheel-only Loom Port distribution with Bazel native tools."""

from pathlib import Path
import sys

from setuptools import setup

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_tools.python_packaging import (
    BazelBuildPy,
    BinaryDistribution,
    Py3PlatformWheel,
    package_version,
)

setup(
    version=package_version(),
    distclass=BinaryDistribution,
    cmdclass={"build_py": BazelBuildPy, "bdist_wheel": Py3PlatformWheel},
)
