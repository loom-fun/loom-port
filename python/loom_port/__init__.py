# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Python entry points for the bundled Loom Port native tools."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("loom-port")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
