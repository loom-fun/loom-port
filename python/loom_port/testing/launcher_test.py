# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest import mock

from loom_port import _launcher


class LauncherTest(unittest.TestCase):
    def test_executes_bundled_binary_without_launcher_runfiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "_native" / "bin" / "loom-port"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"native")
            with (
                mock.patch.object(_launcher, "_PACKAGE_ROOT", root),
                mock.patch.object(sys, "argv", ["loom-port", "--help"]),
                mock.patch.object(os, "execv") as execute,
            ):
                _launcher.loom_port_main()
            executable, arguments = execute.call_args.args
            self.assertEqual(executable, binary)
            self.assertEqual(arguments, ["loom-port", "--help"])

    def test_reports_missing_native_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(_launcher, "_PACKAGE_ROOT", Path(temporary)):
                with self.assertRaisesRegex(
                    RuntimeError, "native executable is missing"
                ):
                    _launcher.loom_model_inspect_main()


if __name__ == "__main__":
    unittest.main()
