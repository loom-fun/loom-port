# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from build_tools import python_packaging_support


class PythonPackagingTest(unittest.TestCase):
    def test_package_version_comes_from_version_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            (repository / "version.json").write_text(
                '{"package-version":"9.8.7rc6"}', encoding="utf-8"
            )
            with mock.patch.object(python_packaging_support, "REPOSITORY", repository):
                self.assertEqual(python_packaging_support.package_version(), "9.8.7rc6")

    def test_missing_package_version_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository = Path(temporary)
            (repository / "version.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(python_packaging_support, "REPOSITORY", repository):
                with self.assertRaisesRegex(RuntimeError, "no package-version"):
                    python_packaging_support.package_version()

    def test_private_output_base_is_a_startup_option(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.dict(
                "os.environ", {"LOOM_PORT_BAZEL_OUTPUT_BASE": temporary}, clear=False
            ):
                self.assertEqual(
                    python_packaging_support.bazel_startup_options()[0],
                    f"--output_base={Path(temporary).resolve()}",
                )

    def test_command_options_follow_the_bazel_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.dict(
                "os.environ",
                {
                    "LOOM_PORT_BAZEL_OUTPUT_BASE": temporary,
                    "LOOM_PORT_BAZEL_OPTIONS": "--disk_cache=/tmp/cache",
                },
                clear=False,
            ):
                invocation = python_packaging_support.bazel_invocation(
                    "/bin/bazel", "build", ("//:loom-port",)
                )
            self.assertLess(
                invocation.index("build"), invocation.index("--disk_cache=/tmp/cache")
            )


if __name__ == "__main__":
    unittest.main()
