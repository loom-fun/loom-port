# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

from pathlib import Path
import tempfile
import unittest
import zipfile

from build_tools import release_tools


class ReleaseToolsTest(unittest.TestCase):
    def test_matching_stable_tag(self):
        with tempfile.TemporaryDirectory() as temporary:
            version_file = Path(temporary) / "version.json"
            version_file.write_text('{"package-version":"1.2.3"}', encoding="utf-8")
            release_tools.validate_tag("v1.2.3", version_file)

    def test_development_version_is_not_releasable(self):
        with tempfile.TemporaryDirectory() as temporary:
            version_file = Path(temporary) / "version.json"
            version_file.write_text(
                '{"package-version":"1.2.3.dev0"}', encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "not releasable"):
                release_tools.validate_tag("v1.2.3.dev0", version_file)

    def test_mismatched_tag_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            version_file = Path(temporary) / "version.json"
            version_file.write_text('{"package-version":"1.2.3"}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                release_tools.validate_tag("v1.2.4", version_file)

    def test_wheel_requires_bundle_and_excludes_runfiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            version_file = root / "version.json"
            version_file.write_text('{"package-version":"1.2.3"}', encoding="utf-8")
            wheel = root / "loom_port-1.2.3-py3-none-manylinux_2_28_x86_64.whl"
            native = "loom_port/_native/bin/"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr(
                    "loom_port-1.2.3.dist-info/METADATA",
                    "Name: loom-port\nVersion: 1.2.3\n",
                )
                archive.writestr(native + "loom-port", b"binary")
                archive.writestr(native + "loom-model-inspect", b"binary")
            with self.assertRaisesRegex(RuntimeError, "loom-port.assets"):
                release_tools.validate_wheel(wheel, version_file)
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr(native + "loom-port.assets", b"bundle")
            release_tools.validate_wheel(wheel, version_file)
            with zipfile.ZipFile(wheel, "a") as archive:
                archive.writestr(native + "loom-port.runfiles/MANIFEST", b"stale")
            with self.assertRaisesRegex(RuntimeError, "Bazel runfiles metadata"):
                release_tools.validate_wheel(wheel, version_file)


if __name__ == "__main__":
    unittest.main()
