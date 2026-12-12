# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Validate Loom Port release tags and wheel artifacts."""

from __future__ import annotations

import argparse
from email.parser import Parser
import json
from pathlib import Path
import re
import zipfile

_RELEASE = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:(?:a|b|rc)(?:0|[1-9][0-9]*))?"
)


def package_version(version_file: Path) -> str:
    value = json.loads(version_file.read_text(encoding="utf-8")).get("package-version")
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"missing package-version in {version_file}")
    return value


def validate_tag(tag: str, version_file: Path) -> None:
    version = package_version(version_file)
    if not _RELEASE.fullmatch(version):
        raise RuntimeError(f"checked-in version is not releasable: {version}")
    if tag != "v" + version:
        raise RuntimeError(f"tag {tag!r} does not match checked-in version {version!r}")


def validate_wheel(wheel: Path, version_file: Path) -> None:
    version = package_version(version_file)
    if not wheel.name.startswith(f"loom_port-{version}-py3-none-"):
        raise RuntimeError(f"unexpected wheel filename: {wheel.name}")
    if "manylinux" not in wheel.name:
        raise RuntimeError(f"release wheel is not manylinux-tagged: {wheel.name}")
    with zipfile.ZipFile(wheel) as archive:
        metadata_names = [
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_names) != 1:
            raise RuntimeError("wheel must contain exactly one METADATA file")
        metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))
        if metadata["Name"] != "loom-port" or metadata["Version"] != version:
            raise RuntimeError("wheel metadata does not match loom-port/version.json")
        names = set(archive.namelist())
        for path in (
            "loom_port/_native/bin/loom-port",
            "loom_port/_native/bin/loom-model-inspect",
            "loom_port/_native/bin/loom-port.assets",
        ):
            if path not in names:
                raise RuntimeError(f"wheel is missing {path}")
        for name in sorted(names):
            if any(
                part.endswith((".runfiles", ".runfiles_manifest"))
                or part in {"MANIFEST", "_repo_mapping"}
                for part in name.split("/")
            ):
                raise RuntimeError(f"wheel contains Bazel runfiles metadata: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    tag_parser = subparsers.add_parser("validate-tag")
    tag_parser.add_argument("--tag", required=True)
    wheel_parser = subparsers.add_parser("validate-wheel")
    wheel_parser.add_argument("wheel", type=Path)
    header_parser = subparsers.add_parser("version-header")
    header_parser.add_argument("version_file", type=Path)
    header_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "version-header":
        version = json.dumps(package_version(args.version_file))
        args.output.write_text(
            "// Copyright 2026 AMD ROCm™ Software\n"
            "// SPDX-License-Identifier: MIT\n"
            "#pragma once\n"
            f"inline constexpr char kLoomPortVersion[] = {version};\n",
            encoding="utf-8",
        )
        return
    version_file = Path(__file__).resolve().parents[1] / "version.json"
    if args.command == "validate-tag":
        validate_tag(args.tag, version_file)
    else:
        validate_wheel(args.wheel, version_file)


if __name__ == "__main__":
    main()
