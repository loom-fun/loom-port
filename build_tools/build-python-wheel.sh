#!/usr/bin/env bash
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=quay.io/pypa/manylinux_2_28_x86_64@sha256:1e7b8460ad8fb3fb0fbe1cd818845159ac896b4fd17452d56e892c291f3b97a8

if [[ ${1:-} != --inside-manylinux ]]; then
  exec docker run --rm --user "$(id -u):$(id -g)" \
    --env HOME=/tmp/loom-port-home --env USER=loom-port-builder \
    --volume "$repository:/workspace" --workdir /workspace \
    "$image" bash build_tools/build-python-wheel.sh --inside-manylinux
fi

python=/opt/python/cp312-cp312/bin/python
venv=/tmp/loom-port-wheel-venv
bazel=/tmp/loom-port-bazelisk
mkdir -p "$HOME"
curl --fail --location --silent --show-error \
  https://github.com/bazelbuild/bazelisk/releases/download/v1.29.0/bazelisk-linux-amd64 \
  --output "$bazel"
echo "5a408715e932c0250d28bd84555f12edbf70117de42f9181691c736eacc4a992  $bazel" | sha256sum --check --status
chmod +x "$bazel"
"$python" -m venv "$venv"
"$venv/bin/python" -m pip install --disable-pip-version-check \
  'auditwheel>=6.4,<7' 'build>=1.2,<2' 'twine>=6.1,<7'

rm -rf build/wheel/raw build/wheel/wheelhouse
mkdir -p build/wheel/raw build/wheel/wheelhouse
LOOM_PORT_BAZEL="$bazel" \
LOOM_PORT_BAZEL_OUTPUT_BASE=/tmp/loom-port-wheel-bazel \
  "$venv/bin/python" -m build --wheel --outdir build/wheel/raw
raw=(build/wheel/raw/*.whl)
test "${#raw[@]}" -eq 1
"$venv/bin/python" -m auditwheel show "${raw[0]}"
"$venv/bin/python" -m auditwheel repair \
  --plat manylinux_2_28_x86_64 --wheel-dir build/wheel/wheelhouse "${raw[0]}"
repaired=(build/wheel/wheelhouse/*.whl)
test "${#repaired[@]}" -eq 1
"$venv/bin/python" -m auditwheel show "${repaired[0]}"
"$venv/bin/python" -m twine check --strict "${repaired[0]}"
