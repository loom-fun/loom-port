# Releasing Loom Port

Loom Port publishes one wheel-only Linux x86-64 distribution. Release builds
compile the two native tools inside the pinned manylinux container, package
the indexed Loom asset bundle beside the converter, and repair and inspect the
wheel with `auditwheel`, and validate it with Twine. Model weights are never
included. Source distributions are not built or published.

## Versions and tags

`version.json` is the package-version source of truth. A release tag is the
exact PEP 440 version with a leading `v`, for example `v0.2.0`, `v0.2.0a1`, or
`v0.2.0rc1`. Development versions and moved release tags are rejected.

Before tagging, update `version.json`, run the repository gates and wheel
validation, commit the change, and create the matching annotated tag. The
release workflow validates the tag before building anything. It never publishes
an sdist.

## PyPI trusted publisher

The native wheel uses the existing PyPI Trusted Publisher registration. Keep
the publishing job in `pypi.yml` without a GitHub environment so its identity
matches the registration.

| Setting | Value |
| --- | --- |
| Project | `loom-port` |
| Owner | `loom-fun` |
| Repository | `loom-port` |
| Workflow | `pypi.yml` |
| Environment | Unset |

No PyPI token is stored in GitHub. The publishing job receives `id-token:
write` only after the validated wheel artifact has been attached to the GitHub
release. Rerun failed jobs from the original workflow so the same immutable
artifact is used.

## Local wheel check

Use a standalone virtual environment and a private Bazel output base:

```bash
python3 -m venv /tmp/loom-port-build
/tmp/loom-port-build/bin/python -m pip install build twine
LOOM_PORT_BAZEL_OUTPUT_BASE=/tmp/loom-port-bazel \
  /tmp/loom-port-build/bin/python -m build --wheel
/tmp/loom-port-build/bin/python -m twine check --strict dist/*.whl
```

The local wheel uses the host platform tag. Release artifacts are built in the
manylinux image and accepted only after `auditwheel show` and `auditwheel
repair` succeed.
