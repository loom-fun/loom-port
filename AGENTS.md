# Loom Port agent guide

Loom Port inspects GGUF checkpoints and builds Loom modules and model packages.
The HRX pin in `MODULE.bazel` supplies the compiler and serving runtime.
Maintain model admission, numerical products, native CLI behavior, and their
tests here. Keep checkpoints, generated packages, and validation evidence
outside the checkout.

- Use a private Bazel output base and standalone Python venv. Reuse configured
  caches and serialize physical GPU tests with the runner's lease.
- Start with [the build guide](build_tools/README.md) and the affected tests.
  For model and numerical changes, also read [component coverage](lib/docs/coverage.md).
- Keep the HRX pin and package version changes within the requested scope.
- Before handing off source changes, run the pre-commit, format, and affected
  test gates. Record the source identity, commands, and results with the evidence.
- Follow [the release guide](RELEASING.md) for wheels and publishing.
