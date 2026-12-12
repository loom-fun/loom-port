# Examples

Runnable demonstrations of library APIs belong here. Reusable implementation
code lives under `lib/`; user-facing command-line tools live under `tools/`.

## Export a local GGUF

```sh
bazel run //:loom-port -- --gguf=/path/to/model.gguf --output=model.loombc
```

The checkpoint stays external. See the [converter guide](../../README.md)
for package export and the supported command-line options.

## F32 embedding fixtures

The [F32 embedding primitive](../kernels/embedding/f32.loom) uses generated
shape facts for the table dimensions.
Its `model.embedding(token:index)` command retains two buffer bindings, named
external weights and zero output for an out-of-vocabulary index. Tiny GGUF fixtures and catalog checks live in
[the model descriptor tests](../../tools/model/testing/BUILD.bazel).

The retained F32 embedding primitive has a focused independent numerical/guard
fixture at `//lib/kernels/embedding/testing:f32_execution_test`. It invokes the
actual primitive directly and does not depend on the GGUF converter. Source
GGUF payload/range assertions are maintained in the shared model descriptor tests.
