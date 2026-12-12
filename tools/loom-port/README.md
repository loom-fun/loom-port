<!-- Copyright 2026 AMD ROCm™ Software -->
<!-- SPDX-License-Identifier: MIT -->

# loom-port

The thin CLI for the reusable [native converter library](../../lib/docs/gguf-export.md).
That guide covers configuration inspection, numerical module export, Serve packages,
C++ API, supported capabilities and validation.

```sh
bazel build //tools/loom-port:loom-port
bazel-bin/tools/loom-port/loom-port \
  --gguf=/path/to/model.gguf --configuration-output=/path/to/new-inspection
```

Generated output and model assets remain external. The converter is built as a native developer tool. Architecture/tensor reporting remains a separate
[model inspector](../loom-model-inspect/README.md).

For GGUF files without an embedded chat template, pass
`--chat-template-file=PATH` with the matching `--tokenizer=JSON` when exporting a
Serve package, inspecting its configuration, or checking its text control.
The path supplies a local Jinja template and is mutually exclusive with
`--chat-template=NAME`.

## TinyStories GPU smoke

With a local Stories15M Q8_0 GGUF and its matching tokenizer, run

```sh
build_tools/test-tinystories-gpu.sh --gguf /path/to/stories15M-q8_0.gguf \
  --tokenizer /path/to/tokenizer.json
```

The script also accepts `TINYSTORIES_GGUF` and `TINYSTORIES_TOKENIZER`, and
defaults to an adjacent `tokenizer.json`. It uses the workspace llama.cpp
server, or `--llama-server` selects a local binary. It exports a bytecode package,
compares greedy token IDs against llama.cpp on CPU and checks retained KV bytes
after resetting and replaying on gfx1151. The hardware target is manual and
runs under the workspace GPU lease. Both model inputs must already be present.

## Independent compilation checks

`--gguf=MODEL --tokenizer=JSON --check-control` prepares and strictly compiles the
selected original text/control independently of architecture support, without
publishing a package. Numerical compilation remains the existing `--output` path.
Both accept `--check-result=NEW_JSON_FILE` for a version1 typed result: `compiled`,
`compilation_failed`, `input_unavailable`, `tooling_unavailable`, or `internal_error`.
The report includes a bounded diagnostic/truncation flag and selected template
name/hash where available. Exit0 plus `compiled` is required for a pass; missing
or contradictory reports are infrastructure errors, never inferred model failures.
Report and numerical output destinations must be new, task-owned paths.
