# Third-party material

- `loom_next/generator/templates/*.loom` and parts of the generated kernels (Q4_K/Q6_K decode helpers, the text-service
  glue) are adapted from [ROCm/hrx-loom-library](https://github.com/ROCm/hrx-loom-library) (MIT, Copyright (c) 2026 AMD
  ROCm Software), in particular `program/text/qwen3_8/` and `motif/format/ggml/`.
- `loom_next/catalogs/qwen4exp/` is the hrx-loom-library package `model/Qwen/Qwen3.8-Flash-Next` (tag v0.2.0) with
  `library_delta.patch` applied.
- `loom_next/generator/` and `loom_next/choices/` started as a copy of
  [loom-skills](https://github.com/loom-fun/loom-skills) (MIT, see `LICENSE-loom-skills`).
