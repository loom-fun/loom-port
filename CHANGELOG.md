# Changelog

## v0.2.0 (incoming)

### Migrating from v0.1.0

- The compiled C++ and Loom tools replace the Python lookup-and-specialize
  generator and its 44-model reference corpus. Once v0.2.0 is published,
  `pip install loom-port` will install the self-contained Linux manylinux wheel
  with `loom-port` and `loom-model-inspect`.
- The positional Hugging Face shorthand is removed. Download a GGUF locally
  and pass it with `--gguf=MODEL`. Use `--output=FILE` to export bytecode
  (`--format=bc`) or Loom source (`--format=loom`). Select the export platform
  with `--platform=auto` or an explicit target such as `amdgpu:gfx1151`.
- Use `--gguf=MODEL --tokenizer=tokenizer.json --output-dir=PKG_DIR` to
  create a package for the current Loom Serve runtime. Use the same GGUF and
  tokenizer with `--check-control` to check chat-template control. Run
  `loom-model-inspect --gguf=MODEL` to inspect checkpoint metadata.
- The `evaluate`, `serve`, `triage`, and `regress` subcommands are removed.
  There are no compatibility aliases for those commands or the old positional
  syntax. To keep the previous workflow, use `pip install loom-port==0.1.0`
  or check out the [v0.1.0 tag](https://github.com/loom-fun/loom-port/tree/v0.1.0).

### Native coverage and releases

- The converter expands beyond Q4_K_M-only generation to 58+ architectures,
  including dense and vision-text backbones, MoE, MLA, and GDN, sliding-window
  attention, ShortConv, and Mamba hybrids. MTP and DFlash are opt-in. Mixed quantization support includes
  Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, IQ4_XS, MXFP4, and Q1_0, with BF16 and F16
  also supported.
- The native tools supersede the archived `loom-fun` packages for current HRX
  and Loom Serve. Strix Halo evaluations measured 1.4×–2.16× prefill speedups
  versus llama.cpp Vulkan on representative dense, hybrid, and MoE workloads.
- The release adds CPU-only Linux CI (`ci.yml`), a TinyStories
  (`karpathy/tinyllamas`) GPU smoke test (`hw-smoke.yml`), manylinux wheel builds
  (`build_python_wheel.yml`), and native wheel publishing through the existing
  PyPI Trusted Publisher (`pypi.yml`). The legacy report, benchmark, trending, and
  draft-sync workflows are retired.

See the [README](README.md) for the new command examples.
