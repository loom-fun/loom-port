![Loom Port](docs/assets/loom-port.png)

# Loom Port

> **`v0.2.0` Incoming**
>
> Loom Port is moving to a native C++ and Loom converter for local GGUF models.
> The Python release remains available from the [v0.1.0 tag](https://github.com/loom-fun/loom-port/tree/v0.1.0)
> or with `pip install loom-port==0.1.0`.

The upcoming release builds `loom-port` and `loom-model-inspect` with Bazel.
The Linux manylinux wheel will bundle the native tools and their runtime
resources. Once v0.2.0 is published, install it with `pip install loom-port`.

## Upcoming CLI

Work from a local GGUF checkpoint. Use `--output` for a single Loom module and
`--output-dir` with a tokenizer for a Loom Serve package. Use `--check-control`
to check the model's chat-template control with its tokenizer.

```sh
loom-port --gguf=model.gguf --output=model.loombc --format=bc --platform=amdgpu:gfx1151
loom-port --gguf=model.gguf --tokenizer=tokenizer.json --output-dir=model-package
loom-port --gguf=model.gguf --tokenizer=tokenizer.json --check-control
loom-model-inspect --gguf=model.gguf
```

Single-module export supports bytecode (`--format=bc`) and Loom source
(`--format=loom`). Use `--platform=auto` for device detection. The positional
Hugging Face shorthand and the `evaluate`, `serve`, `triage`, and `regress`
commands are removed, with no compatibility aliases. See the
[migration guide](CHANGELOG.md).

## Model coverage

The Python generator used a 44-model reference corpus and generated
Q4_K_M ports only. The native converter supersedes the archived `loom-fun`
packages for current HRX and Loom Serve. It covers 58+ architectures, including
dense and vision-text backbones, MoE, MLA, and GDN, sliding-window attention,
ShortConv, and Mamba hybrids. MTP and DFlash speculative decoding
are opt-in. Supported formats include mixed Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, IQ4_XS,
MXFP4, Q1_0, BF16, and F16. Strix Halo evaluations measured 1.4×–2.16× prefill
speedups versus llama.cpp Vulkan on representative dense, hybrid, and MoE
workloads.

The native release adds CPU-only Linux CI (`ci.yml`), a TinyStories
(`karpathy/tinyllamas`) GPU smoke test (`hw-smoke.yml`), manylinux wheel builds
(`build_python_wheel.yml`), and PyPI Trusted Publishing
(`release_python_wheel.yml`).
