# loom-next

**The generator alone reproduces all 52 published models.** Each of the 52 GGUF models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was rebuilt from its GGUF header with no LLM and no
per-model config, and every package came out with exactly the published kernels and the published per-GPU presets
(R9700, 16 GB gfx1201, Radeon 890M).

**Targets Loom 0.2.0** (`hrx-loom` 0.2.0), the version every loom-fun package is published for.

**About 45 s per model**, from Hugging Face repo to Loom package, on one desktop CPU. No GPU is needed and the weights
aren't downloaded.

## Overview
**Port models to Loom without an LLM, and stop when the generator can't be trusted.**

Normally, an AI agent ports each model to Loom from scratch. loom-next generates the package directly from the GGUF
header. If a new model only uses what already-published models use, it builds the package in under a minute. If not,
it stops and lists exactly what an LLM or a human needs to do.

> **Tested on all 52 published GGUF models:** 52/52 rebuilt identically, kernels and `model.json` presets. Judged as if each were new, `port` would
> stop for a review on 9 of them, mostly the only published model of their architecture. None was silently wrong.
> [Details and limits →](docs/evaluation.md)

## How it works

The package generator (`loom_next/generator/`) builds a whole package, with thousands of kernels, from the model file's
header:

1. **Read the header.** loom-next downloads only the first few MB of the GGUF, not the weights. The generator's
   `inspect_gguf.py` turns it into a config: sizes, RoPE, quant formats, chat block and so on.
2. **Stop when unsure.** If the model needs a kernel no published package has, or the generator warns that it is
   guessing (an unknown architecture, an unsupported layout, a chat template it can't reproduce), loom-next stops and
   prints a to-do list. A template whose chat it reproduces exactly but whose tool-call format it doesn't model is
   ported chat-only: tool calling is disabled (the model card says "no") and the triage names the reason.
3. **Build and compare.** The generator's `build.py` writes the package, and loom-next checks every kernel against the
   published packages. Kernels identical to published ones were already validated on hardware.
4. **Add the per-GPU presets.** `presets.py` adds a `model.json` preset for each GPU that needs settings beyond the
   default ones (`chat-r9700`, `chat-16gb`, `chat-gfx1150`). The R9700's is computed from the package's own memory
   sizing; the 16 GB class and the Radeon 890M take the context measured on those GPUs
   (`loom_next/choices/device/<family>/<device>/results.json`).

When a new model needs something the generator doesn't do yet, the fix goes into the generator (or an architecture's
overlay, or a model's tuning choices in `loom_next/choices/`), and `evaluate` checks that the 52 published models
still come out identical.

Example triage output:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the generator, 0% new
config  : inspect_gguf.py (overlay none)
chat    : derived from the template, every probe OK or unsupported by it
verdict : NO LLM - build, then the golden/e2e check (all kernels have published twins)
```

## How to run

### Setup

```bash
git clone https://github.com/loom-fun/loom-next && cd loom-next
pip install gguf numpy tokenizers jinja2 huggingface_hub requests
```

All commands run from the repo root.

### Check a model (no build)

```bash
python -m loom_next triage unsloth/Qwen3-32B-GGUF
```

This shows how much is already done and whether an LLM is needed.

### Port a model

```bash
python -m loom_next port bartowski/Qwen2.5-3B-Instruct-GGUF --quant Q4_K_M
```

The package is written to `out/<repo>-loom`. Options:

* `--out DIR` sets the output folder.
* `--weights FILE.gguf` adds the real weights. Without it, the package contains a header-only placeholder.
* `--tokenizer FILE` uses a specific `tokenizer.json`. By default it is found automatically.
* `--unvalidated` builds even when `port` would stop. Use it only to validate a new architecture on hardware (below).

Packages are built without a drafter, so there is no speculative decoding.

### Add an architecture

`port` stops for a kernel that no published package has, because only published kernels were validated on hardware.
Once the generator supports a new architecture, validate one or more of its models with the real weights and record
them:

```bash
python -m loom_next port unsloth/LFM2-1.2B-GGUF --weights LFM2-1.2B-Q4_K_M.gguf --unvalidated --out work
# on the GPU: the kernel unit tests (make_kernel_tests.py + run_kernel_tests.sh) and the loom-benchmark gates vs llama.cpp
python -m loom_next record work --kernel-tests ktest.log --gates gates.log
```

`record` refuses unless every kernel test passed and the gates report `GATES PASS`. It adds the model's header, config
and evidence to `corpus/validated.json`. From then on, coverage counts that model's kernels like published ones, so
`port` builds other models of the architecture without stopping. `evaluate` still judges the 52 published models
against published packages only.

### Serve a package

Packages need Loom 0.2.0. Put the real GGUF in `pkg/parameter/` (or pass `--weights` to `port`), then on Linux:

```bash
pip install "hrx-loom[hf]==0.2.0"
loom-serve --model=pkg '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

These are the Strix Halo flags the loom-fun model cards use. Other GPUs may need other flags; see a published card
for yours.

### Port from GitHub Actions

```bash
gh workflow run port.yml -f checkpoint=bartowski/Qwen2.5-3B-Instruct-GGUF -f quant=Q4_K_M
```

You can also start it from the repo's *Actions* tab. The run uploads the package (without weights) and a report. If
the model needs a review, the run fails and the report explains why.

### Reproduce the 52-model test

```bash
python -m loom_next evaluate
```

This takes about 3 minutes on a 32-thread CPU. See [docs/evaluation.md](docs/evaluation.md).

## What's in the repo

| path | what it is |
|---|---|
| `loom_next/cli.py` | the commands: `triage`, `port`, `evaluate`, `record` |
| `loom_next/triage.py`, `port.py`, `evaluate.py` | one module per command; `triage.stops` decides when `port` stops |
| `loom_next/coverage.py` | the "N% already published" estimate, and the kernels no published package has |
| `loom_next/workspace.py` | sets up a build workspace (generator + overlay + patch) and runs it |
| `loom_next/corpus.py`, `gguf_header.py`, `hf.py`, `loom_ir.py` | reading the corpus, GGUF headers, Hugging Face repos and `.loom` kernels |
| `loom_next/generator/` | the package generator: header to config (`inspect_gguf.py`), config to package (`build.py`), per-GPU presets (`presets.py`) |
| `loom_next/overlays/` | per-architecture additions to the generator (`flint`, `gemma4`, `glimmer`, `gpt-oss`, `lfm2moe`, `qwen4exp`) |
| `loom_next/choices/` | the build choices per architecture, device and model that the generator resolves, and the devices (memory, preset source, measured results) |
| `corpus/` | every published model: header dumps, published config and tokenizer (`headers/`), build settings (`models.json`); models validated on hardware by loom-next (`validated.json`) |
| `hub/` | the published loom-fun packages (Loom 0.2.0), without weights |

The generator, overlays and choices started as a copy of [loom-skills](https://github.com/loom-fun/loom-skills) at tag
`sdk0.2.0-u5` (commit `33c407da`, MIT, see `LICENSE-loom-skills` and `THIRD_PARTY_NOTICES.md`). loom-next doesn't depend
on loom-skills; all changes are made here.
