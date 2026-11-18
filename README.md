# loom-next

**Converted 46/52 models with no LLM in the loop.** Each of the 52 GGUF models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden from the corpus in turn and rebuilt using only
the other 51. In 46 cases the result was byte-identical to the package the normal, LLM-reviewed porting flow produced.
All 6 others were flagged as "needs an LLM" *before* building, so none was silently wrong.

**Targets Loom 0.2.0** (`hrx-loom` 0.2.0), the version every loom-fun package is published for.

**About 45 s per model**, from Hugging Face repo to Loom package, on one desktop CPU. No GPU is needed and the weights
aren't downloaded.

## Overview
**Port models to Loom without an LLM, by learning from the models already published on
[loom-fun](https://huggingface.co/loom-fun).**

Normally, an AI agent ports each model to Loom from scratch. loom-next learns from past ports instead. If a new model
looks like ones already published, it builds the package automatically in under a minute. If not, it stops and lists
exactly what an LLM or a human needs to check.

> **Tested on all 52 published GGUF models**, each hidden in turn and rebuilt from the other 51: 31 converted fully
> automatically, 15 more came out right but stopped for a check, and the other 6 were flagged before building.
> None was silently wrong. [Details and limits →](docs/evaluation.md)

## How it works

The package generator (`loom_next/generator/`) builds a whole package, with thousands of kernels, from two inputs: the
model file's header and a short config. Most of that config comes straight from the header. The AI reviewer only
corrected a few settings, and the same corrections come up again and again.

So loom-next learns those corrections:

1. **Read the header.** It downloads only the first few MB of the GGUF, not the weights, and drafts a config with the
   generator's `inspect_gguf.py`.
2. **Apply past corrections.** If reviewers always made the same fix for this kind of model, it applies that fix.
3. **Stop when unsure.** If the model has anything the past ports never covered, it stops and prints a to-do list.
4. **Build and compare.** It builds the package and checks every kernel against the published packages. Kernels
   identical to published ones were already validated on hardware.

Example triage output:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the generator, 0% new
config  : inspect_gguf.py (overlay none) + 0 learned review rule(s) []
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

Packages are built without a drafter, so there is no speculative decoding.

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

This takes about 4 minutes on a 32-thread CPU. See [docs/evaluation.md](docs/evaluation.md).

## What's in the repo

| path | what it is |
|---|---|
| `loom_next/cli.py` | the commands: `triage`, `port`, `evaluate`, `corpus` |
| `loom_next/triage.py`, `port.py`, `evaluate.py` | one module per command |
| `loom_next/review.py` | learning the corrections from past reviews, and the safety checks |
| `loom_next/coverage.py` | the "N% already published" estimate |
| `loom_next/workspace.py` | sets up a build workspace (generator + overlay + patch) and runs it |
| `loom_next/corpus.py`, `gguf_header.py`, `hf.py`, `loom_ir.py` | reading the corpus, GGUF headers, Hugging Face repos and `.loom` kernels |
| `loom_next/generator/` | the package generator: header to config (`inspect_gguf.py`), config to package (`build.py`) |
| `loom_next/overlays/` | per-architecture additions to the generator (`flint`, `gemma4`, `glimmer`, `gpt-oss`, `lfm2moe`, `qwen4exp`) |
| `loom_next/choices/` | the build choices per architecture, device and model that the generator resolves |
| `corpus/` | every published model: header dumps, reviewed config and tokenizer (`headers/`), build settings (`models.json`), learned review data (`reviews.json`) |
| `hub/` | the published loom-fun packages (Loom 0.2.0), without weights |

The generator, overlays and choices started as a copy of [loom-skills](https://github.com/loom-fun/loom-skills) at tag
`sdk0.2.0-u5` (commit `33c407da`, MIT, see `LICENSE-loom-skills` and `THIRD_PARTY_NOTICES.md`). loom-next doesn't depend
on loom-skills; all changes are made here.
