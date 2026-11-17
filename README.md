# loom-next

**Converted 45/51 models with no LLM in the loop.** Each of the 51 models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden from the corpus in turn and rebuilt using only
the other 50. In 45 cases the result was byte-identical to the package the normal, LLM-reviewed porting flow produced.
All 6 others were flagged as "needs an LLM" *before* building, so none was silently wrong.

## Overview
**Port models to Loom without an LLM, by learning from the models already published on
[loom-fun](https://huggingface.co/loom-fun).**

Normally, an AI agent ports each model to Loom from scratch. loom-next learns from past ports instead. If a new model
looks like ones already published, it builds the package automatically in under a minute. If not, it stops and lists
exactly what an LLM or a human needs to check.

> **Tested on all 51 published models**, each hidden in turn and rebuilt from the other 50: 30 converted fully
> automatically, 15 more came out right but stopped for a check, and the other 6 were flagged before building.
> None was silently wrong. [Details and limits →](docs/evaluation.md)

## How it works

The Loom porting kit (`loom-port-llm`) already generates a whole package, with thousands of kernels, from two inputs:
the model file's header and a short config. Most of that config comes straight from the header. The AI reviewer only
corrected a few settings, and the same corrections come up again and again.

So loom-next learns those corrections:

1. **Read the header.** It downloads only the first few MB of the GGUF, not the weights, and drafts a config with the
   kit.
2. **Apply past corrections.** If reviewers always made the same fix for this kind of model, it applies that fix.
3. **Stop when unsure.** If the model has anything the past ports never covered, it stops and prints a to-do list.
4. **Build and compare.** It builds the package with the kit and checks every kernel against the published packages.
   Kernels identical to published ones were already validated on hardware.

Example triage output:

```
== unsloth/Qwen3-32B-GGUF  (arch qwen3)
kernels : 79% already published, 21% re-specialized by the kit, 0% new
config  : kit starter inspect_gguf.py + 0 learned review rule(s) []
verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)
```

## How to run

### Setup

```bash
git clone https://github.com/danielholanda/loom-next && cd loom-next
git clone https://github.com/loom-fun/loom-skills
git -C loom-skills checkout 8467b588de4a94d9e97b7fe4f5f9d650ed8de28f
pip install gguf numpy huggingface_hub requests
cd loom_next
```

### Check a model (no build)

```bash
python loom_next.py triage unsloth/Qwen3-32B-GGUF
```

This shows how much is already done and whether an LLM is needed.

### Port a model

```bash
python loom_next.py port bartowski/Qwen2.5-3B-Instruct-GGUF --quant Q4_K_M
```

The package is written to `out/<repo>-loom`. Options:

* `--out DIR` sets the output folder.
* `--weights FILE.gguf` adds the real weights. Without it, the package contains a header-only placeholder.
* `--tokenizer FILE` uses a specific `tokenizer.json`. By default it is found automatically.

Packages are built without a drafter, so there is no speculative decoding.

### Port from GitHub Actions

```bash
gh workflow run port.yml -f checkpoint=bartowski/Qwen2.5-3B-Instruct-GGUF -f quant=Q4_K_M
```

You can also start it from the repo's *Actions* tab. The run uploads the package (without weights) and a report. If
the model needs a review, the run fails and the report explains why.

### Reproduce the 51-model test

```bash
python loom_next.py evaluate
```

This takes about 4 minutes on a 32-thread CPU. See [docs/evaluation.md](docs/evaluation.md).

## What's in the repo

| path | what it is |
|---|---|
| `loom_next/loom_next.py` | the commands: `triage`, `port`, `evaluate`, `corpus` |
| `loom_next/review_rules.py` | learning the corrections, and the safety checks |
| `loom_next/coverage.py` | the "N% already published" estimate |
| `loom_next/kit.py` | helpers for running the kit and comparing kernels |
| `loom_next/corpus.json` | past review data from every published model |
| `hub/` | the 51 published loom-fun packages, without weights |
