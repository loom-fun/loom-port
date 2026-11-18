# The 46/52 experiment

Can the tool rebuild a model it has never seen? To find out, each of the 52 GGUF models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) was hidden in turn and rebuilt using only what the tool
learned from the other 51. The rebuilt package was then compared with the published one.

loom-fun publishes 53 packages. The 53rd, amd-Qwen3.8-27B-Quark-AWQ-MXFP4, is built from a safetensors checkpoint
rather than a GGUF, so it isn't part of the corpus.

## Results

| outcome | models | what it means |
|---|---|---|
| **Fully automatic** | **31** | the tool finished on its own, and the result matched the published package |
| **Correct, but asked for a check** | 15 | the result also matched, but a safety check fired, so the tool would have stopped for a review that turned out to be unnecessary |
| **Needed real work** | 6 | the result would have been wrong, and the tool flagged all 6 before building |
| **Silently wrong** | **0** | |

So **46/52 came out right** (31 + 15), and every model that came out wrong was flagged in advance.

As a sanity check, each model was also rebuilt from its own published config, which tests whether the generator is
deterministic. That matched in 52/52 cases.

### Why the 15 stopped

The safety checks are deliberately cautious. A false alarm costs one review, while a silent miss would ship a broken
package.

* 10 tripped a generator warning that the architecture's overlay already handles (for example "rope_type is a
  guess" or "head_dim 512").
* 6 are the only published model of their architecture, so with that model hidden, the architecture itself looks new.

(1 model is in both groups.)

### The 6 that needed real work

* 3 Qwen vision models needed the `mrope` setting.
* Flint is a new architecture.
* Muse-Glimmer has a chat template the generator could not turn into a chat block.
* gemma-4-E2B needed a speed setting (`rdna4_f16_ffn`). It was flagged, but by a generic "head_dim 512" warning
  that fires on every Gemma 4 model, not by anything specific to that setting.

## How "matched" is measured

Every `.loom` file in a package is split into blocks: kernels, functions, templates and command programs. Comments
and blank lines are removed, and each block is hashed. Two packages "match" when they contain the same set of block
hashes.

This comparison skips some parts of a package: `global.rodata` blocks (constant data, such as chat-template strings),
`config.def` blocks, and non-`.loom` files such as JSON metadata. Four models count as matching even though a few of
their config keys differ: Nemotron-3.5-Bolt (`context_length`), Qwen3.8-Flash-Next (`catalog`, `mtp`, `serve`), and
both Ornith-1.5 MoE models (`mtp`: the generator now detects their MTP layers, but the published packages draft with
DFlash instead, so the kernels are the same).

## Limits

* **Matching is not running.** None of the 46 was run on a GPU. They are trusted because their kernels are the same as
  packages already validated on hardware.
* **The experiment gives each model its original deployment settings.** During evaluation, each hidden model keeps its
  published build settings (context, memory pool, prefill size), its drafter for speculative decoding, its vision
  block, and its overlay. The `port` command doesn't have these: it copies settings from the most similar
  published model and builds **without a drafter**. A `port` output can therefore have different kernels, and slower
  decoding, than the published package. In a spot check of 5 models rebuilt the way `port` would, 1 still matched
  exactly and 4 differed, mostly because of the missing drafter kernels.
* **The generator isn't hidden.** The generator's overlays were written while porting specific models. About 6 of
  the 46 are the only published model of their architecture. Counting only architectures with at least two published
  models gives roughly 40.
* **52 models is a small corpus.** Rule support is thin, and the accuracy should be measured again as the hub grows.
* **Version.** Results are for the generator copied from `loom-skills` tag `sdk0.2.0-u5` (commit `33c407da`, now
  `loom_next/generator/`) and `hrx-loom` 0.2.0,
  the version loom-fun's models target. With the previous generator (`8467b588`, `hrx-loom` 0.1.0) and the 51 packages
  published then, the result was 45/51 with the same 6 flagged.

## Why this approach

Other ways of reusing the hub were measured before settling on this one, on the 51 packages published for
`hrx-loom` 0.1.0. Their code is not kept in this repo.

| idea | result |
|---|---|
| Splice published kernel text into new models | 83% of kernels already exist as-is, but sizes are baked into them, so splicing doesn't produce a new package |
| Learn each kernel's numbers as formulas of the config | +1%: the numbers come from generator logic, not simple formulas |
| Copy the closest sibling's config | 25/51 correct: too coarse |
| Run the generator on the raw header, with no corrections | 20/51 correct: the reviewer's corrections matter |
| **Header + learned corrections + safety checks (this repo)** | **45/51 correct (46/52 on 0.2.0), the other 6 flagged in advance** |

## Timing

Measured on one desktop (32-thread CPU, Windows), with no GPU involved.

* **One `port`: about 45 s.** That covers reading the header over HTTP, applying the learned corrections, building with
  the generator (about 15 s) and comparing every kernel with the published packages.
* **`triage` alone: about 17 s** for a Hugging Face repo, or about 12 s for a published model.
* **The full experiment: about 4 minutes (248 s).** It runs 104 builds (each model twice: control and learned), 30 at a
  time. Sharing the CPU slows each build to a median of 44 s (25 s to 139 s), but the batch averages under 5 s per
  model.

## Reproduce it

From `loom_next/` (see the [setup](../README.md#setup)):

```bash
python -m loom_next evaluate
```

It ends with:

```
control (own reviewed config) identical to published: 52/52
learned review, no LLM: identical to published 46/52, reproduces the control 46/52; of the rest, flagged before building 6/6
reproduced but flagged anyway (port would have stopped for a review): 15
time: 52 models x 2 builds in 248 s wall clock (30 jobs); learned build per model median 44 s, min 25 s, max 139 s
```

`--slugs A,B` rebuilds only some models, and `--jobs N` sets the parallelism. Per-model results are written to
`evaluate_out/evaluate.json`.
