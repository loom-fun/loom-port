# The 52-model evaluation

Does the generator, on its own, produce the packages loom-fun published? Each of the 52 GGUF models published on
[huggingface.co/loom-fun](https://huggingface.co/loom-fun) is rebuilt from its GGUF header, with no LLM and no
per-model config, and its kernels are compared with the published package.

loom-fun publishes 53 packages. The 53rd, amd-Qwen3.8-27B-Quark-AWQ-MXFP4, is built from a safetensors checkpoint
rather than a GGUF, so it isn't part of the corpus.

## Results

| outcome | models |
|---|---|
| **Identical to the published package** | **52/52** |
| `port` would stop for a review, judged as if the model were new | 9 |
| Not identical and not stopped (silently wrong) | **0** |

### Why `port` would stop on 9 of them

`port` stops when a model needs a kernel that no other published package has, or when the generator warns that it is
guessing. To judge this fairly, each model is checked against the other 51, as if it were new. All 9 stops are kernels
the other 51 packages lack, and 8 of them are the only published model of their architecture:

* **The only model of their architecture:** Flint, Muse-Glimmer, gpt-oss-20b, LFM2.5-24B, Laguna, Mellum, gemma-3-1b
  and Qwen2.5-VL-7B.
* **MiniCPM-V-4.7:** its header declares a multimodal RoPE section order (`zyxt`) that no other model has. The generator
  doesn't implement that order, so it uses plain RoPE, which is exact for text. The published package also ships
  without vision.

None of the 52 trips a generator warning.

### What a package's config still differs in

Six packages are identical in every kernel, yet their published `llm_config.json` has keys the generator doesn't write.
None of these keys changes a kernel:

* **gemma-4-E2B (`rdna4_f16_ffn`) and Muse-Glimmer (`gemm_n_fastest`):** speed settings measured on those two models.
  They are now tuning choices in `loom_next/choices/model/<slug>/scope.json`, so the build still applies them. Glimmer's
  `post_norm_eps` is the generator's default value written out.
* **Nemotron-3.5-Bolt (`context_length`):** the header says 65536 and the package serves 131072. The served context is
  a build setting (`corpus/models.json`), not a header fact.
* **The two Ornith-1.5 MoE models (`mtp`):** their GGUFs do have MTP layers, which the generator records. The published
  packages draft with DFlash instead, and the drafter is a build input.
* **Qwen3.8-Flash-Next (`catalog`, `serve`, `mtp`, `mrope`):** a hand-written catalog package. `catalog.py` writes these
  keys from the overlay's `catalog/catalog.json` during the build.

## Where the generator's config came from

These packages were first published by an AI agent that ran the generator, reviewed its draft config and corrected it.
Those corrections are now part of the generator itself:

| correction | models | where it lives now |
|---|---|---|
| multimodal RoPE (`mrope`) from `rope.dimension_sections` | 17 | `inspect_gguf.py` (interleaved except for qwen2vl, as in llama.cpp) |
| Qwen3-Instruct-2507: thinking never | 2 | `inspect_gguf.py`, from the GGUF's `general.finetune` |
| Flint: the turn openers end a reply | 1 | the flint overlay |
| Muse-Glimmer's ATEM chat block | 1 | the glimmer overlay (`chat/atem.json`, verified against the template) |
| the speed settings of gemma-4-E2B and Muse-Glimmer | 2 | `loom_next/choices/model/<slug>/` |
| the RoPE type of qwen2vl, qwen3vl, muse-glimmer, lfm2moe and lfm3, and Gemma 4's head_dim 512 | 14 | `inspect_gguf.py` and the overlays no longer warn about them |

Before this, loom-next learned the corrections from the published configs and replayed them. Each model was hidden in
turn, with the rules learned from the other 51: 46/52 came out identical, and the other 6 were flagged before building.

## How "identical" is measured

Every `.loom` file in a package is split into blocks: kernels, functions, templates and command programs. Comments
and blank lines are removed, and each block is hashed. Two packages are identical when they contain the same set of
block hashes.

This comparison skips some parts of a package: `global.rodata` blocks (constant data, such as chat-template strings),
`config.def` blocks, and non-`.loom` files such as JSON metadata.

## Limits

* **This is a regression check, not a test on unseen models.** The generator now contains corrections taken from
  these 52 packages, so reproducing them shows that it does what was published, not that it generalizes. For models
  nobody has published, see the [Strix Halo test](halo-test.md).
* **Matching is not running.** None of the 52 was run on a GPU here. They are trusted because their kernels are the same
  as packages already validated on hardware.
* **Each model keeps its original deployment settings.** The evaluation gives each model its published build settings
  (context, memory pool, prefill size), its drafter for speculative decoding, its vision projector and its model id.
  The `port` command doesn't have these: it copies settings from the most similar published model and builds **without
  a drafter**. A `port` output can therefore have different kernels, and slower decoding, than the published package.
* **Version.** Results are for the generator copied from `loom-skills` tag `sdk0.2.0-u5` (commit `33c407da`, now
  `loom_next/generator/`) and `hrx-loom` 0.2.0, the version loom-fun's models target.

## Timing

Measured on one desktop (32-thread CPU, Windows), with no GPU involved.

* **One `port`: about 45 s.** That covers reading the header over HTTP, building with the generator and comparing
  every kernel with the published packages.
* **`triage` alone: about 17 s** for a Hugging Face repo, or about 12 s for a published model.
* **The full evaluation: under 3 minutes (163 s).** It runs 52 builds, 30 at a time. Sharing the CPU slows each build
  to a median of 38 s (22 s to 128 s).

## Reproduce it

From the repo root (see the [setup](../README.md#setup)):

```bash
python -m loom_next evaluate
```

It ends with:

```
generator alone, identical to the published package: 52/52
port would stop for a review, judged as if new: 9/52 (0 of them not identical)
not identical and not stopped (silently wrong): 0
time: 52 builds in 163 s wall clock (30 jobs); per model median 38 s, min 22 s, max 128 s
```

`--slugs A,B` rebuilds only some models, and `--jobs N` sets the parallelism. Per-model results are written to
`evaluate_out/evaluate.json`.
