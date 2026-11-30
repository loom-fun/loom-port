# The reference-set evaluation

The reference set is the 44 models of `loom_port/support.json` (their test data is in `corpus/`): every one was run on
a GPU and passed the kernel tests and gates. It is different from the target set, the popular Hugging Face models
loom-port aims to cover (see [Two sets of models](guide.md#two-sets-of-models)). This page is about the reference
set: it checks that the generator still builds each reference model exactly as validated. It doesn't measure coverage
of new models.

`evaluate` rebuilds every model of the reference set, `loom_port/support.json`, the one list that `port` also reads:
25 packages published on [huggingface.co/loom-fun](https://huggingface.co/loom-fun), and 19 ports loom-port validated
on hardware itself (`record`). Each is rebuilt from its GGUF header with no LLM, and its kernels are compared with the
validated package. The results below are for the 25 published models; the 19 others are
[further down](#the-ports-loom-port-validated).

### Why 44

The set is kept small: one model per architecture, plus another only where it reaches generator code or kernels the
others don't. It was cut from 70 to 43 by measuring, for every model's build (with every validated input and as `port`
builds), the branches of `loom_port/generator/` it runs and the kernel families of its package (block names with the
numbers left out). The 43 reached all 22,374 branches and 1,105 kernel families the 70 did, and `gemma-3-4b-it` was
added for linear RoPE scaling. The 27 dropped were mostly
other sizes of qwen3, qwen35, qwen2 and gemma4 models. Judged against the 300 loom-draft models
(`tests/models300.json`), `port` stops on none of them either way. What the smaller set gives up: kernels specialized to
a dropped model's dimensions are no longer compared exactly, and a target model has fewer of its requirements matched
by a validated model exactly (87 % on average, against 93 %) and more re-specialized from one.

The drafters loom-fun measured for the dropped models stay in `loom_port/drafters.json`, which `port` reads by GGUF
repo.

loom-fun publishes more packages than these 25. amd-Qwen3.8-27B-Quark-AWQ-MXFP4 is built from a safetensors checkpoint
rather than a GGUF, so it isn't part of the corpus. gemma-4-E2B-it's reference is no longer its loom-fun package but
the port loom-port validated with the shared-KV layers pruned on prefill, and gemma-3-1b-it's is the port validated
with sandwich post-norms at `rms_eps` ([below](#the-ports-loom-port-validated)).

## Results

By default `evaluate` builds each model exactly as `port` would: from its GGUF and mmproj headers and the added tokens
of its GGUF vocabulary, with build.py's default settings at the default device's memory budget, the drafter
`loom_port/drafters.json` records for its GGUF repo and no per-model tuning. `--use` gives back some of the published
package's own inputs. Adding them one at a time shows what each one accounts for:

| published inputs given back (`--use`) | kernels identical | `model.json` presets identical |
|---|---|---|
| none: exactly what `port` builds | 19/25 | 1/25 |
| `tuning` | 22/25 | 22/25 |
| `tuning,build` | **25/25** | **25/25** |
| `all` (also the published drafter block, vision block, model id and tokenizer) | 25/25 | 25/25 |

Every difference at every step is explained by an input the build didn't get: none is unexplained. The vision block
`add_vision.py` derives from the mmproj header, the model id derived from the repo name and the added tokens read
from the GGUF never cost a match.

| | models |
|---|---|
| `port` would stop for a review, judged as if the model were new | 17 |
| Not identical and not stopped, with an input `port` doesn't have as the reason | 2 (none without one) |

### What the published inputs are

* **The drafter: no longer a missing input.** Most published packages decode speculatively with a drafter: a DFlash
  model from another Hugging Face repo, a Gemma 4 assistant, or the GGUF's own MTP block, at a depth and gates an
  optimizer measured on hardware (`llm_config.json` `drafter.tuned`). Some were measured faster with none, which turns
  off the GGUF's MTP block. `drafters --import-corpus` copies each published choice into `loom_port/drafters.json`,
  keyed by the GGUF repo, and `port` builds with it. It accounts for 6 models' kernels: without it `port` matched
  13/25. `--use drafter` gives the published block back instead, with the same result.
* **Measured tuning (3 models' kernels, 21 models' presets).** `loom_port/choices/model/<slug>/` and the devices'
  `results.json` hold values measured on hardware for one model, matched by its slug. They change the kernels of
  Qwen2.5-0.5B, Qwen3.8-27B and Muse-Glimmer (GEMM tiles, split attention, the gated delta-net chunking). They also produce the per-GPU presets: an R9700 preset whose prefill chunk was
  measured, and the 16 GB and 890M presets, whose contexts were measured on those GPUs. A model ported by `port` has
  none of this data, so it gets the generic kernels and only the R9700 presets the fit computes.
* **Build settings (3 models).** With build.py's defaults at 75 GiB (60 % of a 128 GB Strix Halo's RAM,
  `build_memory_gib` in its `device.json`), 22 of the 25 published context, pool and prefill settings come out as
  published. The other three were set by hand: Nemotron-3.5-Bolt serves 131072 tokens where its header says 65536,
  Ornith-1.5-122B was sized for a larger budget (75 GiB fits only a 4096-token context), and gemma-4-26B-A4B-it-qat is
  a few percent off the 75 GiB fit.

### Why `port` would stop on 17 of them

`port` stops when a model needs something no other validated model has (`loom_port/support.json`), or when the
generator warns that it is guessing. To judge this fairly, each model is checked against the other 43 reference
models, as if it were new. All 17 stops are units the others lack:

* **The only reference model of their architecture (14):** Flint, Muse-Glimmer, gpt-oss-20b, LFM2.5-24B, LFM3-Omni,
  Laguna, Mellum, Qwen2.5-VL-7B, Qwen2.5-0.5B, Qwen3-4B-Instruct-2507, Qwen3-Coder-30B-A3B, Qwen3-VL-4B,
  Llama-3.2-3B and Spark-X2.6. With one model per architecture, this is the reference set working as intended.
* **Qwen3.8-27B:** the only one whose GGUF keeps its MTP block as `nextn` tensors.
* **gemma-4-26B-A4B-it-qat:** the only one with Q4_0 experts of its shapes.
* **MiniCPM-V-4.7:** its header declares a multimodal RoPE section order (`zyxt`) that no other model has. The generator
  doesn't implement that order, so it uses plain RoPE, which is exact for text. The published package also ships
  without vision.

None of the 25 trips a generator warning.

### What a package's config still differs in

With every published input given back, four packages are identical in every kernel, yet their published
`llm_config.json` has keys the generator doesn't write. None of these keys changes a kernel:

* **Muse-Glimmer (`gemm_n_fastest`):** a speed setting measured on that model. It is now a tuning choice in
  `loom_port/choices/model/<slug>/scope.json`, so a build with the model's slug still applies it.
* **Nemotron-3.5-Bolt (`context_length`):** the header says 65536 and the package serves 131072. The served context is
  a build setting (`loom_port/support.json`), not a header fact.
* **Ornith-1.5-122B (`mtp`):** its GGUF does have MTP layers, which the generator records. The published package drafts
  with DFlash instead, which `drafters.json` records.
* **Qwen3.8-Flash-Next (`catalog`, `serve`, `mtp`, `mrope`):** a hand-written catalog package. `catalog.py` writes these
  keys from `loom_port/catalogs/qwen4exp/catalog/catalog.json` during the build.

### The per-GPU presets

A published `model.json` has its default preset (`chat`, sized for Strix Halo) and, where a GPU needs other settings,
a preset for that GPU: `chat-r9700` on 15 published models, `chat-16gb` on 13, `chat-gfx1152` on 2 and `chat-gfx1150`
on 1. The generator's `presets.py` writes them, from where each device node says (`preset_from` in its `device.json`):

* **R9700 (`fit`): computed.** The KV positions left in the R9700's 34 GB after the weights, the largest program's
  scratch at the preset's prefill chunk, the recurrent state, 0.65 × the vision projector and 2 GB of headroom. The
  preset serves that context when the native one doesn't fit. The R9700 is served with fixed backing, so the pool is
  also capped to it. The model's `exec.*` choices for the device go on top (a smaller prefill chunk, a smaller cache
  target, a measured context limit).
* **16 GB gfx1201 class and Radeon 890M (`results`): measured.** The context one request reached on an RX 9070 XT, or on
  an HP OmniBook's 890M, is data, in `results.json` next to the device's `device.json`. A model with no entry there
  gets no preset for that GPU: every model `port` builds, until it is measured.

Two kinds of values were not derivable and are recorded as data:

* **R9700 limits** (Laguna-XS-2.1 and gemma-4-31B among the reference models): their published R9700 context counted
  2 GiB more resident memory than the package's sizing. That is hrx-loom 0.2's default prefix-cache target, which
  fixed backing allocates eagerly. Counting it for every model instead matched only 37 of the 52 GGUF packages loom-fun
  had published, so these are `exec.context_cap` rules in `loom_port/choices/model/<slug>/`.
* **Nemotron-3.5-Bolt's 16 GB prefill chunk** (1024, against 2048 in its default preset): an `execution` override in
  its `results.json` entry.

## The ports loom-port validated

Nineteen models were ported with `port` (all but gemma-4-E2B-it, gemma-3-1b-it and gemma-3-4b-it with `--unvalidated`),
run on a Strix Halo (gfx1151) and recorded once their kernel tests and gates passed:

* LFM2-1.2B, granite-4.1-3b, Ministral-3-3B-Instruct-2512 and Qwen3-VL-30B-A3B-Instruct.
* GLM-4-9B-0414, SmolLM3-3B, granite-3.1-1b-a400m-instruct, gemma-2-9b-it, gemma-2-27b-it, Phi-4-mini-instruct and
  Phi-3.5-mini-instruct.
* Qwen3.5-2B-Wolof-Instruct-v1, a qwen35 finetune whose gated delta-net layers store fused input projections
  (`attn_qkv_gate`, `ssm_beta_alpha`).
* NVIDIA-Nemotron-3-Nano-30B-A3B, a nemotron_h_moe hybrid of Mamba2, attention-only and MoE-only blocks (relu²
  experts and shared expert, sigmoid routing with a selection bias).
* DeepSeek-Coder-V2-Lite-Instruct, a deepseek2 model: multi-head latent attention (served as attention over heads
  padded to 256) and 64-expert MoE with two shared experts. Its gates ran on a package sized to the memory the
  test machine had free (another server held about 20 GB), the same kernels as the recorded default build.
* Inkling-2-Mini, in two GGUF layouts (inkling2, and unsloth's inkling2_loop).
* gemma-4-E2B-it, which replaced its loom-fun package as the reference when the gemma4 scope turned on
  `prefill.prune_shared` for every shared-KV model: its prefill is 2.0-2.4x the published package's on Strix Halo,
  with the same greedy text. It is recorded as `port` builds it, without the published package's R9700 and 16 GB tuning.
* gemma-3-1b-it and gemma-3-4b-it: gemma-3-1b-it replaced its loom-fun package once `inspect_gguf.py` set
  `post_norm_eps = rms_eps` for `gemma3` (matching llama.cpp's `build_norm`), and gemma-3-4b-it validated linear RoPE
  scaling x8 on global layers alongside unscaled sliding-window layers out to 35k tokens.

`evaluate` compares each with the package that passed, rebuilt with `port` at the commit that recorded it: its
`llm_config.json` is the one recorded then, key for key.

| validated inputs given back (`--use`) | kernels identical | `model.json` presets identical |
|---|---|---|
| none: exactly what `port` builds today | 13/19 | 14/19 |
| `tuning,build` | 17/19 | 17/19 |
| `all` | **19/19** | **19/19** |

Each difference is an input `port` no longer has. Five were built with other build settings than build.py's defaults
(LFM2-1.2B, granite-4.1-3b, Ministral-3-3B and both Inkling-2-Mini layouts). Inkling-2-Mini also drafts with a DFlash
model `drafters.json` doesn't record. Qwen3-VL-30B was validated text-only, and `port` now derives a vision block from
its mmproj header.

Judged as if new, `port` would stop on 13 of them:

* 11 are the only validated model of their architecture: lfm2, granite, mistral3 (Ministral), qwen3vlmoe
  (Qwen3-VL-30B), glm4, smollm3, granitemoe, nemotron_h_moe, deepseek2, inkling2 and inkling2_loop.
* gemma-2-9b-it is the only one with an f16 head of its shape (`mv:f16:3584:256000`, its GGUF keeps the embeddings in
  f16).
* Qwen3.5-2B-Wolof is the only one with the fused gated delta-net projections.

The two phi3 models cover each other, the two gemma3 models cover each other, gemma-2-9b covers gemma-2-27b, and the
published Gemma 4 models cover gemma-4-E2B-it. With the 25 published models, that makes 30/44.

## What `port` reads

No published package. Its inputs:

* **The model's files:** the GGUF header (and the mmproj header) read over HTTP. The `tokenizer.json` is generated from
  the GGUF vocabulary as llama.cpp tokenizes (the rules of `llama-vocab.cpp` at the commit `loom_port/llama_vocab.json`
  pins), and cross-checked against the base model's `tokenizer.json` on Hugging Face, which is used instead where the
  GGUF does not record enough or can't be generated.
* **The generator:** `loom_port/generator/` (with the architecture's kit code), `loom_port/catalogs/`, `loom_port/choices/` (rules per architecture,
  facet and device; a model node only applies to the model whose slug it names), `loom_port/support.json`, the
  record of what was validated on hardware, and `loom_port/drafters.json`, the drafter measured for each GGUF repo.
  The support record is how `port` decides to stop; it holds requirement units (architectures, tensor roles, weight
  formats, metadata keys), not kernels.
* **The drafter's header:** for a model with a DFlash drafter or a Gemma 4 assistant in `drafters.json`, read over
  HTTP like the model's own. The package names the drafter file; its weights are fetched at serve time.

`port` works with `corpus/` deleted. When `corpus/` is there it also reports how many of its kernels are identical to
a validated package's, as information.

## Where the generator's config came from

loom-fun's packages were first published by an AI agent that ran the generator, reviewed its draft config and
corrected it. Those corrections are now part of the generator itself (the counts are of the 52 GGUF packages loom-fun
had published, before the reference set was cut to 43):

| correction | models | where it lives now |
|---|---|---|
| multimodal RoPE (`mrope`) from `rope.dimension_sections` | 17 | `inspect_gguf.py` (interleaved except for qwen2vl, as in llama.cpp) |
| Qwen3-Instruct-2507: thinking never | 2 | `inspect_gguf.py`, from the GGUF's `general.finetune` |
| Flint: the turn openers end a reply | 1 | the flint kit (`generator/kits.py`) |
| Muse-Glimmer's ATEM chat block | 1 | `generator/chat/atem.json` (glimmer kit, verified against the template) |
| the speed settings of gemma-4-E2B and Muse-Glimmer | 2 | `loom_port/choices/model/<slug>/` |
| the RoPE type of qwen2vl, qwen3vl, muse-glimmer, lfm2moe and lfm3, and Gemma 4's head_dim 512 | 14 | `inspect_gguf.py` no longer warns about them |

Before this, loom-port learned the corrections from the published configs and replayed them. Each model was hidden in
turn, with the rules learned from the other 51: 46/52 came out identical, and the other 6 were flagged before building.

## How "identical" is measured

Every `.loom` file in a package is split into blocks: kernels, functions, templates and command programs. Comments
and blank lines are removed, and each block is hashed. Two packages are identical when they contain the same set of
block hashes. A validated package's hashes and presets are saved in `corpus/headers/<slug>/expected.json.gz`: `record`
writes them for a port it records, and `support --refresh` reads them from the published packages on Hugging Face,
at the revision each `support.json` entry pins (`evidence.revision`). Two of those packages have been republished
since by a newer loom-skills generator (Qwen3.8-27B, gemma-4-26B-A4B-it-qat), so they are pinned to an earlier revision:
the one this generator reproduces.

This comparison skips some parts of a package: `global.rodata` blocks (constant data, such as chat-template strings),
and `config.def` blocks. Of the JSON metadata, only `model.json`'s `presets` block is compared, field by field and in
order. The `origins` references and `model.json.lock` come from loom-fun's publishing step, not from the generator.
The generator's `info.json` records only each GPU's `quick_start`; the gates and performance come from publishing.

## Limits

* **This is a regression check, not a test on unseen models.** The generator contains corrections taken from these
  packages, so reproducing them shows that it does what was published, not that it generalizes. For models nobody has
  published, see the [Strix Halo test](halo-test.md).
* **Matching is not running.** None of the published 25 was run on a GPU here. They are trusted because their kernels are the same
  as packages already validated on hardware.
* **What `port` gives up.** Without measured tuning its packages use the generic kernels and presets, and get no
  16 GB or 890M preset. A model whose GGUF repo isn't in `drafters.json` (any model loom-fun didn't publish, or
  another quantizer's repo of one it did) gets no measured drafter: only its MTP block if the GGUF has one, so it may
  decode more slowly than it could.
* **The drafters are looked up, not chosen.** `drafters.json` holds loom-fun's measured choice per GGUF repo. `port`
  doesn't search for or measure a drafter for a new model.
* **Version.** Results are for the generator copied from `loom-skills` tag `sdk0.2.0-u5` (commit `33c407da`, now
  `loom_port/generator/`) and `hrx-loom` 0.2.0, the version loom-fun's models target.

## Timing

Measured on one desktop (32-thread CPU, Windows), with no GPU involved.

* **One `port`: about 45 s.** That covers reading the header over HTTP and building with the generator.
* **`triage` alone: about 17 s** for a Hugging Face repo, or about 12 s for a published model.
* **The full evaluation: about 25 s.** It runs 44 builds, 30 at a time. Sharing the CPU slows each build to a median
  of about 10 s (6 s to 18 s).

## Reproduce it

From the repo root (see the [setup](guide.md#setup)):

```bash
python -m loom_port evaluate                          # as port builds: 32/44 (published 19/25, loom-port 13/19)
python -m loom_port evaluate --use tuning,build       # 42/44 (published 25/25, loom-port 17/19: Inkling-2-Mini's drafter, Qwen3-VL-30B's vision)
python -m loom_port evaluate --use all                # the regression check: 44/44
```

Each run ends with a summary like:

```
validated inputs given back: none (exactly what port builds)
generator alone, identical to the validated package: 32/44 (loom-fun 19/25, loom-port 13/19)
model.json presets (default + per device) identical to the validated ones: 15/44; of the 29 that differ, 29 were built from other inputs than the validated package; unexplained: []
port would stop for a review, judged as if new: 30/44 (10 of them not identical)
not identical and not stopped: 2, 2 of them built from other inputs than the validated package (drafter, build settings, tuning, vision); unexplained: []
```

`--slugs A,B` rebuilds only some models, and `--jobs N` sets the parallelism. Per-model results, with the inputs
each one lacked, are written to `evaluate_out/evaluate.json`.
