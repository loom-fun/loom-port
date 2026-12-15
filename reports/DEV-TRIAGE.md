# `loom-port` Conversion Analysis & Developer Triage (Top 500 Sweep v3)

> Read-only sweep of the **top 500 non-skipped Hugging Face LLM GGUF repositories** (`sort=downloads`) through `loom-port 0.2.0.dev0` (nightly wheel built from `bbb57cc`, [run 49459888661](https://github.com/loom-fun/loom-port/actions/runs/49459888661), wheel sha256 `44727c9fd1bb…`) with sweep scripts from `main` `20cad5a`. Run date `2026-12-15` on `daniel-halo` (Strix Halo, `gfx1151`). Zero uploads.

## Key Takeaways

1. **Coverage is unchanged at 236 / 500 (47.2%)**, covering 124.67M downloads (37.6% of the cohort). This is expected: the `loom-port` binary has no source changes since v2, and the sweep confirms it is deterministic. All 476 checkpoints present in both runs got **exactly the same result and the same error string**, with no newly converted models, no regressions, and no changed rejections.
2. **The explicit `--platform=amdgpu:gfx1151` now passed by `loom_draft.export_package` changed nothing** on this box. Auto-detection already picked `gfx1151`.
3. **Churn is pure Hub drift.** 24 `MaziyarPanahi/*` repos from v2's tail (ranks 606–650) fell just below this run's ~75.5K-download cutoff; they are still public. They were replaced by 24 new entrants (11 converted, 13 unsupported). Nine new pre-export skips (oversized `DeepSeek-V4-Flash`, `Qwen3-235B`, `gpt-oss-120b`, `Qwen3.8-Flash-Next` repos, and `ngram`/LoRA/non-LLM repos with no matching quant) pushed the scan from 650 to 655 repos.
4. **Two architectures account for half of all unsupported downloads.** `qwen4exp` converts 0 / 57 (86.6M downloads) and `inkling2_loop` converts 0 / 18 (19.2M downloads). Together they are 105.8M of the 207.2M unsupported downloads.
5. **`qwen4exp` `token_embd.weight` is rejected in every encoding seen**: q4_K (22), iq4_NL (9), q5_K (4), q6_K (2), bf16 (1), and even f16 (1). This points at missing role or storage support for the Qwen4Exp embedding schema, not at a missing quant kernel. Supporting it would unblock 39 repos and 62.5M downloads on its own. The next blocker behind it is `output_hc_down.weight` (9 repos, mostly bf16).
6. **`IQ2_S` is a hard wall.** All 14 `IQ2_S` picks (the size-aware fallback for 70–130B models) fail in the bounded GGUF header read with `unsupported GGUF tensor encoding`, along with 6 `IQ3_S` and 1 `IQ4_XS` pick. Five of the 13 new unsupported entrants are `IQ2_S`.

## Outcome

| Metric | v3 (this run) | v2 (2026-12-14) | Change |
| --- | ---: | ---: | ---: |
| Converted | **236 / 500 (47.2%)** | 236 / 500 (47.2%) | +0 |
| Unsupported by `loom-port` | **264** | 264 | +0 |
| Sweep errors | 0 | 0 | |
| Hub repos scanned to reach 500 attempts | 655 | 650 | +5 |
| Skipped before export | 155 | 150 | +5 |
| Downloads covered by converted models | 124.67M (37.6%) | 123.26M | |
| Wall time (8 workers) | 540s | 517s | |
| Header-only bytes fetched | 6.08 GiB | 5.95 GiB | |

Datasets:
- All 500 attempted checkpoints, every cell populated, with a `v2_state` column: [`reports/top500-v3-attempted.csv`](top500-v3-attempted.csv)
- All 155 skipped candidates: [`reports/top500-v3-skipped.csv`](top500-v3-skipped.csv)
- Machine-readable diagnostics for all 264 unsupported models: [`reports/unsupported-diagnostics.jsonl`](unsupported-diagnostics.jsonl)

Each grouped `.log` file contains, for every failing model in that category: the Hugging Face repo, revision, GGUF file/split count, quant, size and context; a repro command; the complete `loom-port` stdout/stderr; a `loom-model-inspect --catalog` summary (encoding histogram, tensors named by the error, global and `blk.0` tensors); GGUF architecture and tokenizer metadata; the offending `tokenizer.chat_template` lines when the chat template compiler rejected it; and the model's v2 result.

---

## Changes Since v2 (Per Checkpoint)

| v2 result → v3 result | Checkpoints |
| --- | ---: |
| `unsupported` → `unsupported` | 251 |
| `converted` → `converted` | 225 |
| `new` → `unsupported` | 13 |
| `new` → `converted` | 11 |
| v2 attempts no longer in the v3 top 500 | 24 |

### New entrants (24 not seen in v2: 13 unsupported, 11 converted)

| Hub # | Checkpoint | Downloads | Arch | Quant | v3 result |
| ---: | --- | ---: | --- | --- | --- |
| 397 | [`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF) | 150.4K | `qwen4exp` | `Q4_K_M` | `PLE physical table does not contain every logical hash row` |
| 477 | [`tripolskypetr/Qwen3.5-Uncensored-Aggressive-GGUF`](https://huggingface.co/tripolskypetr/Qwen3.5-Uncensored-Aggressive-GGUF) | 114.7K | `qwen35` | `Q4_K_M` | converted |
| 508 | [`ego-ai/Gemma-4-31B-Persona-Voice-GGUF`](https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF) | 106.4K | `gemma4` | `Q4_K_M` | converted |
| 602 | [`llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF`](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF) | 83.7K | `qwen35moe` | `Q4_K_M` | `tokenizer.chat_template:152:12: tagged source contains an unsupported structural capture` |
| 619 | [`ggml-org/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF) | 81.1K | `gemma4` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gemma4/<missing>'; supply --tokenizer` |
| 623 | [`mradermacher/Qwen4-35B-A3B-RP-Uncensored-i1-GGUF`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-RP-Uncensored-i1-GGUF) | 79.9K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 626 | [`Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF`](https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF) | 79.6K | `qwen35` | `Q4_K_M` | converted |
| 627 | [`Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF`](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF) | 79.5K | `inkling2_loop` | `IQ3_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 628 | [`mistralai/Ministral-3-3B-Instruct-2512-GGUF`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) | 79.0K | `mistral3` | `Q4_K_M` | converted |
| 630 | [`mradermacher/Laguna-S-2.1-Heretic-i1-GGUF`](https://huggingface.co/mradermacher/Laguna-S-2.1-Heretic-i1-GGUF) | 78.8K | `laguna` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 632 | [`unsloth/Llama-3.2-1B-Instruct-GGUF`](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF) | 78.7K | `llama` | `UD-Q4_K_XL` | converted |
| 633 | [`mradermacher/Laguna-S-2.1-Uncensored-i1-GGUF`](https://huggingface.co/mradermacher/Laguna-S-2.1-Uncensored-i1-GGUF) | 78.3K | `laguna` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 634 | [`unsloth/flint-v1.1-GGUF`](https://huggingface.co/unsloth/flint-v1.1-GGUF) | 78.3K | `flint` | `UD-Q4_K_XL` | converted |
| 636 | [`mradermacher/Ising-Calibration-1.5-31B-BF16-i1-GGUF`](https://huggingface.co/mradermacher/Ising-Calibration-1.5-31B-BF16-i1-GGUF) | 78.2K | `gemma4` | `Q4_K_M` | converted |
| 637 | [`RadixArk/DaisyRose-27B-GGUF`](https://huggingface.co/RadixArk/DaisyRose-27B-GGUF) | 78.1K | `qwen35` | `Q4_K_XL` | converted |
| 640 | [`KRAFTON/Raon-1-mini-gguf`](https://huggingface.co/KRAFTON/Raon-1-mini-gguf) | 77.6K | `raon1` | `Q4_K_M` | `unsupported architecture: raon1` |
| 641 | [`mradermacher/Qwen3.5-122B-A10B-abliterated-v1-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-122B-A10B-abliterated-v1-i1-GGUF) | 77.4K | `qwen35moe` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 642 | [`mradermacher/Qwen3.5-text-9B-NSFW-RP-RolePlay-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-text-9B-NSFW-RP-RolePlay-GGUF) | 77.3K | `qwen35` | `Q4_K_M` | converted |
| 647 | [`SassyDiffusion/Qwen3.6-35B-A3B-heretic-MTP-GGUF`](https://huggingface.co/SassyDiffusion/Qwen3.6-35B-A3B-heretic-MTP-GGUF) | 77.0K | `qwen35moe` | `Q4_K_XL` | `qwen35moe capability: layer 39 expert_gate unsupported encoding 13` |
| 648 | [`benthecarman/Inkling-2-Mini-uncensored-GGUF`](https://huggingface.co/benthecarman/Inkling-2-Mini-uncensored-GGUF) | 76.6K | `inkling2_loop` | `Q4_K_M` | `unsupported configuration token/context capacities` |
| 649 | [`bartowski/TheDrummer_Behemoth-128B-v3-GGUF`](https://huggingface.co/bartowski/TheDrummer_Behemoth-128B-v3-GGUF) | 76.4K | `llama` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 651 | [`JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF) | 76.2K | `mellum` | `Q4_K_M` | converted |
| 652 | [`TheBloke/Mistral-7B-Instruct-v0.2-GGUF`](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF) | 75.9K | `llama` | `Q4_K_M` | converted |
| 654 | [`mradermacher/Mistral-Small-4-119B-2603-i1-GGUF`](https://huggingface.co/mradermacher/Mistral-Small-4-119B-2603-i1-GGUF) | 75.5K | `mistral4` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |

---

## Failure Categories Ordered by Download Impact

| Priority | Category | Repos | v2 Repos | Downloads | Diagnostic Log File | Top Specific Error Buckets |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | **Qwen4Exp tensor rank / storage / schema** | 53 | 52 | 86.15M | [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log) | `unsupported tensor rank or storage for role: token_embd.weight` (39), `unsupported tensor rank or storage for role: output_hc_down.weight` (9), `unsupported tensor rank or storage for role: per_layer_token_embd.weight` (1) |
| 2 | **Tensor encoding / MoE / embedding** | 52 | 45 | 30.89M | [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` (21), `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` (3), `qwen3next capability: layer 0 shared_gate unsupported encoding 8` (3) |
| 3 | **Unsupported GGUF architecture** | 44 | 43 | 27.16M | [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log) | `unsupported architecture: dflash` (5), `unsupported architecture: strata-ple` (3), `unsupported architecture: bert` (3) |
| 4 | **Context / prefill / loop capacity (Inkling2)** | 17 | 16 | 18.84M | [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log) | `unsupported configuration token/context capacities` (15), `unsupported format or context/prefill capacities` (1), `unsupported varying Inkling loop` (1) |
| 5 | **Chat template compiler rejection** | 32 | 34 | 14.48M | [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log) | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` (6), `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` (3), `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` (3) |
| 6 | **Kernel template selection (select-templates)** | 11 | 11 | 11.62M | [`reports/logs/07-kernel-template-selection.log`](logs/07-kernel-template-selection.log) | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` (11) |
| 7 | **Missing required tensor / metadata** | 6 | 7 | 8.24M | [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log) | `missing required tensor: blk.0.attn_qkv.weight` (3), `missing required tensor: blk.15.attn_k.weight` (1), `missing required tensor: blk.24.attn_k.weight` (1) |
| 8 | **Tokenizer / EOS policy mismatch** | 31 | 37 | 6.96M | [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log) | `publication disagrees with declared EOS identity for selected layout` (14), `publication requires <\|endoftext\|>` (5), `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama-bpe'; supply --tokenizer` (2) |
| 9 | **Decoder geometry / rotary policy** | 8 | 10 | 1.43M | [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log) | `unsupported decoder geometry or rotary policy` (6), `unsupported architecture feature: glm4.rope.dimension_sections` (1), `unsupported LongRoPE factor geometry` (1) |
| 10 | **Other admission checks** | 10 | 9 | 1.40M | [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log) | `unsupported architecture feature: qwen3.pooling_type` (2), `inconsistent Qwen numerical or unsupported rotary facts` (2), `PLE physical table does not contain every logical hash row` (2) |
| | **Total** | **264** | **264** | **207.16M** | 10 grouped log files | |

---

## Per-Category Detail

Engineering notes from the full logs and catalogs:

- **Kernel template selection:** the last line reads `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected`, but the full output shows both `<llm.projection.project_packed>` and `<loom_port.qwen.output_encoding>` rejecting. All 11 are `qwen35` models whose output head (`output.weight`, or tied `token_embd.weight`) uses an encoding the output-encoding family does not cover: `q4_K` (6), `bf16` (4), `q5_K` (4), `q1_0` (4, the Bonsai repos). Counts are tensor occurrences, so some models contribute both an `output.weight` and a `token_embd.weight` entry.
- **Tensor encoding / MoE:** besides the 22 header-read encoding failures, 16 `qwen35moe`/`qwen3next` repos are rejected by MoE capability checks on expert/shared gate and expert-down tensors: encoding 13 / `q5_K` (9 repos), encoding 8 / `q8_0` (6), encoding 22 (1). `gemma4` rejects `blk.*.ffn_down_exps.weight` (the `gemma-4-26B-A4B` MoE) and `per_layer_token_embd.weight` (PLE).
- **Chat templates:** 32 rejections, all with the offending Jinja lines embedded in the log. The repeated-semantic-sequence check on `gemma4` and `qwen35` fine-tunes and the mutable count-derived alias check are the most common.
- **Tokenizer / EOS:** 14 `publication disagrees with declared EOS identity` (`llama`/`qwen2`/`phi3`); 10 `cannot reconstruct GGUF tokenizer` across `gpt2/llama-bpe`, `llama/default`, `gemma4/<missing>`, `gpt2/minicpm5`, `gpt2/tekken`, `gpt2/llama4` and `gpt2/<missing>` pre-tokenizers; 5 Granite repos requiring `<|endoftext|>`. The net drop of six versus v2 is seven `MaziyarPanahi` tail repos leaving the cohort, offset by one new entrant (`ggml-org/medgemma-2-26B-A4B-it-GGUF`).
- **Noise worth filtering:** `ggml-org-dev/test-model-router-download` and `ggml-org/models-moved` are test/placeholder repos; `bert`, `t5encoder`, `strata-embd` and `qwen3.pooling_type` are encoders or embedding models that `draft_sync.is_llm_model` still admits.

### 1. Qwen4Exp tensor rank / storage / schema (`53` repos · `86.15M` downloads)
- **Log:** [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log)
- **Architectures:** `qwen4exp` (53)
- **Error buckets:**
  - `unsupported tensor rank or storage for role: token_embd.weight` — 39 repo(s), 62.48M downloads
  - `unsupported tensor rank or storage for role: per_layer_token_embd.weight` — 1 repo(s), 12.12M downloads
  - `unsupported tensor rank or storage for role: output_hc_down.weight` — 9 repo(s), 6.98M downloads
  - `missing required tensor: token_embd.weight` — 1 repo(s), 3.36M downloads
  - `unsupported tensor rank or storage for role: output.weight` — 1 repo(s), 774.8K downloads
  - `missing required metadata: qwen4exp.block_count` — 1 repo(s), 253.8K downloads
  - `unsupported tensor rank or storage for role: blk.*.ffn_down_exps.weight` — 1 repo(s), 188.8K downloads
- **Top repros:** [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL`, 2 part(s), ctx `1048576`, 31.86M dl); [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (`Q4_K_M`, 2 part(s), ctx `1048576`, 12.12M dl); [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) (`Q4_K_M`, 1 part(s), ctx `1048576`, 7.34M dl)

### 2. Tensor encoding / MoE / embedding (`52` repos · `30.89M` downloads)
- **Log:** [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log)
- **Architectures:** `qwen35moe` (15), `gemma4` (8), `qwen3next` (6), `qwen35` (5), `bailingmoe3` (3), `laguna` (3), `inkling2_loop` (2), `llama` (2)
- **Error buckets:**
  - `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` — 21 repo(s), 8.76M downloads
  - `unsupported tensor name, shape or encoding: blk.*.ffn_down_exps.weight` — 2 repo(s), 6.72M downloads
  - `unsupported ordinary embedding geometry or encoding: per_layer_token_embd.weight` — 2 repo(s), 3.55M downloads
  - `qwen35moe capability: layer 39 expert_gate unsupported encoding 13` — 2 repo(s), 3.45M downloads
  - `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` — 3 repo(s), 2.76M downloads
  - `qwen35moe capability: layer 0 expert_gate unsupported encoding 8` — 3 repo(s), 1.42M downloads
  - `qwen3next capability: layer 0 shared_gate unsupported encoding 8` — 3 repo(s), 944.4K downloads
  - `unsupported tensor name, shape or encoding: blk.*.ffn_down.weight` — 2 repo(s), 529.4K downloads
  - …and 9 more distinct buckets in the log
- **Top repros:** [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `262144`, 6.09M dl); [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `262144`, 3.37M dl); [`turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF`](https://huggingface.co/turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF) (`Q4_K_XL`, 1 part(s), ctx `65536`, 2.88M dl)

### 3. Unsupported GGUF architecture (`44` repos · `27.16M` downloads)
- **Log:** [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log)
- **Architectures:** `dflash` (5), `strata-ple` (3), `bert` (3), `nemotron_h_moe` (3), `t5encoder` (2), `k2-horizon` (2), `hunyuan-dense` (2), `strata-embd` (2)
- **Error buckets:**
  - `unsupported architecture: dflash` — 5 repo(s), 6.33M downloads
  - `unsupported architecture: bert` — 3 repo(s), 3.05M downloads
  - `unsupported architecture: strata-ple` — 3 repo(s), 2.95M downloads
  - `unsupported architecture: t5encoder` — 2 repo(s), 2.62M downloads
  - `unsupported architecture: hunyuan-dense` — 2 repo(s), 1.85M downloads
  - `unsupported architecture: strata-embd` — 2 repo(s), 1.77M downloads
  - `unsupported architecture: k2-horizon` — 2 repo(s), 1.73M downloads
  - `unsupported architecture: yue2` — 1 repo(s), 964.2K downloads
  - …and 20 more distinct buckets in the log
- **Top repros:** [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) (`Q8_0`, 1 part(s), ctx `262144`, 2.65M dl); [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) (`Q4_K_M`, 1 part(s), ctx `1048576`, 2.44M dl); [`city96/umt5-xxl-encoder-gguf`](https://huggingface.co/city96/umt5-xxl-encoder-gguf) (`Q4_K_M`, 1 part(s), ctx `512`, 2.22M dl)

### 4. Context / prefill / loop capacity (Inkling2) (`17` repos · `18.84M` downloads)
- **Log:** [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log)
- **Architectures:** `inkling2_loop` (16), `llama` (1)
- **Error buckets:**
  - `unsupported configuration token/context capacities` — 15 repo(s), 18.58M downloads
  - `unsupported format or context/prefill capacities` — 1 repo(s), 145.8K downloads
  - `unsupported varying Inkling loop` — 1 repo(s), 105.5K downloads
- **Top repros:** [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `1048576`, 8.83M dl); [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (`Q8_0`, 1 part(s), ctx `1048576`, 5.07M dl); [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (`Q8_0`, 1 part(s), ctx `1048576`, 1.27M dl)

### 5. Chat template compiler rejection (`32` repos · `14.48M` downloads)
- **Log:** [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log)
- **Architectures:** `qwen35` (12), `gemma4` (10), `qwen3` (2), `llama` (2), `lfm2moe` (1), `smollm3` (1), `qwen3vlmoe` (1), `lfm2` (1)
- **Error buckets:**
  - `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` — 3 repo(s), 1.98M downloads
  - `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` — 6 repo(s), 1.93M downloads
  - `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` — 3 repo(s), 1.77M downloads
  - `tokenizer.chat_template:64:9: tagged source contains an unsupported structural capture` — 1 repo(s), 1.72M downloads
  - `tokenizer.chat_template:3142:8: multiple module namespace identities cannot be captured by macros` — 1 repo(s), 1.23M downloads
  - `tokenizer.chat_template:3278:8: multiple module namespace identities cannot be captured by macros` — 1 repo(s), 1.22M downloads
  - `tokenizer.chat_template:3141:8: multiple module namespace identities cannot be captured by macros` — 1 repo(s), 1.21M downloads
  - `tokenizer.chat_template:50:8: mutable count-derived scalar alias has no supported target definition` — 2 repo(s), 822.1K downloads
  - …and 13 more distinct buckets in the log
- **Top repros:** [`peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF`](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `262144`, 1.76M dl); [`bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF`](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 1.72M dl); [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 1.44M dl)

### 6. Kernel template selection (select-templates) (`11` repos · `11.62M` downloads)
- **Log:** [`reports/logs/07-kernel-template-selection.log`](logs/07-kernel-template-selection.log)
- **Architectures:** `qwen35` (11)
- **Error buckets:**
  - `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` — 11 repo(s), 11.62M downloads
- **Top repros:** [`DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 2.44M dl); [`DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 1.93M dl); [`turintech/Qwen3.5-4B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-4B-Artemis-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 1.76M dl)

### 7. Missing required tensor / metadata (`6` repos · `8.24M` downloads)
- **Log:** [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log)
- **Architectures:** `qwen35` (3), `gemma4` (2), `qwen3vl` (1)
- **Error buckets:**
  - `missing required tensor: blk.15.attn_k.weight` — 1 repo(s), 2.66M downloads
  - `missing required tensor: blk.24.attn_k.weight` — 1 repo(s), 2.06M downloads
  - `missing required metadata: qwen3vl.block_count` — 1 repo(s), 1.87M downloads
  - `missing required tensor: blk.0.attn_qkv.weight` — 3 repo(s), 1.64M downloads
- **Top repros:** [`turintech/gemma-4-E2B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E2B-it-Artemis-GGUF) (`Q3_K_L`, 1 part(s), ctx `131072`, 2.66M dl); [`turintech/gemma-4-E4B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E4B-it-Artemis-GGUF) (`Q4_0`, 1 part(s), ctx `131072`, 2.06M dl); [`DeepBeepMeep/MiniMax-H3`](https://huggingface.co/DeepBeepMeep/MiniMax-H3) (`Q4_K_M`, 1 part(s), ctx `None`, 1.87M dl)

### 8. Tokenizer / EOS policy mismatch (`31` repos · `6.96M` downloads)
- **Log:** [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log)
- **Architectures:** `llama` (12), `qwen2` (6), `granite` (4), `phi3` (2), `gemma4` (2), `qwen3` (2), `phi2` (1), `qwen35` (1)
- **Error buckets:**
  - `publication disagrees with declared EOS identity for selected layout` — 14 repo(s), 2.32M downloads
  - `publication requires <\|endoftext\|>` — 5 repo(s), 1.20M downloads
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/minicpm5'; supply --tokenizer` — 1 repo(s), 819.0K downloads
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/<missing>'; supply --tokenizer` — 1 repo(s), 556.0K downloads
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama-bpe'; supply --tokenizer` — 2 repo(s), 540.9K downloads
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'llama/default'; supply --tokenizer` — 2 repo(s), 424.8K downloads
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gemma4/<missing>'; supply --tokenizer` — 2 repo(s), 369.8K downloads
  - `lib/loom_port/tokenizer_materialization.cc:32: INVALID_ARGUMENT; token convention requires exact unnormalized added-token matching` — 1 repo(s), 343.4K downloads
  - …and 3 more distinct buckets in the log
- **Top repros:** [`openbmb/MiniCPM5-2B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) (`Q4_K_M`, 1 part(s), ctx `131072`, 819.0K dl); [`ggml-org/models-moved`](https://huggingface.co/ggml-org/models-moved) (`Q8_0`, 1 part(s), ctx `2048`, 556.0K dl); [`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) (`Q4_K_M`, 1 part(s), ctx `131072`, 463.9K dl)

### 9. Decoder geometry / rotary policy (`8` repos · `1.43M` downloads)
- **Log:** [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log)
- **Architectures:** `llama` (3), `lfm2` (3), `glm4` (1), `phi3` (1)
- **Error buckets:**
  - `unsupported decoder geometry or rotary policy` — 6 repo(s), 1.27M downloads
  - `unsupported architecture feature: glm4.rope.dimension_sections` — 1 repo(s), 83.7K downloads
  - `unsupported LongRoPE factor geometry` — 1 repo(s), 78.8K downloads
- **Top repros:** [`ggml-org-dev/test-model-router-download`](https://huggingface.co/ggml-org-dev/test-model-router-download) (`F16`, 1 part(s), ctx `2048`, 310.7K dl); [`LiquidAI/LFM2.5-350M-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF) (`Q4_K_M`, 1 part(s), ctx `128000`, 241.8K dl); [`bartowski/SmolLM2-135M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) (`Q4_K_M`, 1 part(s), ctx `8192`, 204.6K dl)

### 10. Other admission checks (`10` repos · `1.40M` downloads)
- **Log:** [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log)
- **Architectures:** `qwen35` (4), `qwen3` (2), `qwen4exp` (2), `lfm2moe` (1), `dots1` (1)
- **Error buckets:**
  - `unsupported architecture feature: qwen3.pooling_type` — 2 repo(s), 364.6K downloads
  - `inconsistent Qwen numerical or unsupported rotary facts` — 2 repo(s), 284.2K downloads
  - `PLE physical table does not contain every logical hash row` — 2 repo(s), 256.1K downloads
  - `Qwen configuration requires supported layer identities and SSM facts` — 2 repo(s), 229.8K downloads
  - `unsupported selected routing operation geometry` — 1 repo(s), 169.4K downloads
  - `unsupported decoder routing policy` — 1 repo(s), 94.0K downloads
- **Top repros:** [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (`Q8_0`, 1 part(s), ctx `32768`, 274.2K dl); [`empero-ai/Qwythos-9B-v2-GGUF`](https://huggingface.co/empero-ai/Qwythos-9B-v2-GGUF) (`Q4_K_M`, 1 part(s), ctx `1048576`, 187.0K dl); [`LiquidAI/LFM2.5-8B-A1B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) (`Q4_K_M`, 1 part(s), ctx `128000`, 169.4K dl)

---

## Architecture Coverage (Top 25)

| Architecture | Attempted | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen35` | 107 | 71 | 36 | 66.4% | 93.42M |
| `qwen4exp` | 57 | 0 | 57 | 0.0% | 86.59M |
| `gemma4` | 42 | 20 | 22 | 47.6% | 27.41M |
| `qwen3` | 39 | 33 | 6 | 84.6% | 10.20M |
| `qwen35moe` | 34 | 18 | 16 | 52.9% | 20.84M |
| `llama` | 33 | 13 | 20 | 39.4% | 6.59M |
| `qwen2` | 24 | 18 | 6 | 75.0% | 6.51M |
| `inkling2_loop` | 18 | 0 | 18 | 0.0% | 19.23M |
| `gemma3` | 11 | 10 | 1 | 90.9% | 1.96M |
| `qwen3vl` | 9 | 8 | 1 | 88.9% | 7.00M |
| `qwen3moe` | 9 | 9 | 0 | 100.0% | 2.52M |
| `lfm2` | 9 | 5 | 4 | 55.6% | 2.18M |
| `spark2_5` | 6 | 6 | 0 | 100.0% | 4.00M |
| `qwen3next` | 6 | 0 | 6 | 0.0% | 1.53M |
| `dflash` | 5 | 0 | 5 | 0.0% | 6.33M |
| `lfm2moe` | 5 | 3 | 2 | 60.0% | 3.97M |
| `qwen2vl` | 5 | 5 | 0 | 100.0% | 1.93M |
| `lfm3` | 5 | 5 | 0 | 100.0% | 1.66M |
| `flint` | 5 | 3 | 2 | 60.0% | 0.55M |
| `granite` | 4 | 0 | 4 | 0.0% | 1.12M |
| `bailingmoe3` | 4 | 0 | 4 | 0.0% | 0.89M |
| `bert` | 3 | 0 | 3 | 0.0% | 3.05M |
| `strata-ple` | 3 | 0 | 3 | 0.0% | 2.95M |
| `nemotron_h_moe` | 3 | 0 | 3 | 0.0% | 0.84M |
| `gpt-oss` | 3 | 2 | 1 | 66.7% | 0.80M |
| _Other (35 architectures)_ | 51 | 7 | 44 | 13.7% | 17.76M |

## Conversion Rate by Attempt Band

| Attempt Band | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: |
| `1–100` | 43 | 57 | 43.0% | 241.3M |
| `101–200` | 53 | 47 | 53.0% | 47.9M |
| `201–300` | 50 | 50 | 50.0% | 21.5M |
| `301–400` | 47 | 53 | 47.0% | 12.5M |
| `401–500` | 43 | 57 | 43.0% | 8.6M |

## Pre-Export Skips (155 across 655 scanned · 82.2M downloads)

| Skip Reason | Repos | Downloads |
| --- | ---: | ---: |
| Exceeds 50 GB cap | 76 | 45.5M |
| No matching quant in priority list | 70 | 30.4M |
| Other skip | 5 | 5.6M |
| Big-endian GGUF v3 | 3 | 0.6M |
| Gated / auth required | 1 | 0.1M |

---

## Methodology & Reproducibility

- **`loom-port`:** nightly wheel `loom_port-0.2.0.dev0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` from `bbb57cca9bfc4f265a3c8a32208d6b870b5eb941` (HRX `4804a0259e18`). No compiler, runtime or HRX-pin changes exist between `bbb57cc` and `main` `20cad5a`, and none between v2's wheel (`40c6eb6`) and this one; outcome differences versus v2 come from Hub ranking/revision drift and the sweep-script changes on `main` (notably `loom_draft.export_package` now passes `--platform=amdgpu:gfx1151`).
- **Sweep scripts:** `.github/workflows/scripts` from `main` `20cad5aaabda574b24c3de222a814d40944ff956`; `loom_draft.DEFAULT_QUANT` priority list with deterministic tie-breaking, size-aware fallback (`max_gb=50`), `prefill_capacity=512`, 300 s export timeout, 8 workers.
- **Discovery:** `HfApi.list_models(filter="gguf", sort="downloads")` filtered by `draft_sync.is_llm_model`, streamed in rank order until exactly 500 checkpoints were attempted (skips do not count).
- **Header-only fetch:** bounded GGUF header reads via HTTP `Range` into sparse local files sized to the Hub LFS entry; no full weights are downloaded.
- **Diagnostics:** every unsupported model was re-run with full stdout/stderr capture, `loom-model-inspect --catalog`, GGUF scalar metadata, and chat-template context extraction (`264 / 264` captured cleanly).
- **Timing:** converted models took a median 9.16s end to end (5.37s in `loom-port`).
