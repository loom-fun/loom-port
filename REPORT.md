# Top 500 Non-Skipped Hugging Face GGUF Conversion Report (Post-PR #123)

> Read-only conversion sweep on merged `main` (`6db14d6`, after PR [#123](https://github.com/loom-fun/loom-port/pull/123)) targeting **exact 500 non-skipped LLM GGUF repositories** (`sort=downloads`, `DEFAULT_QUANT` priority list, deterministic disambiguation, size-aware fallback, `max_gb=50`, `prefill_capacity=512`) using `loom-port 0.2.0.dev0` (`40c6eb6`). Zero uploads performed.

**Run Date:** 2026-12-14 · **Hub Repos Scanned:** `650` (`1..650`) · **Non-Skipped Attempted:** `500` · **Wall Time:** `8m 37s` (`517.4s`, 8 workers) · **Errors:** `0`

**Datasets & Developer Triage Logs:**
- **For `loom-port` devs:** [`reports/DEV-TRIAGE.md`](reports/DEV-TRIAGE.md) — Priority-ordered engineering triage + links to full untruncated `loom-port` stdout/stderr, `loom-model-inspect --catalog` summaries, GGUF metadata, and offending Jinja chat template lines for all 264 failing models (`reports/logs/*.log` + [`reports/unsupported-diagnostics.jsonl`](reports/unsupported-diagnostics.jsonl)).
- **All 500 Attempted Checkpoints (zero blank cells, searchable on GitHub):** [`reports/top500-v2-attempted.csv`](reports/top500-v2-attempted.csv)
- **All 150 Skipped Candidates:** [`reports/top500-v2-skipped.csv`](reports/top500-v2-skipped.csv)

---

## Executive Summary

| Metric | Value | Notes |
| --- | ---: | --- |
| **Converted (Target 500)** | **236 / 500 (47.2%)** | **+72 converted (+43.9%)** vs pre-PR #123 (`164`) · **123.3M downloads** (38.1% share) |
| **Unsupported by `loom-port`** | **264 / 500 (52.8%)** | **200.0M downloads** (61.9% share) · full logs in [`reports/DEV-TRIAGE.md`](reports/DEV-TRIAGE.md) |
| **Skipped in Target Cohort** | **0 / 500 (0.0%)** | `150` skipped while scanning ranks `1..650` (**23.1%** skip rate, down from **39.6%**) |
| **Ambiguous-Quant Skips** | **0** | Down from **18** pre-PR #123 |
| **Header-Only Wire Transfer** | **5.95 GiB** | **0.092%** of **6,964.9 GB (~7.0 TB)** logical GGUF weights · `0` fetch errors |
| **Median Runtime** | **8.79s** (converted) | `5.35s` export (max `20.67s`) · `3.60s` unsupported (`0.14s` export) · `0.11s` skipped |

### Before vs. After PR #123

| Cohort | Scanned | Converted | Unsupported | Skipped | Ambiguous Skips | Conversion Rate (of Attempted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Before PR #123** (First 500 Hub ranks) | 500 | 164 (32.8% of 500) | 138 | 198 (39.6%) | 18 | 54.3% (164 / 302) |
| **After PR #123** (First 500 Hub ranks, apples-to-apples) | 500 | **187 (+23)** | 193 | **120 (-39.4%)** | **0** | 49.2% (187 / 380) |
| **After PR #123** (Target 500 Non-Skipped Attempted) | 650 | **236 (+72 / +43.9%)** | 264 | **0** in cohort (150 scanned) | **0** | **47.2% (236 / 500)** |

```mermaid
pie showData
    title Target 500 Non-Skipped Attempts Outcome
    "Converted (47.2%)" : 236
    "Unsupported by loom-port (52.8%)" : 264
```

---

## Conversion Rate by Attempt Band

| Attempt Band | Converted | Unsupported | Conversion Rate | Downloads in Band |
| --- | ---: | ---: | ---: | ---: |
| `1–100` | 43 | 57 | 43.0% | 234.4M |
| `101–200` | 53 | 47 | 53.0% | 46.9M |
| `201–300` | 50 | 50 | 50.0% | 21.1M |
| `301–400` | 47 | 53 | 47.0% | 12.3M |
| `401–500` | 43 | 57 | 43.0% | 8.6M |
| **Total** | **236** | **264** | **47.2%** | **323.3M** |

---

## Quants Picked (500 Attempted)

Fallback quants beyond `Q4_K_XL` / `Q4_K_M` accounted for **83 / 500** attempts and yielded **16** newly converted models. Multi-part split GGUFs accounted for **15** attempts (**1** converted).

| Quant Picked | Attempted | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 339 | 179 | 160 | 52.8% | 166.17M |
| `UD-Q4_K_XL` | 69 | 37 | 32 | 53.6% | 102.69M |
| `Q8_0` | 36 | 6 | 30 | 16.7% | 21.54M |
| `IQ2_S` | 9 | 0 | 9 | 0.0% | 1.19M |
| `Q4_K_XL` | 8 | 4 | 4 | 50.0% | 6.21M |
| `Q4_0` | 7 | 4 | 3 | 57.1% | 3.68M |
| `IQ4_XS` | 5 | 2 | 3 | 40.0% | 5.79M |
| `BF16` | 5 | 0 | 5 | 0.0% | 2.76M |
| `IQ3_S` | 4 | 0 | 4 | 0.0% | 3.83M |
| `IQ4_NL` | 3 | 0 | 3 | 0.0% | 3.75M |
| `F16` | 3 | 1 | 2 | 33.3% | 0.60M |
| `Q1_0` | 3 | 1 | 2 | 33.3% | 0.43M |
| `Q4_K` | 2 | 0 | 2 | 0.0% | 0.49M |
| `MXFP4` | 2 | 1 | 1 | 50.0% | 0.31M |
| `Q3_K_L` | 1 | 0 | 1 | 0.0% | 2.62M |
| `Q6_K` | 1 | 1 | 0 | 100.0% | 0.86M |
| `UD-IQ3_S` | 1 | 0 | 1 | 0.0% | 0.14M |
| `UD-Q4_K_M` | 1 | 0 | 1 | 0.0% | 0.12M |
| `Q5_K_S` | 1 | 0 | 1 | 0.0% | 0.10M |

---

## Architecture Coverage (Top 25 of 500 Attempted)

| Architecture | Attempted | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen35` | 103 | 67 | 36 | 65.0% | 91.85M |
| `qwen4exp` | 55 | 0 | 55 | 0.0% | 81.23M |
| `llama` | 44 | 16 | 28 | 36.4% | 7.45M |
| `qwen3` | 40 | 33 | 7 | 82.5% | 10.15M |
| `gemma4` | 39 | 18 | 21 | 46.2% | 26.75M |
| `qwen35moe` | 31 | 18 | 13 | 58.1% | 20.49M |
| `qwen2` | 27 | 21 | 6 | 77.8% | 6.68M |
| `inkling2_loop` | 16 | 0 | 16 | 0.0% | 18.40M |
| `gemma3` | 13 | 12 | 1 | 92.3% | 2.12M |
| `qwen3vl` | 9 | 8 | 1 | 88.9% | 6.95M |
| `qwen3moe` | 9 | 9 | 0 | 100.0% | 2.52M |
| `lfm2` | 9 | 5 | 4 | 55.6% | 2.08M |
| `spark2_5` | 6 | 6 | 0 | 100.0% | 3.97M |
| `qwen3next` | 6 | 0 | 6 | 0.0% | 1.53M |
| `dflash` | 5 | 0 | 5 | 0.0% | 6.26M |
| `lfm2moe` | 5 | 3 | 2 | 60.0% | 3.90M |
| `qwen2vl` | 5 | 5 | 0 | 100.0% | 1.93M |
| `lfm3` | 5 | 5 | 0 | 100.0% | 1.53M |
| `phi3` | 5 | 0 | 5 | 0.0% | 0.68M |
| `granite` | 4 | 0 | 4 | 0.0% | 1.11M |
| `bailingmoe3` | 4 | 0 | 4 | 0.0% | 0.88M |
| `flint` | 4 | 2 | 2 | 50.0% | 0.48M |
| `bert` | 3 | 0 | 3 | 0.0% | 3.02M |
| `strata-ple` | 3 | 0 | 3 | 0.0% | 2.80M |
| `nemotron_h_moe` | 3 | 0 | 3 | 0.0% | 0.82M |
| *Other (33 architectures)* | 47 | 8 | 39 | 17.0% | 17.70M |

---

## Unsupported Root Causes & Developer Logs (264 Repos · 200.0M Downloads)

Full untruncated `loom-port` stdout/stderr, `loom-model-inspect --catalog` summaries, GGUF metadata, and offending Jinja chat template lines are organized into 10 log files below (see [`reports/DEV-TRIAGE.md`](reports/DEV-TRIAGE.md) for engineering notes).

| Unsupported Category | Repos | Share | Downloads | Full Diagnostic Log | Top Specific Failure Modes |
| --- | ---: | ---: | ---: | --- | --- |
| **Qwen4Exp tensor rank / storage / schema** | 52 | 19.7% | 80.97M | [`01-qwen4exp-tensor-rank-storage.log`](reports/logs/01-qwen4exp-tensor-rank-storage.log) | `unsupported tensor rank or storage for role: token_embd.weight` (38), `unsupported tensor rank or storage for role: output_hc_down.weight` (9), `unsupported tensor rank or storage for role: per_layer_token_embd.weight` (1) |
| **Tensor encoding / MoE / embedding** | 45 | 17.0% | 29.94M | [`03-tensor-encoding-moe-embedding.log`](reports/logs/03-tensor-encoding-moe-embedding.log) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` (15), `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` (3), `qwen3next capability: layer 0 shared_gate unsupported encoding 8` (3) |
| **Unsupported GGUF architecture** | 43 | 16.3% | 26.80M | [`02-unsupported-architecture.log`](reports/logs/02-unsupported-architecture.log) | `unsupported architecture: dflash` (5), `unsupported architecture: strata-ple` (3), `unsupported architecture: bert` (3) |
| **Context / prefill / loop capacity (Inkling2)** | 16 | 6.1% | 18.09M | [`06-inkling2-context-capacity.log`](reports/logs/06-inkling2-context-capacity.log) | `unsupported configuration token/context capacities` (14), `unsupported format or context/prefill capacities` (1), `unsupported varying Inkling loop` (1) |
| **Chat template compiler rejection** | 34 | 12.9% | 14.36M | [`05-chat-template-compiler.log`](reports/logs/05-chat-template-compiler.log) | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` (6), `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` (3), `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` (3) |
| **Kernel template selection (select-templates)** | 11 | 4.2% | 11.49M | [`07-kernel-template-selection.log`](reports/logs/07-kernel-template-selection.log) | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` (11) |
| **Missing required tensor / metadata** | 7 | 2.7% | 8.24M | [`09-missing-tensor-metadata.log`](reports/logs/09-missing-tensor-metadata.log) | `missing required tensor: blk.0.attn_qkv.weight` (3), `missing required tensor: blk.15.attn_k.weight` (1), `missing required tensor: blk.24.attn_k.weight` (1) |
| **Tokenizer / EOS policy mismatch** | 37 | 14.0% | 7.34M | [`04-tokenizer-eos-policy.log`](reports/logs/04-tokenizer-eos-policy.log) | `publication disagrees with declared EOS identity for selected layout` (19), `publication requires <|endoftext|>` (5), `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama-bpe'; supply --tokenizer` (2) |
| **Decoder geometry / rotary policy** | 10 | 3.8% | 1.55M | [`08-decoder-geometry-rotary.log`](reports/logs/08-decoder-geometry-rotary.log) | `unsupported decoder geometry or rotary policy` (8), `unsupported LongRoPE factor geometry` (1), `unsupported architecture feature: glm4.rope.dimension_sections` (1) |
| **Other admission checks** | 9 | 3.4% | 1.24M | [`10-other-admission-checks.log`](reports/logs/10-other-admission-checks.log) | `unsupported architecture feature: qwen3.pooling_type` (2), `inconsistent Qwen numerical or unsupported rotary facts` (2), `Qwen configuration requires supported layer identities and SSM facts` (2) |
| **Total** | **264** | **100.0%** | **200.02M** | [`DEV-TRIAGE.md`](reports/DEV-TRIAGE.md) | |

<details>
<summary>Top 30 exact <code>loom-port</code> rejection buckets (click to expand)</summary>

| Count | Downloads | Exact `loom-port` Error Bucket |
| ---: | ---: | --- |
| 38 | 58.92M | `unsupported tensor rank or storage for role: token_embd.weight` |
| 19 | 2.65M | `publication disagrees with declared EOS identity for selected layout` |
| 15 | 8.22M | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 14 | 17.84M | `unsupported configuration token/context capacities` |
| 11 | 11.49M | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 9 | 6.31M | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 8 | 1.38M | `unsupported decoder geometry or rotary policy` |
| 6 | 1.92M | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 5 | 6.26M | `unsupported architecture: dflash` |
| 5 | 1.19M | `publication requires <\|endoftext\|>` |
| 3 | 3.02M | `unsupported architecture: bert` |
| 3 | 2.80M | `unsupported architecture: strata-ple` |
| 3 | 2.73M | `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` |
| 3 | 1.94M | `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` |
| 3 | 1.76M | `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` |
| 3 | 1.64M | `missing required tensor: blk.0.attn_qkv.weight` |
| 3 | 1.43M | `qwen35moe capability: layer 0 expert_gate unsupported encoding 8` |
| 3 | 0.93M | `qwen3next capability: layer 0 shared_gate unsupported encoding 8` |
| 3 | 0.82M | `unsupported architecture: nemotron_h_moe` |
| 3 | 0.44M | `unsupported ordinary embedding geometry or encoding: token_embd.weight` |
| 3 | 0.32M | `GGUF has no selectable chat template` |
| 3 | 0.30M | `unsupported tensor name, shape or encoding: blk.*.ffn_gate_exps.weight` |
| 2 | 6.63M | `unsupported tensor name, shape or encoding: blk.*.ffn_down_exps.weight` |
| 2 | 3.35M | `unsupported ordinary embedding geometry or encoding: per_layer_token_embd.weight` |
| 2 | 2.49M | `unsupported architecture: t5encoder` |
| 2 | 1.84M | `unsupported architecture: hunyuan-dense` |
| 2 | 1.76M | `unsupported architecture: strata-embd` |
| 2 | 1.71M | `unsupported architecture: k2-horizon` |
| 2 | 0.75M | `tokenizer.chat_template:50:8: mutable count-derived scalar alias has no supported target definition` |
| 2 | 0.55M | `unsupported tensor name, shape or encoding: blk.*.ffn_down.weight` |

</details>

---

## Remaining Pre-Export Skips (150 Across 650 Scanned · 80.9M Downloads)

| Skip Reason | Repos | Share of Skips | Downloads | Notes |
| --- | ---: | ---: | ---: | --- |
| **Exceeds 50 GB cap (all matching quants)** | 74 | 49.3% | 45.0M | Every eligible quant in `DEFAULT_QUANT` exceeded 50 GB |
| **No matching quant in priority list** | 67 | 44.7% | 29.9M | Custom mixes (`IQ1_M`, `IQ2_XXS`, `TQ3_0`, `NVFP4`) or sidecar-only repos |
| **Missing `general.architecture` metadata** | 5 | 3.3% | 5.3M | `ngram` / non-LLM GGUFs lacking `general.architecture` |
| **Big-endian GGUF v3** | 3 | 2.0% | 0.6M | `taronaeo/Granite-*-BE-GGUF` (version `0x03000000`) |
| **Gated / auth required** | 1 | 0.7% | 0.1M | Repository requires gated access approval |
| **Ambiguous quant** | **0** | **0.0%** | **0.0M** | Eliminated by deterministic tie-breaking in PR #123 (was 18) |
| **Total** | **150** | **100.0%** | **80.9M** | |

---

## All 23 Newly Converted Models Recovered From Pre-PR #123 Skips (Hub Ranks 1–500)

| Hub # | Checkpoint | Downloads | Arch | Quant Picked | Recovery Mechanism | Size |
| ---: | --- | ---: | --- | --- | --- | ---: |
| 17 | [`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 3.42M | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 38 | [`JonathanColetti/Qwen3.8-27B-Uncensored-GGUF`](https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF) | 1.97M | `qwen35` | `Q4_K_M` | Disambiguated | 16.8 GB |
| 62 | [`DeepBeepMeep/Wan2.1`](https://huggingface.co/DeepBeepMeep/Wan2.1) | 1.41M | `qwen35` | `Q4_K_M` | Disambiguated | 16.8 GB |
| 69 | [`HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF`](https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF) | 1.29M | `qwen35` | `IQ4_XS` | Quant fallback | 15.7 GB |
| 113 | [`AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/MiniCPM-V-4.7-35B-A3B-Uncensored-GGUF) | 857.6K | `qwen35moe` | `Q6_K` | Quant fallback | 29.1 GB |
| 167 | [`abenzerps/Apodex-1.1-mini-GGUF`](https://huggingface.co/abenzerps/Apodex-1.1-mini-GGUF) | 540.1K | `qwen35moe` | `Q4_K_M` | Disambiguated | 21.7 GB |
| 172 | [`tracinginsights/tif1-lfm3-runs`](https://huggingface.co/tracinginsights/tif1-lfm3-runs) | 501.4K | `lfm3` | `Q4_0` | Quant fallback | 1.1 GB |
| 180 | [`cyjin-yl/Qwen3.8-27B-Uncensored-Cyber-agentic-imatrix-GGUF`](https://huggingface.co/cyjin-yl/Qwen3.8-27B-Uncensored-Cyber-agentic-imatrix-GGUF) | 456.0K | `qwen35` | `IQ4_XS` | Quant fallback | 16.1 GB |
| 215 | [`therickcain/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/therickcain/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 354.2K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 224 | [`Cdfee/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/Cdfee/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 330.2K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 231 | [`Muyuxiao/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/Muyuxiao/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 323.4K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 236 | [`lmstudio-community/gemma-4-12B-it-QAT-GGUF`](https://huggingface.co/lmstudio-community/gemma-4-12B-it-QAT-GGUF) | 312.0K | `gemma4` | `Q4_0` | Quant fallback | 7.0 GB |
| 254 | [`xannie1/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/xannie1/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 289.1K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 286 | [`Qwen/Qwen3-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | 248.5K | `qwen3` | `Q8_0` | Quant fallback | 0.6 GB |
| 333 | [`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) | 192.8K | `gemma4` | `Q4_0` | Quant fallback | 17.7 GB |
| 334 | [`Qwen/Qwen3-1.7B-GGUF`](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) | 192.4K | `qwen3` | `Q8_0` | Quant fallback | 1.8 GB |
| 359 | [`prism-ml/Ternary-Bonsai-8B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-8B-gguf) | 175.3K | `qwen3` | `F16` | Quant fallback | 16.4 GB |
| 372 | [`azukivc/Qwen3.8-27B-Uncensored-GGUF`](https://huggingface.co/azukivc/Qwen3.8-27B-Uncensored-GGUF) | 164.1K | `qwen35` | `Q4_K_M` | Disambiguated | 16.8 GB |
| 393 | [`lmstudio-community/gpt-oss-20b-GGUF`](https://huggingface.co/lmstudio-community/gpt-oss-20b-GGUF) | 150.7K | `gpt-oss` | `MXFP4` | Quant fallback | 12.1 GB |
| 421 | [`ggml-org/gemma-4-31B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) | 138.9K | `gemma4` | `Q8_0` | Quant fallback | 32.6 GB |
| 426 | [`slevinw/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/slevinw/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 136.5K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 431 | [`Ryn1998/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/Ryn1998/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 134.7K | `qwen35` | `Q4_K_M` | Disambiguated | 16.5 GB |
| 485 | [`AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF`](https://huggingface.co/AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF) | 111.9K | `qwen35` | `Q8_0` | Quant fallback | 9.5 GB |

---

## Top 60 Attempted Checkpoints

Covers **60.4%** of all downloads across the 500 attempted models. See [`reports/top500-v2-attempted.csv`](reports/top500-v2-attempted.csv) for all 500 rows (every row populated).

| Att # | Hub # | Checkpoint | Downloads | State | Arch | Quant | Size | Time | Unsupported Bucket / Result | Log |
| ---: | ---: | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- |
| 1 | 1 | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 30.44M | `unsupported` | `qwen4exp` | `UD-Q4_K_XL` | 36.2 GB | 8.7s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 2 | 2 | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | 11.15M | `unsupported` | `qwen4exp` | `Q4_K_M` | 38.6 GB | 8.2s | `unsupported tensor rank or storage for role: per_layer_token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 3 | 3 | [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) | 9.46M | `converted` | `qwen35` | `UD-Q4_K_XL` | 17.7 GB | 14.6s | `none (converted)` · `UD-Q4_K_XL` (17.7 GB) | — |
| 4 | 4 | [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | 8.49M | `unsupported` | `inkling2_loop` | `UD-Q4_K_XL` | 17.6 GB | 6.9s | `unsupported configuration token/context capacities` | [log](reports/logs/06-inkling2-context-capacity.log) |
| 5 | 7 | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) | 7.11M | `unsupported` | `qwen4exp` | `Q4_K_M` | 36.0 GB | 6.2s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 6 | 8 | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | 6.27M | `unsupported` | `qwen4exp` | `UD-Q4_K_XL` | 36.2 GB | 7.9s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 7 | 9 | [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | 6.05M | `unsupported` | `gemma4` | `UD-Q4_K_XL` | 17.0 GB | 10.1s | `unsupported tensor name, shape or encoding: blk.*.ffn_down_exps.weight` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 8 | 10 | [`huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF) | 5.17M | `converted` | `qwen35` | `UD-Q4_K_XL` | 17.4 GB | 16.5s | `none (converted)` · `UD-Q4_K_XL` (17.4 GB) | — |
| 9 | 11 | [`ornith-ai/Ornith-1.5-9B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) | 4.94M | `converted` | `qwen35` | `Q4_K_M` | 5.8 GB | 6.6s | `none (converted)` · `Q4_K_M` (5.8 GB) | — |
| 10 | 12 | [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | 4.80M | `unsupported` | `inkling2_loop` | `Q8_0` | 27.8 GB | 5.6s | `unsupported configuration token/context capacities` | [log](reports/logs/06-inkling2-context-capacity.log) |
| 11 | 14 | [`synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF) | 4.21M | `unsupported` | `qwen4exp` | `Q4_K_M` | 36.0 GB | 2.8s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 12 | 15 | [`ornith-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) | 3.95M | `converted` | `qwen35moe` | `Q4_K_M` | 21.7 GB | 9.6s | `none (converted)` · `Q4_K_M` (21.7 GB) | — |
| 13 | 17 | [`0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF`](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF) | 3.42M | `converted` | `qwen35` | `Q4_K_M` | 16.5 GB | 12.2s | `none (converted)` · `Q4_K_M` (16.5 GB) | — |
| 14 | 18 | [`agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) | 3.40M | `unsupported` | `qwen4exp` | `IQ4_NL` | 28.8 GB | 3.9s | `missing required tensor: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 15 | 19 | [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | 3.37M | `unsupported` | `qwen35moe` | `UD-Q4_K_XL` | 22.9 GB | 2.6s | `qwen35moe capability: layer 39 expert_gate unsupported encoding 13` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 16 | 20 | [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | 3.07M | `converted` | `qwen35` | `UD-Q4_K_XL` | 6.0 GB | 7.4s | `none (converted)` · `UD-Q4_K_XL` (6.0 GB) | — |
| 17 | 21 | [`Qwen/Qwen3-VL-8B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) | 3.06M | `converted` | `qwen3vl` | `Q4_K_M` | 5.0 GB | 7.2s | `none (converted)` · `Q4_K_M` (5.0 GB) | — |
| 18 | 23 | [`byteshape/Qwen3.8-27B-GGUF`](https://huggingface.co/byteshape/Qwen3.8-27B-GGUF) | 2.75M | `unsupported` | `qwen35` | `IQ4_XS` | 13.1 GB | 2.9s | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 19 | 24 | [`turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF`](https://huggingface.co/turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF) | 2.70M | `unsupported` | `gemma4` | `Q4_K_XL` | 5.1 GB | 6.3s | `unsupported ordinary embedding geometry or encoding: per_layer_token_embd.weight` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 20 | 25 | [`turintech/gemma-4-E2B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E2B-it-Artemis-GGUF) | 2.62M | `unsupported` | `gemma4` | `Q3_K_L` | 2.3 GB | 5.8s | `missing required tensor: blk.15.attn_k.weight` | [log](reports/logs/09-missing-tensor-metadata.log) |
| 21 | 26 | [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) | 2.61M | `unsupported` | `dflash` | `Q8_0` | 1.6 GB | 3.8s | `unsupported architecture: dflash` | [log](reports/logs/02-unsupported-architecture.log) |
| 22 | 28 | [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) | 2.42M | `unsupported` | `dflash` | `Q4_K_M` | 0.7 GB | 2.4s | `unsupported architecture: dflash` | [log](reports/logs/02-unsupported-architecture.log) |
| 23 | 29 | [`DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF) | 2.37M | `unsupported` | `qwen35` | `Q4_K_M` | 18.0 GB | 12.0s | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` | [log](reports/logs/07-kernel-template-selection.log) |
| 24 | 30 | [`mradermacher/Ornith-1.5-9B-uncensored-GGUF`](https://huggingface.co/mradermacher/Ornith-1.5-9B-uncensored-GGUF) | 2.33M | `converted` | `qwen35` | `Q4_K_M` | 5.6 GB | 12.1s | `none (converted)` · `Q4_K_M` (5.6 GB) | — |
| 25 | 31 | [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | 2.25M | `unsupported` | `qwen35moe` | `UD-Q4_K_XL` | 22.4 GB | 3.4s | `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 26 | 34 | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) | 2.19M | `converted` | `gemma4` | `UD-Q4_K_XL` | 7.4 GB | 20.7s | `none (converted)` · `UD-Q4_K_XL` (7.4 GB) | — |
| 27 | 35 | [`city96/umt5-xxl-encoder-gguf`](https://huggingface.co/city96/umt5-xxl-encoder-gguf) | 2.12M | `unsupported` | `t5encoder` | `Q4_K_M` | 3.7 GB | 10.1s | `unsupported architecture: t5encoder` | [log](reports/logs/02-unsupported-architecture.log) |
| 28 | 36 | [`turintech/gemma-4-E4B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E4B-it-Artemis-GGUF) | 2.04M | `unsupported` | `gemma4` | `Q4_0` | 4.2 GB | 10.9s | `missing required tensor: blk.24.attn_k.weight` | [log](reports/logs/09-missing-tensor-metadata.log) |
| 29 | 37 | [`ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF) | 1.98M | `unsupported` | `qwen35` | `IQ3_S` | 11.8 GB | 10.2s | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 30 | 38 | [`JonathanColetti/Qwen3.8-27B-Uncensored-GGUF`](https://huggingface.co/JonathanColetti/Qwen3.8-27B-Uncensored-GGUF) | 1.97M | `converted` | `qwen35` | `Q4_K_M` | 16.8 GB | 17.2s | `none (converted)` · `Q4_K_M` (16.8 GB) | — |
| 31 | 39 | [`DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF) | 1.93M | `unsupported` | `qwen35` | `Q4_K_M` | 6.8 GB | 11.9s | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` | [log](reports/logs/07-kernel-template-selection.log) |
| 32 | 40 | [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | 1.92M | `unsupported` | `strata-ple` | `Q8_0` | 21.8 GB | 1.0s | `unsupported architecture: strata-ple` | [log](reports/logs/02-unsupported-architecture.log) |
| 33 | 41 | [`migtissera/Tess-4.5-27B-GGUF`](https://huggingface.co/migtissera/Tess-4.5-27B-GGUF) | 1.90M | `converted` | `qwen35` | `Q4_K_M` | 16.5 GB | 13.5s | `none (converted)` · `Q4_K_M` (16.5 GB) | — |
| 34 | 42 | [`DeepBeepMeep/MiniMax-H3`](https://huggingface.co/DeepBeepMeep/MiniMax-H3) | 1.86M | `unsupported` | `qwen3vl` | `Q4_K_M` | 14.6 GB | 0.9s | `missing required metadata: qwen3vl.block_count` | [log](reports/logs/09-missing-tensor-metadata.log) |
| 35 | 43 | [`ornith-ai/Ornith-1.0-9B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.0-9B-GGUF) | 1.80M | `converted` | `qwen35` | `Q4_K_M` | 5.6 GB | 7.7s | `none (converted)` · `Q4_K_M` (5.6 GB) | — |
| 36 | 45 | [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | 1.77M | `converted` | `qwen35` | `UD-Q4_K_XL` | 2.9 GB | 6.9s | `none (converted)` · `UD-Q4_K_XL` (2.9 GB) | — |
| 37 | 46 | [`peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF`](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) | 1.74M | `unsupported` | `qwen35` | `UD-Q4_K_XL` | 17.7 GB | 5.1s | `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` | [log](reports/logs/05-chat-template-compiler.log) |
| 38 | 47 | [`turintech/Qwen3.5-4B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-4B-Artemis-GGUF) | 1.74M | `unsupported` | `qwen35` | `Q4_K_M` | 2.7 GB | 6.8s | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` | [log](reports/logs/07-kernel-template-selection.log) |
| 39 | 48 | [`turintech/Qwen3.5-9B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-9B-Artemis-GGUF) | 1.71M | `unsupported` | `qwen35` | `Q4_K_M` | 5.7 GB | 6.0s | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` | [log](reports/logs/07-kernel-template-selection.log) |
| 40 | 49 | [`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) | 1.66M | `unsupported` | `qwen4exp` | `Q4_K_M` | 37.4 GB | 9.2s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 41 | 50 | [`bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF`](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) | 1.65M | `unsupported` | `qwen35` | `Q4_K_M` | 5.8 GB | 11.2s | `tokenizer.chat_template:64:9: tagged source contains an unsupported structural capture` | [log](reports/logs/05-chat-template-compiler.log) |
| 42 | 52 | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | 1.64M | `unsupported` | `qwen4exp` | `Q4_K_M` | 32.9 GB | 9.3s | `unsupported tensor rank or storage for role: output_hc_down.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 43 | 53 | [`HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive`](https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive) | 1.63M | `converted` | `qwen35moe` | `Q4_K_M` | 21.2 GB | 14.6s | `none (converted)` · `Q4_K_M` (21.2 GB) | — |
| 44 | 54 | [`OsaurusAI/Diplodocus-preview-GGUF`](https://huggingface.co/OsaurusAI/Diplodocus-preview-GGUF) | 1.61M | `unsupported` | `k2-horizon` | `Q4_K_M` | 6.3 GB | 10.0s | `unsupported architecture: k2-horizon` | [log](reports/logs/02-unsupported-architecture.log) |
| 45 | 55 | [`AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/LFM2.5-24B-A2B-Uncensored-GGUF) | 1.56M | `converted` | `lfm2moe` | `Q4_K_M` | 15.4 GB | 13.1s | `none (converted)` · `Q4_K_M` (15.4 GB) | — |
| 46 | 56 | [`unsloth/Qwen3-4B-Instruct-2507-GGUF`](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) | 1.54M | `converted` | `qwen3` | `UD-Q4_K_XL` | 2.5 GB | 16.1s | `none (converted)` · `UD-Q4_K_XL` (2.5 GB) | — |
| 47 | 58 | [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) | 1.50M | `unsupported` | `qwen4exp` | `Q4_K_M` | 36.1 GB | 8.8s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 48 | 60 | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) | 1.43M | `unsupported` | `qwen35` | `Q4_K_M` | 5.8 GB | 4.2s | `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` | [log](reports/logs/05-chat-template-compiler.log) |
| 49 | 61 | [`mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/mradermacher/Qwen3.8-27B-Fable-5-Coding-Distilled-GGUF) | 1.42M | `converted` | `qwen35` | `Q4_K_M` | 16.8 GB | 13.0s | `none (converted)` · `Q4_K_M` (16.8 GB) | — |
| 50 | 62 | [`DeepBeepMeep/Wan2.1`](https://huggingface.co/DeepBeepMeep/Wan2.1) | 1.41M | `converted` | `qwen35` | `Q4_K_M` | 16.8 GB | 13.2s | `none (converted)` · `Q4_K_M` (16.8 GB) | — |
| 51 | 63 | [`tencent/Hy-MT2-7B-GGUF`](https://huggingface.co/tencent/Hy-MT2-7B-GGUF) | 1.40M | `unsupported` | `hunyuan-dense` | `Q4_K_M` | 4.6 GB | 4.0s | `unsupported architecture: hunyuan-dense` | [log](reports/logs/02-unsupported-architecture.log) |
| 52 | 64 | [`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) | 1.37M | `unsupported` | `qwen4exp` | `UD-Q4_K_XL` | 36.2 GB | 3.4s | `unsupported tensor rank or storage for role: token_embd.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 53 | 65 | [`mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-9B-Kimi-k3-Distilled-GGUF) | 1.35M | `converted` | `qwen35` | `Q4_K_M` | 5.8 GB | 7.5s | `none (converted)` · `Q4_K_M` (5.8 GB) | — |
| 54 | 66 | [`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) | 1.34M | `unsupported` | `qwen4exp` | `Q4_K_M` | 37.3 GB | 4.0s | `unsupported tensor rank or storage for role: output_hc_down.weight` | [log](reports/logs/01-qwen4exp-tensor-rank-storage.log) |
| 55 | 67 | [`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | 1.33M | `converted` | `qwen3moe` | `UD-Q4_K_XL` | 17.7 GB | 9.2s | `none (converted)` · `UD-Q4_K_XL` (17.7 GB) | — |
| 56 | 68 | [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 1.32M | `unsupported` | `qwen35` | `IQ3_S` | 11.8 GB | 3.5s | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | [log](reports/logs/03-tensor-encoding-moe-embedding.log) |
| 57 | 69 | [`HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF`](https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF) | 1.29M | `converted` | `qwen35` | `IQ4_XS` | 15.7 GB | 12.2s | `none (converted)` · `IQ4_XS` (15.7 GB) | — |
| 58 | 71 | [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | 1.26M | `unsupported` | `inkling2_loop` | `Q8_0` | 27.8 GB | 4.4s | `unsupported configuration token/context capacities` | [log](reports/logs/06-inkling2-context-capacity.log) |
| 59 | 72 | [`ggml-org/Qwen3.8-27B-GGUF`](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) | 1.25M | `unsupported` | `qwen35` | `Q4_K_M` | 19.4 GB | 2.4s | `missing required tensor: blk.0.attn_qkv.weight` | [log](reports/logs/09-missing-tensor-metadata.log) |
| 60 | 73 | [`DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF) | 1.21M | `unsupported` | `qwen35` | `Q4_K_M` | 16.5 GB | 2.8s | `tokenizer.chat_template:3142:8: multiple module namespace identities cannot be captured by macros` | [log](reports/logs/05-chat-template-compiler.log) |

---

## Methodology & Reproducibility

- **Source commit:** `6db14d6` (`main`, post-PR [#123](https://github.com/loom-fun/loom-port/pull/123))
- **`loom-port` build:** nightly wheel `loom-port 0.2.0.dev0` (`40c6eb6`)
- **Discovery:** Hugging Face Hub `text-generation` / LLM GGUF repositories sorted by `downloads`, streamed via `draft_sync.iter_candidate_checkpoints()` until exact `500` non-skipped checkpoints were attempted.
- **Selection policy:** `loom_draft.DEFAULT_QUANT` priority list with deterministic tie-breaking (`plain > UD-`, shallower path, unsplit/fewer parts, shorter basename, lexicographic) and size-aware fallback (`max_gb=50`).
- **Header-only sparse fetch:** Bounded GGUF header reads (`<= 64 MiB` via HTTP `Range` requests) written into sparse local files sized to the Hub LFS entry, then passed to `loom-port` (`--prefill-capacity 512`, read-only, no uploads).
- **Developer diagnostic capture:** Every unsupported model was re-run with full stdout/stderr capture, `loom-model-inspect --catalog`, GGUF scalar metadata extraction, and Jinja chat template context extraction (`264 / 264`, `0` capture errors).
