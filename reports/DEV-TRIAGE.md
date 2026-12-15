# `loom-port` Developer Triage & Diagnostic Log Bundle (Top 500 Sweep v2)

> Full diagnostic bundle for all **264 unsupported Hugging Face LLM GGUF models** from the post-PR [#123](https://github.com/loom-fun/loom-port/pull/123) top-500 non-skipped sweep (`loom-port 0.2.0.dev0`, commit `40c6eb6`, sweep commit `6db14d6`, run date `2026-12-14`).

Each grouped `.log` file below contains, for **every single failing model** in that category:
1. Exact Hugging Face repository, commit revision, GGUF filename/split count, quant, size, and `context_length`.
2. Reproducible `loom-port` CLI command.
3. **Complete, untruncated `loom-port` stdout/stderr** (all multiline diagnostics preserved).
4. **`loom-model-inspect --catalog` summary** (encoding histogram, tensors referenced by the error message, and global + `blk.0` tensor ranks/shapes/encodings).
5. **GGUF scalar metadata** (architecture hyperparameters + tokenizer metadata).
6. **Exact Jinja `tokenizer.chat_template` lines** around the failing line/column whenever a chat template compiler error occurred.

- Machine-readable JSONL (all 264 diagnostics): [`reports/unsupported-diagnostics.jsonl`](unsupported-diagnostics.jsonl)
- Full 500-model CSV (with `unsupported_category`, `unsupported_bucket`, `detail`, and `log_file` populated on every row): [`reports/top500-v2-attempted.csv`](top500-v2-attempted.csv)
- Main executive report: [`REPORT.md`](../REPORT.md)

---

## Failure Categories Ordered by Download Impact

| Priority | Category | Repos | Downloads | Diagnostic Log File | Top Specific Error Buckets |
| ---: | --- | ---: | ---: | --- | --- |
| 1 | **Qwen4Exp tensor rank / storage / schema** | 52 | 80.97M | [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log) | `unsupported tensor rank or storage for role: token_embd.weight` (38), `unsupported tensor rank or storage for role: output_hc_down.weight` (9), `unsupported tensor rank or storage for role: per_layer_token_embd.weight` (1) |
| 2 | **Tensor encoding / MoE / embedding** | 45 | 29.94M | [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` (15), `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` (3), `qwen3next capability: layer 0 shared_gate unsupported encoding 8` (3) |
| 3 | **Unsupported GGUF architecture** | 43 | 26.80M | [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log) | `unsupported architecture: dflash` (5), `unsupported architecture: strata-ple` (3), `unsupported architecture: bert` (3) |
| 4 | **Context / prefill / loop capacity (Inkling2)** | 16 | 18.09M | [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log) | `unsupported configuration token/context capacities` (14), `unsupported format or context/prefill capacities` (1), `unsupported varying Inkling loop` (1) |
| 5 | **Chat template compiler rejection** | 34 | 14.36M | [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log) | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` (6), `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` (3), `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` (3) |
| 6 | **Kernel template selection (select-templates)** | 11 | 11.49M | [`reports/logs/07-kernel-template-selection.log`](logs/07-kernel-template-selection.log) | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` (11) |
| 7 | **Missing required tensor / metadata** | 7 | 8.24M | [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log) | `missing required tensor: blk.0.attn_qkv.weight` (3), `missing required tensor: blk.15.attn_k.weight` (1), `missing required tensor: blk.24.attn_k.weight` (1) |
| 8 | **Tokenizer / EOS policy mismatch** | 37 | 7.34M | [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log) | `publication disagrees with declared EOS identity for selected layout` (19), `publication requires <|endoftext|>` (5), `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama-bpe'; supply --tokenizer` (2) |
| 9 | **Decoder geometry / rotary policy** | 10 | 1.55M | [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log) | `unsupported decoder geometry or rotary policy` (8), `unsupported LongRoPE factor geometry` (1), `unsupported architecture feature: glm4.rope.dimension_sections` (1) |
| 10 | **Other admission checks** | 9 | 1.24M | [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log) | `unsupported architecture feature: qwen3.pooling_type` (2), `inconsistent Qwen numerical or unsupported rotary facts` (2), `Qwen configuration requires supported layer identities and SSM facts` (2) |
| | **Total** | **264** | **200.02M** | 10 grouped log files | |

---

## Highest-Leverage Engineering Findings (From Full Logs & Catalogs)

### 1. `qwen4exp` Tensor Rank / Storage / Schema (`52` repos · `80.97M` downloads)
- **Log:** [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log)
- **Primary failures:** `unsupported tensor rank or storage for role: token_embd.weight` (`38` repos, `58.9M` dl), `output_hc_down.weight` (`9` repos, `6.3M` dl), `per_layer_token_embd.weight` (`1` repo, `11.2M` dl), plus `missing required tensor: token_embd.weight` (`1`) and `missing required metadata: qwen4exp.block_count` (`1`).
- **Top repro:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, 2-part split, `30.44M` dl) and `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` (`Q4_K_M`, single file, `7.11M` dl).

### 2. Tensor Encoding / MoE / Embedding Capabilities (`45` repos · `29.94M` downloads)
- **Log:** [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log)
- **Primary failures:**
  - `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` (`16` repos, incl. 1 split) — custom/IQ quants (`IQ2_S`, `IQ3_S`, `IQ4_XS`, `GSQ`/`RCO`).
  - `qwen35moe capability: layer {0,1,10,39} expert_gate unsupported encoding {8,13,22}` (`8` repos) and `qwen3next capability: layer {0,1} {shared_gate,expert_down} unsupported encoding {8,13}` (`6` repos) — `q8_0` (`8`) and `q5_K` (`13`) on MoE expert gates/projections (e.g. `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, `unsloth/Qwen3.6-35B-A3B-GGUF`).
  - `gemma4` MoE / PLE tensors: `blk.*.ffn_down_exps.weight` (`2` repos, `6.63M` dl — `unsloth/gemma-4-26B-A4B-it-GGUF`), `per_layer_token_embd.weight` (`2` repos, `3.35M` dl).

### 3. Unsupported GGUF Architectures (`43` repos · `26.80M` downloads)
- **Log:** [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log)
- **Highest-volume architectures:** `dflash` (`5` repos, `6.26M` dl), `bert` (`3` repos, `3.02M` dl), `strata-ple` (`3` repos, `2.80M` dl), `t5encoder` (`2` repos, `2.49M` dl), `hunyuan-dense` (`2` repos, `1.84M` dl), `strata-embd` (`2` repos, `1.76M` dl), `k2-horizon` (`2` repos, `1.71M` dl), `bailingmoe3` (`4` repos, `0.88M` dl), `nemotron_h_moe` (`3` repos, `0.82M` dl).

### 4. Inkling2 Context / Prefill / Loop Capacities (`16` repos · `18.09M` downloads)
- **Log:** [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log)
- **Primary failures:** `unsupported configuration token/context capacities` (`14` repos, `17.84M` dl), `unsupported format or context/prefill capacities` (`1`), `unsupported varying Inkling loop` (`1`).
- **Top repro:** `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_XL`, `context_length=1048576`, `context_capacity=32768`, `8.49M` dl).

### 5. Chat Template Compiler Rejections (`34` repos · `14.36M` downloads)
- **Log:** [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log)
- **Primary failures** (exact failing Jinja lines are embedded in the log for all 31 line-numbered errors):
  - `assistant body contains an unsupported repeated semantic sequence` (`10` repos across lines 43/91/221/223/234 — mostly `gemma4` fine-tunes).
  - `mutable count-derived scalar alias has no supported target definition` (`5` repos — lines 50/263).
  - `multiple module namespace identities cannot be captured by macros` (`4` repos — lines 3141/3142/3278/3429).
  - `tool envelope has no literal closing boundary` (`3` repos — line 106).
  - `GGUF has no selectable chat template` (`3` repos).

### 6. Numerical Kernel Template Selection — `select-templates` (`11` repos · `11.49M` downloads)
- **Log:** [`reports/logs/07-kernel-template-selection.log`](logs/07-kernel-template-selection.log)
- **Important discovery from full logs:** Previously misclassified under chat templates because the last line says `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected`. The full log shows `loom-port: native Loom operation failed` with both `<llm.projection.project_packed>` and `<loom_port.qwen.output_encoding>` rejecting `all_rejected` on `qwen35` models whose `output.weight` (or tied `token_embd.weight`) uses **`bf16 (30)`** (`4` DavidAU repos), **`q5_K (13)`** (`4` turintech Artemis repos), **`q4_K (12)`** (`ggml-org/Qwen3.5-4B-GGUF`), or **`q1_0 (41)`** (`2` Bonsai-27B repos).

### 7. Missing Required Tensor / Metadata (`7` repos · `8.24M` downloads)
- **Log:** [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log)
- **Primary failures:** `missing required tensor: blk.0.attn_qkv.weight` (`3` repos, incl. `ggml-org/Qwen3.8-27B-GGUF`), `blk.15.attn_k.weight` / `blk.24.attn_k.weight` (`2` turintech `gemma4` E2B/E4B repos), `qwen3vl.block_count` (`1`), `phi3.rope.scaling.attn_factor` (`1`).

### 8. Tokenizer / EOS Policy Mismatches (`37` repos · `7.34M` downloads)
- **Log:** [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log)
- **Primary failures:** `publication disagrees with declared EOS identity for selected layout` (`19` repos — `llama`/`qwen2`/`phi3`), `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre ...` (`11` repos — `gpt2/llama-bpe`, `llama/default`, `gpt2/minicpm5`, `gpt2/tekken`, `gpt2/llama4`, `gpt2/smaug-bpe`), `publication requires <|endoftext|>` (`5` Granite repos), `special_tokens.c:256: too many distinct special token prefixes: 98 > 16` (`1`), `tokenizer_materialization.cc:32: exact unnormalized added-token matching` (`1`).

### 9. Decoder Geometry / Rotary Policy (`10` repos · `1.55M` downloads)
- **Log:** [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log)
- **Primary failures:** `unsupported decoder geometry or rotary policy` (`8` repos — `lfm2`/`llama`), `unsupported LongRoPE factor geometry` (`1`), `unsupported architecture feature: glm4.rope.dimension_sections` (`1`).

### 10. Other Admission Checks (`9` repos · `1.24M` downloads)
- **Log:** [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log)
- **Primary failures:** `qwen3.pooling_type` (`2` embedding models), `inconsistent Qwen numerical or unsupported rotary facts` (`2`), `Qwen configuration requires supported layer identities and SSM facts` (`2`), `unsupported selected routing operation geometry` (`1`), `unsupported decoder routing policy` (`1`), `PLE physical table does not contain every logical hash row` (`1`).

