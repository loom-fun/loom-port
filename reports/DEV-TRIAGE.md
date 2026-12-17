# `loom-port` Conversion Analysis & Developer Triage (Top 500 Sweep)

> Read-only sweep of the **top 500 non-skipped Hugging Face LLM GGUF repositories** (`sort=downloads`) through `loom-port 0.2.0.dev0` (nightly wheel built from `c78994a`, [run 49972560275](https://github.com/loom-fun/loom-port/actions/runs/49972560275), wheel sha256 `b61c6e73d5e4…`) with sweep scripts from `main` `c78994a`. Run date `2026-12-17`. Zero uploads.

<!-- KEY-TAKEAWAYS -->

## Outcome

| Metric | This run | Baseline (2026-12-15) | Change |
| --- | ---: | ---: | ---: |
| Converted | **411 / 500 (82.2%)** | 236 / 500 (47.2%) | +175 |
| Unsupported by `loom-port` | **89** | 264 | -175 |
| Sweep errors | 0 | 0 | |
| Hub repos scanned to reach 500 attempts | 660 | 655 | +5 |
| Skipped before export | 160 | 155 | +5 |
| Downloads covered by converted models | 292.99M (82.4%) | 124.67M | |
| Wall time (8 workers) | 721s | 540s | |
| Header-only bytes fetched | 6.12 GiB | 6.08 GiB | |

Datasets:
- All 500 attempted checkpoints, every cell populated, with a `v2_state` column: [`reports/top500-v4-attempted.csv`](top500-v4-attempted.csv)
- All 160 skipped candidates: [`reports/top500-v4-skipped.csv`](top500-v4-skipped.csv)
- Machine-readable diagnostics for all 89 unsupported models: [`reports/unsupported-diagnostics.jsonl`](unsupported-diagnostics.jsonl)

Each grouped `.log` file contains, for every failing model in that category: the Hugging Face repo, revision, GGUF file/split count, quant, size and context; a repro command; the complete `loom-port` stdout/stderr; a `loom-model-inspect --catalog` summary (encoding histogram, tensors named by the error, global and `blk.0` tensors); GGUF architecture and tokenizer metadata; the offending `tokenizer.chat_template` lines when the chat template compiler rejected it; and the model's v2 result.

---

## Changes Since v2 (Per Checkpoint)

| v2 result → v3 result | Checkpoints |
| --- | ---: |
| `converted` → `converted` | 226 |
| `unsupported` → `converted` | 174 |
| `unsupported` → `unsupported` | 80 |
| `new` → `converted` | 11 |
| `new` → `unsupported` | 9 |
| v2 attempts no longer in the v3 top 500 | 20 |

### Newly converted (174, unsupported in v2)

| Hub # | Checkpoint | Downloads | Arch | Quant | v2 rejection |
| ---: | --- | ---: | --- | --- | --- |
| 1 | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 34.96M | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 2 | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | 13.85M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: per_layer_token_embd.weight` |
| 7 | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | 7.82M | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 8 | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) | 7.72M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 9 | [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | 6.11M | `gemma4` | `UD-Q4_K_XL` | `unsupported tensor name, shape or encoding: blk.*.ffn_down_exps.weight` |
| 14 | [`synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF) | 4.99M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 19 | [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | 3.43M | `qwen35moe` | `UD-Q4_K_XL` | `qwen35moe capability: layer 39 expert_gate unsupported encoding 13` |
| 21 | [`turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF`](https://huggingface.co/turintech/Nemotron-3.5-Bolt-E4B-Artemis-GGUF) | 3.36M | `gemma4` | `Q4_K_XL` | `unsupported ordinary embedding geometry or encoding: per_layer_token_embd.weight` |
| 24 | [`byteshape/Qwen3.8-27B-GGUF`](https://huggingface.co/byteshape/Qwen3.8-27B-GGUF) | 2.86M | `qwen35` | `IQ4_XS` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 25 | [`turintech/gemma-4-E2B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E2B-it-Artemis-GGUF) | 2.77M | `gemma4` | `Q3_K_L` | `missing required tensor: blk.15.attn_k.weight` |
| 27 | [`DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF) | 2.74M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 33 | [`huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF) | 2.31M | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 34 | [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | 2.28M | `qwen35moe` | `UD-Q4_K_XL` | `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` |
| 37 | [`turintech/gemma-4-E4B-it-Artemis-GGUF`](https://huggingface.co/turintech/gemma-4-E4B-it-Artemis-GGUF) | 2.15M | `gemma4` | `Q4_0` | `missing required tensor: blk.24.attn_k.weight` |
| 38 | [`dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF`](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF) | 2.15M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 40 | [`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) | 2.07M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 41 | [`ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF) | 2.05M | `qwen35` | `IQ3_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 42 | [`DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF) | 2.01M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 45 | [`bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF`](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) | 1.94M | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:64:9: tagged source contains an unsupported structural capture` |
| 48 | [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | 1.90M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 51 | [`turintech/Qwen3.5-4B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-4B-Artemis-GGUF) | 1.84M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 53 | [`turintech/Qwen3.5-9B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-9B-Artemis-GGUF) | 1.80M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 56 | [`lmstudio-community/Qwen4-35B-A3B-GGUF`](https://huggingface.co/lmstudio-community/Qwen4-35B-A3B-GGUF) | 1.77M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 60 | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) | 1.64M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 61 | [`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) | 1.63M | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 67 | [`tencent/Hy-MT2-7B-GGUF`](https://huggingface.co/tencent/Hy-MT2-7B-GGUF) | 1.44M | `hunyuan-dense` | `Q4_K_M` | `unsupported architecture: hunyuan-dense` |
| 68 | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) | 1.43M | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` |
| 72 | [`bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF) | 1.32M | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 73 | [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | 1.31M | `qwen35` | `IQ3_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 78 | [`turintech/Qwen3.5-2B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-2B-Artemis-GGUF) | 1.26M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 79 | [`ggml-org/Qwen3.8-27B-GGUF`](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) | 1.25M | `qwen35` | `Q4_K_M` | `missing required tensor: blk.0.attn_qkv.weight` |
| 86 | [`turintech/Qwen3.5-0.8B-Artemis-GGUF`](https://huggingface.co/turintech/Qwen3.5-0.8B-Artemis-GGUF) | 1.17M | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 115 | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-GGUF) | 899.4K | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:50:8: mutable count-derived scalar alias has no supported target definition` |
| 116 | [`AtomicChat/Qwen4-35B-A3B-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF) | 866.2K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output.weight` |
| 118 | [`ukisai/Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | 865.8K | `qwen4exp` | `Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 122 | [`HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced`](https://huggingface.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced) | 836.7K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 126 | [`openbmb/MiniCPM5-2B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) | 791.6K | `llama` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/minicpm5'; supply --tokenizer` |
| 134 | [`bartowski/Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) | 738.8K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 135 | [`unsloth/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF) | 736.0K | `gemma4` | `UD-Q4_K_XL` | `unsupported tensor name, shape or encoding: blk.*.ffn_down_exps.weight` |
| 136 | [`InternScience/Sage-A1.5-Q8_0-GGUF`](https://huggingface.co/InternScience/Sage-A1.5-Q8_0-GGUF) | 732.6K | `qwen35moe` | `Q8_0` | `qwen35moe capability: layer 0 expert_gate unsupported encoding 8` |
| 139 | [`llmfan46/Qwen3-Coder-Next-Uncensored-Heretic-GGUF`](https://huggingface.co/llmfan46/Qwen3-Coder-Next-Uncensored-Heretic-GGUF) | 721.2K | `qwen3next` | `Q4_K_M` | `qwen3next capability: layer 0 shared_gate unsupported encoding 8` |
| 145 | [`unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) | 685.8K | `gemma4` | `UD-Q4_K_XL` | `unsupported ordinary embedding geometry or encoding: per_layer_token_embd.weight` |
| 155 | [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) | 622.8K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 163 | [`Kujirachan/Qwen4-35B-A3B-CHiPS-Abliterated-GGUF`](https://huggingface.co/Kujirachan/Qwen4-35B-A3B-CHiPS-Abliterated-GGUF) | 593.9K | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 165 | [`huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF) | 586.2K | `qwen35moe` | `Q8_0` | `qwen35moe capability: layer 0 expert_gate unsupported encoding 8` |
| 174 | [`ggml-org/models-moved`](https://huggingface.co/ggml-org/models-moved) | 543.5K | `phi2` | `Q8_0` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/<missing>'; supply --tokenizer` |
| 175 | [`HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP`](https://huggingface.co/HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP) | 536.9K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 178 | [`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | 498.3K | `nemotron_h_moe` | `Q8_0` | `unsupported architecture: nemotron_h_moe` |
| 184 | [`unsloth/Qwen3.5-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF) | 482.9K | `qwen35moe` | `UD-Q4_K_XL` | `qwen35moe capability: layer 10 expert_gate unsupported encoding 13` |
| 191 | [`bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | 475.4K | `llama` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama-bpe'; supply --tokenizer` |
| 196 | [`ggml-org/Qwen3.5-4B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) | 445.0K | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 197 | [`tencent/Hy-MT2-1.8B-GGUF`](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF) | 439.2K | `hunyuan-dense` | `Q4_K_M` | `unsupported architecture: hunyuan-dense` |
| 203 | [`benthecarman/Qwen4-35B-A3B-uncensored-GGUF`](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-GGUF) | 427.7K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 208 | [`master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-RP-Uncensored-GGUF) | 417.8K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 210 | [`unsloth/Phi-4-mini-instruct-GGUF`](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF) | 414.1K | `phi3` | `Q4_K_M` | `lib/loom_port/tokenizer_materialization.cc:32: INVALID_ARGUMENT; token convention requires exact unnormalized added-token matching` |
| 212 | [`Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF`](https://huggingface.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF) | 410.9K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 219 | [`DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF) | 375.9K | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 221 | [`rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled-GGUF`](https://huggingface.co/rico03/Qwen4-35B-A3B-Claude-Opus-Reasoning-Distilled-GGUF) | 372.2K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 222 | [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | 372.1K | `gemma4` | `Q4_0` | `unsupported tensor name, shape or encoding: blk.*.ffn_down.weight` |
| 226 | [`ibm-granite/granite-4.2-8b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF) | 365.0K | `granite` | `Q4_K_M` | `publication requires <\|endoftext\|>` |
| 229 | [`ggml-org/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) | 355.7K | `gemma4` | `Q8_0` | `unsupported tensor name, shape or encoding: blk.*.ffn_gate_up_exps.weight` |
| 231 | [`ibm-granite/granite-4.2-3b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF) | 350.7K | `granite` | `Q4_K_M` | `publication requires <\|endoftext\|>` |
| 243 | [`webAI-Official/TwIL-LM3`](https://huggingface.co/webAI-Official/TwIL-LM3) | 327.5K | `smollm3` | `Q4_K_M` | `tokenizer.chat_template:59:10: conditional namespace rebinding has ambiguous identity` |
| 244 | [`Mungert/DeepSeek-R1-Distill-Llama-70B-GGUF`](https://huggingface.co/Mungert/DeepSeek-R1-Distill-Llama-70B-GGUF) | 325.5K | `llama` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 245 | [`AtomicChat/Ling-3.0-flash-GGUF`](https://huggingface.co/AtomicChat/Ling-3.0-flash-GGUF) | 322.1K | `bailingmoe3` | `IQ2_S` | `unable to admit complete GGUF split set: cannot read split primary; unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 248 | [`ibm-granite/granite-4.2-30b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-30b-GGUF) | 318.6K | `granite` | `Q4_K_M` | `publication requires <\|endoftext\|>` |
| 253 | [`bloomer010/Ling-3.0-tiny-GGUF`](https://huggingface.co/bloomer010/Ling-3.0-tiny-GGUF) | 306.5K | `bailingmoe3` | `Q4_K_XL` | `unsupported architecture: bailingmoe3` |
| 256 | [`Esobold/EsoTest_GGUFs`](https://huggingface.co/Esobold/EsoTest_GGUFs) | 303.1K | `gemma4` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gemma4/<missing>'; supply --tokenizer` |
| 258 | [`openbmb/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | 299.0K | `minicpm5_moe` | `Q4_K_M` | `unsupported architecture: minicpm5_moe` |
| 259 | [`bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | 295.6K | `nemotron_h_moe` | `Q4_K_M` | `unsupported architecture: nemotron_h_moe` |
| 262 | [`unsloth/Qwen3-Coder-Next-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF) | 290.6K | `qwen3next` | `UD-Q4_K_XL` | `qwen3next capability: layer 0 expert_down unsupported encoding 13` |
| 265 | [`ggml-org/Qwen3.5-0.8B-GGUF`](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) | 287.8K | `qwen35` | `Q8_0` | `missing required tensor: blk.0.attn_qkv.weight` |
| 270 | [`unsloth/GLM-4.7-Flash-GGUF`](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) | 282.8K | `deepseek2` | `UD-Q4_K_XL` | `unsupported architecture: deepseek2` |
| 271 | [`HuggingFaceBio/Carbon-8B-GGUF`](https://huggingface.co/HuggingFaceBio/Carbon-8B-GGUF) | 280.5K | `llama` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 272 | [`llmfan46/gemma-4-26B-A4B-it-ultra-uncensored-heretic-GGUF`](https://huggingface.co/llmfan46/gemma-4-26B-A4B-it-ultra-uncensored-heretic-GGUF) | 278.9K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:221:12: assistant body contains an unsupported repeated semantic sequence` |
| 279 | [`HuggingFaceBio/Carbon-3B-GGUF`](https://huggingface.co/HuggingFaceBio/Carbon-3B-GGUF) | 269.2K | `llama` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 282 | [`miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF`](https://huggingface.co/miaomiao1233/Qwen4-35B-A3B-Uncensored-Q8-GGUF) | 268.2K | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 286 | [`DavidAU/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-MTP-GGUF) | 263.0K | `qwen35` | `Q4_K_M` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 291 | [`unsloth/gemma-4-26B-A4B-it-qat-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | 256.0K | `gemma4` | `UD-Q4_K_XL` | `unsupported ordinary embedding geometry or encoding: token_embd.weight` |
| 296 | [`unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF) | 252.7K | `qwen2` | `UD-Q4_K_XL` | `publication disagrees with declared EOS identity for selected layout` |
| 304 | [`LiquidAI/LFM2.5-350M-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF) | 244.8K | `lfm2` | `Q4_K_M` | `unsupported decoder geometry or rotary policy` |
| 308 | [`culturerevolt/gemma-4-12b-heretic-abliterated-GGUF`](https://huggingface.co/culturerevolt/gemma-4-12b-heretic-abliterated-GGUF) | 241.6K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 314 | [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | 234.3K | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 315 | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF) | 234.1K | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` |
| 318 | [`mfielding92/UD-2.0-Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GGUF`](https://huggingface.co/mfielding92/UD-2.0-Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GGUF) | 229.9K | `qwen35moe` | `UD-Q4_K_XL` | `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` |
| 320 | [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic) | 228.8K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 330 | [`LiquidAI/LFM2.5-VL-450M-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-GGUF) | 214.1K | `lfm2` | `Q4_K_M` | `unsupported decoder geometry or rotary policy` |
| 331 | [`bartowski/SmolLM2-135M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 212.4K | `llama` | `Q4_K_M` | `unsupported decoder geometry or rotary policy` |
| 339 | [`unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF) | 204.1K | `qwen3next` | `UD-Q4_K_XL` | `qwen3next capability: layer 1 expert_down unsupported encoding 13` |
| 344 | [`LiquidAI/LFM2.5-VL-1.6B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF) | 202.4K | `lfm2` | `Q4_K_M` | `tokenizer.chat_template:43:12: assistant body contains an unsupported repeated semantic sequence` |
| 345 | [`lmstudio-community/Bonsai-27B-GGUF`](https://huggingface.co/lmstudio-community/Bonsai-27B-GGUF) | 201.4K | `qwen35` | `Q1_0` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 351 | [`ngquocvinh/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ngquocvinh/Qwen4-35B-A3B-GGUF) | 197.7K | `qwen4exp` | `Q4_K_XL` | `unsupported tensor rank or storage for role: blk.*.ffn_down_exps.weight` |
| 355 | [`Xylolabs/Qwen4-35B-A3B-GGUF`](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF) | 195.1K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 356 | [`unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF) | 194.5K | `qwen2` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 360 | [`Nanbeige/Nanbeige4.3-3B-GGUF`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) | 191.5K | `nanbeige` | `Q4_K_M` | `unsupported architecture: nanbeige` |
| 365 | [`unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF) | 187.4K | `qwen2` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 366 | [`M4-ai/TinyMistral-248M-v2-Instruct-GGUF`](https://huggingface.co/M4-ai/TinyMistral-248M-v2-Instruct-GGUF) | 187.2K | `llama` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 368 | [`empero-ai/Qwythos-9B-v2-GGUF`](https://huggingface.co/empero-ai/Qwythos-9B-v2-GGUF) | 185.3K | `qwen35` | `Q4_K_M` | `inconsistent Qwen numerical or unsupported rotary facts` |
| 375 | [`Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/Quat3rnion/Qwen4-35B-A3B-abliterated-GGUF) | 180.1K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 380 | [`ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF`](https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF) | 176.1K | `qwen3vlmoe` | `Q4_K_M` | `tokenizer.chat_template:56:12: namespace and JSON rebinding has ambiguous identity` |
| 383 | [`LiquidAI/LFM2-700M-GGUF`](https://huggingface.co/LiquidAI/LFM2-700M-GGUF) | 173.6K | `lfm2` | `Q4_K_M` | `unsupported decoder geometry or rotary policy` |
| 386 | [`soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF`](https://huggingface.co/soyaakinohara/Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF) | 170.1K | `qwen4exp` | `MXFP4` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 387 | [`LiquidAI/LFM2.5-8B-A1B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) | 169.9K | `lfm2moe` | `Q4_K_M` | `unsupported selected routing operation geometry` |
| 389 | [`bartowski/Llama-3.3-70B-Instruct-GGUF`](https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF) | 169.2K | `llama` | `Q4_K_M` | `unsupported decoder geometry or rotary policy` |
| 393 | [`ggml-org/Voxtral-Mini-3B-2507-GGUF`](https://huggingface.co/ggml-org/Voxtral-Mini-3B-2507-GGUF) | 167.3K | `llama` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/tekken'; supply --tokenizer` |
| 396 | [`llmfan46/gemma-4-31B-it-uncensored-heretic-v1-GGUF`](https://huggingface.co/llmfan46/gemma-4-31B-it-uncensored-heretic-v1-GGUF) | 165.5K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:234:12: assistant body contains an unsupported repeated semantic sequence` |
| 406 | [`dongfangshuo/Qwen4-35B-A3B-Uncensored-Abliterated-GGUF`](https://huggingface.co/dongfangshuo/Qwen4-35B-A3B-Uncensored-Abliterated-GGUF) | 161.0K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 407 | [`HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced`](https://huggingface.co/HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced) | 160.5K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 408 | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF) | 159.6K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 413 | [`aimeri/Qwen4-35B-A3B-heretic-uncensored-GGUF`](https://huggingface.co/aimeri/Qwen4-35B-A3B-heretic-uncensored-GGUF) | 155.1K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 416 | [`bartowski/Ling-3.2-air-GGUF`](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) | 154.0K | `bailingmoe3` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 422 | [`bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF`](https://huggingface.co/bartowski/huihui-ai_Qwen3-Coder-Next-abliterated-GGUF) | 151.2K | `qwen3next` | `Q4_K_M` | `qwen3next capability: layer 0 shared_gate unsupported encoding 8` |
| 426 | [`bartowski/LingSante-3.1-air-VL-GGUF`](https://huggingface.co/bartowski/LingSante-3.1-air-VL-GGUF) | 150.0K | `bailingmoe3` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 428 | [`MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/MouseWurX/Qwen4-35B-A3B-Uncensored-GGUF) | 148.2K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 430 | [`DavidAU/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking-NEO-CODE-Di-IMatrix-MAX-GGUF`](https://huggingface.co/DavidAU/Qwen3.6-40B-Claude-4.6-Opus-Deckard-Heretic-Uncensored-Thinking-NEO-CODE-Di-IMatrix-MAX-GGUF) | 147.1K | `qwen35` | `Q4_K_M` | `Qwen configuration requires supported layer identities and SSM facts` |
| 431 | [`bartowski/BAAI_AREX-Base-GGUF`](https://huggingface.co/bartowski/BAAI_AREX-Base-GGUF) | 146.7K | `qwen35moe` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 434 | [`bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF) | 145.5K | `qwen2` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 436 | [`lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF`](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF) | 144.2K | `gemma4` | `Q4_0` | `unsupported tensor name, shape or encoding: blk.*.ffn_down.weight` |
| 444 | [`dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF`](https://huggingface.co/dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF) | 141.9K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 445 | [`unsloth/Qwen3.5-122B-A10B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF) | 141.8K | `qwen35moe` | `UD-IQ3_S` | `qwen35moe capability: layer 0 expert_gate unsupported encoding 22` |
| 447 | [`shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw`](https://huggingface.co/shoemoney/qwen4-35b-a3b-shoemoney-ai-gguf-uncensored-nsfw) | 138.7K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 452 | [`ggml-org/Qwen3.6-27B-GGUF`](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) | 137.3K | `qwen35` | `Q4_K_M` | `missing required tensor: blk.0.attn_qkv.weight` |
| 453 | [`aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF`](https://huggingface.co/aimlapi/Qwen4-35B-A3B-Uncensored-Abliterated-GSQ-RCO-GGUF) | 137.1K | `qwen4exp` | `IQ3_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 457 | [`unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF`](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF) | 132.9K | `llama` | `UD-Q4_K_XL` | `tokenizer.chat_template:272:79: assistant framing contains an unclassified non-finite value` |
| 459 | [`mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF`](https://huggingface.co/mradermacher/Huihui-Qwen3-8B-abliterated-v2-GGUF) | 131.9K | `qwen3` | `Q4_K_M` | `GGUF has no selectable chat template` |
| 460 | [`Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF`](https://huggingface.co/Qwara/Qwen4-35B-A3B-Unsloth-abliterated-GGUF) | 131.7K | `qwen4exp` | `UD-Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 466 | [`kitaniai/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored-GGUF) | 130.0K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 467 | [`SupraLabs/Supra2-100M-Instruct`](https://huggingface.co/SupraLabs/Supra2-100M-Instruct) | 128.7K | `qwen3` | `F16` | `publication disagrees with declared EOS identity for selected layout` |
| 468 | [`bartowski/microsoft_Phi-4-mini-instruct-GGUF`](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF) | 128.1K | `phi3` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 470 | [`yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF`](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF) | 126.8K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 478 | [`unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF) | 124.3K | `qwen3` | `UD-Q4_K_XL` | `publication disagrees with declared EOS identity for selected layout` |
| 483 | [`bartowski/Gryphe_Qwen4-35B-A3B-StyleTune-GGUF`](https://huggingface.co/bartowski/Gryphe_Qwen4-35B-A3B-StyleTune-GGUF) | 123.4K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 484 | [`prism-ml/Bonsai-27B-gguf`](https://huggingface.co/prism-ml/Bonsai-27B-gguf) | 122.9K | `qwen35` | `Q1_0` | `select-templates cannot resolve template.apply against template family <loom_port.qwen.output_encoding>: all_rejected` |
| 486 | [`bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF`](https://huggingface.co/bartowski/huihui-ai_Qwen3-14B-abliterated-GGUF) | 121.1K | `qwen3` | `Q4_K_M` | `GGUF has no selectable chat template` |
| 496 | [`SolsticeAI/Qwen4-35B-A3B-GGUF`](https://huggingface.co/SolsticeAI/Qwen4-35B-A3B-GGUF) | 117.6K | `qwen4exp` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 497 | [`mradermacher/Qwen4-35B-A3B-GGUF`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-GGUF) | 117.4K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 498 | [`bartowski/j4n4_Flux-35B-A3B-CyberAgent-GGUF`](https://huggingface.co/bartowski/j4n4_Flux-35B-A3B-CyberAgent-GGUF) | 117.2K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 500 | [`mradermacher/gemma-4-26B-A4B-it-ultra-uncensored-heretic-i1-GGUF`](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-ultra-uncensored-heretic-i1-GGUF) | 116.5K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:119:31: unsupported payload filter in format analysis: dictsort` |
| 512 | [`mradermacher/Qwen4-35B-A3B-OBLITERATED-i1-GGUF`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-OBLITERATED-i1-GGUF) | 112.4K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 516 | [`BoldingBuilds/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/BoldingBuilds/Qwen4-35B-A3B-Abliterated-GGUF) | 111.3K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 519 | [`HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP`](https://huggingface.co/HauhauCS/Gemma4-31B-QAT-Uncensored-HauhauCS-Balanced-MTP) | 108.7K | `gemma4` | `Q4_K_M` | `tokenizer.chat_template:223:12: assistant body contains an unsupported repeated semantic sequence` |
| 522 | [`bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF) | 108.2K | `qwen2` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 526 | [`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | 107.0K | `nemotron_h_moe` | `UD-Q4_K_XL` | `unsupported architecture: nemotron_h_moe` |
| 531 | [`bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/bartowski/ukisai_Swift-Qwen4-35B-A3B-GGUF) | 105.2K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: output_hc_down.weight` |
| 532 | [`webAI-Official/TwIL-8B`](https://huggingface.co/webAI-Official/TwIL-8B) | 105.2K | `granite` | `Q4_K_M` | `publication requires <\|endoftext\|>` |
| 534 | [`AtomicChat/Qwen3.8-27B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen3.8-27B-Uncensored-GGUF) | 103.3K | `qwen35` | `Q4_K_M` | `unsupported ordinary embedding geometry or encoding: token_embd.weight` |
| 539 | [`DavidAU/OpenAi-GPT-oss-20b-abliterated-uncensored-NEO-Imatrix-gguf`](https://huggingface.co/DavidAU/OpenAi-GPT-oss-20b-abliterated-uncensored-NEO-Imatrix-gguf) | 102.2K | `gpt-oss` | `Q8_0` | `unsupported tensor name, shape or encoding: blk.*.ffn_gate_exps.weight` |
| 543 | [`runmyai/Flint-40B-TokenWing`](https://huggingface.co/runmyai/Flint-40B-TokenWing) | 101.4K | `flint` | `UD-Q4_K_XL` | `unsupported tensor name, shape or encoding: blk.*.ffn_gate_exps.weight` |
| 547 | [`prithivMLmods/Qwen4-35B-A3B-GGUF`](https://huggingface.co/prithivMLmods/Qwen4-35B-A3B-GGUF) | 101.2K | `qwen4exp` | `Q5_K_S` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 553 | [`mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-i1-GGUF`](https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic-i1-GGUF) | 99.4K | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:50:8: mutable count-derived scalar alias has no supported target definition` |
| 555 | [`unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF`](https://huggingface.co/unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF) | 98.8K | `qwen3next` | `UD-Q4_K_XL` | `qwen3next capability: layer 1 expert_down unsupported encoding 13` |
| 557 | [`bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF) | 98.4K | `llama` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 562 | [`bartowski/Qwen_Qwen3.5-122B-A10B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.5-122B-A10B-GGUF) | 96.9K | `qwen35moe` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 566 | [`unsloth/flint-GGUF`](https://huggingface.co/unsloth/flint-GGUF) | 96.2K | `flint` | `UD-Q4_K_XL` | `unsupported tensor name, shape or encoding: blk.*.ffn_gate_exps.weight` |
| 568 | [`empero-ai/Qwythos-9B-Claude-Mythos-5-1M-GGUF`](https://huggingface.co/empero-ai/Qwythos-9B-Claude-Mythos-5-1M-GGUF) | 95.9K | `qwen35` | `Q4_K_M` | `inconsistent Qwen numerical or unsupported rotary facts` |
| 582 | [`bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF) | 92.7K | `qwen2` | `Q4_K_M` | `publication disagrees with declared EOS identity for selected layout` |
| 585 | [`Sakura721/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF`](https://huggingface.co/Sakura721/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF) | 92.2K | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:106:16: tool envelope has no literal closing boundary` |
| 595 | [`mradermacher/translategemma-4b-it-GGUF`](https://huggingface.co/mradermacher/translategemma-4b-it-GGUF) | 90.6K | `gemma3` | `Q4_K_M` | `tokenizer.chat_template:257:18: expression token count exceeds compiler limit` |
| 596 | [`mradermacher/Eleutheria-i1-GGUF`](https://huggingface.co/mradermacher/Eleutheria-i1-GGUF) | 90.4K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 597 | [`NousResearch/Hermes-2-Pro-Mistral-7B-GGUF`](https://huggingface.co/NousResearch/Hermes-2-Pro-Mistral-7B-GGUF) | 90.3K | `llama` | `Q4_K_M` | `publication requires <\|endoftext\|>` |
| 600 | [`mradermacher/Laguna-S-2.1-Uncensored-Heretic-i1-GGUF`](https://huggingface.co/mradermacher/Laguna-S-2.1-Uncensored-Heretic-i1-GGUF) | 90.0K | `laguna` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 602 | [`mradermacher/Qwen3.5-122B-A10B-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-122B-A10B-i1-GGUF) | 89.9K | `qwen35moe` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 603 | [`mradermacher/Qwen4-35B-A3B-StyleTune-i1-GGUF`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-StyleTune-i1-GGUF) | 89.5K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 606 | [`hletrd/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/hletrd/Qwen4-35B-A3B-Uncensored-GGUF) | 88.9K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 607 | [`mradermacher/Qwen3.5-122B-A10B-abliterated-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-122B-A10B-abliterated-i1-GGUF) | 88.7K | `qwen35moe` | `IQ2_S` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` |
| 610 | [`bartowski/Qwen_Qwen3-Coder-Next-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3-Coder-Next-GGUF) | 87.9K | `qwen3next` | `Q4_K_M` | `qwen3next capability: layer 0 shared_gate unsupported encoding 8` |
| 616 | [`AtomicChat/Qwen3.8-27B-GGUF`](https://huggingface.co/AtomicChat/Qwen3.8-27B-GGUF) | 87.2K | `qwen35` | `Q4_K_M` | `unsupported ordinary embedding geometry or encoding: token_embd.weight` |
| 618 | [`mradermacher/Qwen4-35B-A3B-RP-Uncensored-i1-GGUF`](https://huggingface.co/mradermacher/Qwen4-35B-A3B-RP-Uncensored-i1-GGUF) | 87.1K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 623 | [`ggml-org/GLM-OCR-GGUF`](https://huggingface.co/ggml-org/GLM-OCR-GGUF) | 86.7K | `glm4` | `Q8_0` | `unsupported architecture feature: glm4.rope.dimension_sections` |
| 625 | [`lmstudio-community/Muse-Glimmer-30B-GGUF`](https://huggingface.co/lmstudio-community/Muse-Glimmer-30B-GGUF) | 86.3K | `muse-glimmer` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gpt2/llama4'; supply --tokenizer` |
| 628 | [`ggml-org/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF) | 85.5K | `gemma4` | `Q4_K_M` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'gemma4/<missing>'; supply --tokenizer` |
| 629 | [`bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF`](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF) | 85.5K | `llama` | `Q4_K_M` | `tokenizer.chat_template:54:28: current namespace field has no dominating literal reset` |
| 639 | [`huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF`](https://huggingface.co/huihui-ai/Huihui-CyberStrike-OffSec-35B-abliterated-GGUF) | 83.8K | `qwen35moe` | `Q8_0` | `qwen35moe capability: layer 0 expert_gate unsupported encoding 8` |
| 645 | [`yasutoshi-lab/Qwen4-35B-A3B-GGUF`](https://huggingface.co/yasutoshi-lab/Qwen4-35B-A3B-GGUF) | 82.6K | `qwen4exp` | `Q4_K_M` | `unsupported tensor rank or storage for role: token_embd.weight` |

### Still unsupported, different error (22)

| Hub # | Checkpoint | v2 error | v3 error |
| ---: | --- | --- | --- |
| 52 | [`peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF`](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) | `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` | `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` |
| 59 | [`OsaurusAI/Diplodocus-preview-GGUF`](https://huggingface.co/OsaurusAI/Diplodocus-preview-GGUF) | `unsupported architecture: k2-horizon` | `tokenizer.chat_template:845:4: assistant call contains an unsupported repeated semantic sequence over request data` |
| 75 | [`DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF) | `tokenizer.chat_template:3142:8: multiple module namespace identities cannot be captured by macros` | `tokenizer.chat_template:3120:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` |
| 76 | [`ttindall/Qwen3.8-27B-Defiance-Uncensored-MTP-GGUF`](https://huggingface.co/ttindall/Qwen3.8-27B-Defiance-Uncensored-MTP-GGUF) | `tokenizer.chat_template:3141:8: multiple module namespace identities cannot be captured by macros` | `tokenizer.chat_template:3119:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` |
| 77 | [`DavidAU/LFM2.5-24B-A2B-Turbo-Brilliance-50X-NEO-MAX-Imatrix-GGUF`](https://huggingface.co/DavidAU/LFM2.5-24B-A2B-Turbo-Brilliance-50X-NEO-MAX-Imatrix-GGUF) | `tokenizer.chat_template:3278:8: multiple module namespace identities cannot be captured by macros` | `tokenizer.chat_template:3256:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` |
| 147 | [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding: d2t (GGML type 27)` |
| 186 | [`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | `unsupported configuration token/context capacities` |
| 193 | [`AtomicChat/Inkling-2-Mini-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) | `unsupported architecture: inkling2` | `unsupported configuration token/context capacities` |
| 213 | [`peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF`](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF) | `qwen35moe capability: layer 1 expert_gate unsupported encoding 13` | `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` |
| 228 | [`DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-V2.0-200x-NEO-GGUF`](https://huggingface.co/DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-V2.0-200x-NEO-GGUF) | `unsupported tensor rank or storage for role: token_embd.weight` | `tokenizer.chat_template:5:12: assistant body contains an unsupported repeated semantic sequence` |
| 312 | [`DavidAU/Qwen3.8-27B-Ultimate-Heretic-Uncensored-Turbo-Brilliance-V2.0-50x-NEO-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-Ultimate-Heretic-Uncensored-Turbo-Brilliance-V2.0-50x-NEO-GGUF) | `tokenizer.chat_template:3429:8: multiple module namespace identities cannot be captured by macros` | `tokenizer.chat_template:3399:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` |
| 374 | [`onicubag/xTTSv2-GGUF`](https://huggingface.co/onicubag/xTTSv2-GGUF) | `unsupported architecture: gpt2` | `missing required tensor: token_embd.weight` |
| 450 | [`ponzles/Agentic-Harness-3D-Coder-GGUF`](https://huggingface.co/ponzles/Agentic-Harness-3D-Coder-GGUF) | `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` | `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` |
| 504 | [`ponzles/Agentic-Harness-Coder-GGUF`](https://huggingface.co/ponzles/Agentic-Harness-Coder-GGUF) | `tokenizer.chat_template:263:8: mutable count-derived scalar alias has no supported target definition` | `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` |
| 513 | [`IFM/K2-Horizon-3.7B-GGUF`](https://huggingface.co/IFM/K2-Horizon-3.7B-GGUF) | `unsupported architecture: k2-horizon` | `tokenizer.chat_template:723:4: assistant call contains an unsupported repeated semantic sequence over request data` |
| 529 | [`Quant-Cartel/SorcererLM-8x22b-iMat-GGUF`](https://huggingface.co/Quant-Cartel/SorcererLM-8x22b-iMat-GGUF) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'llama/default'; supply --tokenizer` |
| 530 | [`ggml-org/TML-d24-varloop-research-GGUF`](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF) | `unsupported varying Inkling loop` | `unsupported configuration token/context capacities` |
| 583 | [`Belluxx/base-models-lib`](https://huggingface.co/Belluxx/base-models-lib) | `unsupported architecture: gpt2` | `token convention infer-eot: native ID/piece mismatch for <\|endoftext\|> at 50256` |
| 586 | [`llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF`](https://huggingface.co/llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-GGUF) | `tokenizer.chat_template:152:12: tagged source contains an unsupported structural capture` | `analyzed assistant frame has no native special terminal: "\u000a</think>\u000a\u000a"` |
| 601 | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | `unsupported Qwen4Exp Hadamard expert rotation or symmetric Q2_0` |
| 640 | [`Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF`](https://huggingface.co/Abiray/Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-GGUF) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding` | `unsupported configuration token/context capacities` |
| 653 | [`SassyDiffusion/Qwen3.6-35B-A3B-heretic-MTP-GGUF`](https://huggingface.co/SassyDiffusion/Qwen3.6-35B-A3B-heretic-MTP-GGUF) | `qwen35moe capability: layer 39 expert_gate unsupported encoding 13` | `token convention unused-control: native ID/piece mismatch for [PAD248073] at 248073` |

### New entrants (20 not seen in v2: 11 converted, 9 unsupported)

| Hub # | Checkpoint | Downloads | Arch | Quant | v3 result |
| ---: | --- | ---: | --- | --- | --- |
| 385 | [`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) | 172.9K | `qwen4exp` | `Q4_K_XL` | `unable to admit complete GGUF split set: conflicting split metadata facts` |
| 394 | [`joshuaswarren/SelfForge-35B`](https://huggingface.co/joshuaswarren/SelfForge-35B) | 166.4K | `qwen4exp` | `Q4_K_M` | converted |
| 476 | [`mradermacher/Ling-3.0-flash-VL-i1-GGUF`](https://huggingface.co/mradermacher/Ling-3.0-flash-VL-i1-GGUF) | 124.5K | `bailingmoe3` | `IQ2_S` | `unsupported tensor name, shape or encoding: blk.*.attn_v_b.weight` |
| 487 | [`HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced`](https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced) | 120.9K | `qwen4exp` | `IQ4_XS` | `unsupported tensor rank or storage for role: token_embd.weight` |
| 541 | [`Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF) | 101.7K | `qwen3next` | `Q4_K_M` | converted |
| 564 | [`bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF`](https://huggingface.co/bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF) | 96.7K | `kimi-linear` | `Q4_K_M` | `unsupported architecture: kimi-linear` |
| 570 | [`mradermacher/Qwen3.5-122B-A10B-Claude-Distill-v2-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-122B-A10B-Claude-Distill-v2-i1-GGUF) | 95.6K | `qwen35moe` | `IQ2_S` | converted |
| 588 | [`unsloth/Nemotron-3-Nano-30B-A3B-GGUF`](https://huggingface.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF) | 91.7K | `nemotron_h_moe` | `UD-Q4_K_XL` | `unsupported tensor rank or storage for role: blk.*.ffn_up_shexp.weight` |
| 590 | [`mradermacher/Qwen3.5-122B-A10B-Claude-distill-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.5-122B-A10B-Claude-distill-i1-GGUF) | 91.2K | `qwen35moe` | `IQ2_S` | converted |
| 599 | [`bartowski/Qwen_Qwen3.5-35B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3.5-35B-A3B-GGUF) | 90.2K | `qwen35moe` | `Q4_K_M` | converted |
| 604 | [`DavidAU/Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-L-Uncensored-NM-DAU-NEO-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-TWIN-TURBO-Fable-Cold-Fusion-709-L-Uncensored-NM-DAU-NEO-MTP-GGUF) | 89.3K | `qwen35` | `Q4_K_M` | `tokenizer.chat_template:169:5: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prove` |
| 617 | [`OpenferenceLabs/Qwen4-35B-A3B-GGUF`](https://huggingface.co/OpenferenceLabs/Qwen4-35B-A3B-GGUF) | 87.2K | `qwen4exp` | `Q4_K_M` | converted |
| 619 | [`unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF) | 87.1K | `llama` | `UD-Q4_K_XL` | converted |
| 621 | [`mradermacher/Ling-3.2-air-Uncensored-i1-GGUF`](https://huggingface.co/mradermacher/Ling-3.2-air-Uncensored-i1-GGUF) | 87.0K | `bailingmoe3` | `IQ2_S` | `unsupported plain decoder RoPE scaling` |
| 634 | [`master-is-six/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/master-is-six/Qwen4-35B-A3B-Uncensored-GGUF) | 84.7K | `qwen4exp` | `Q4_K_M` | converted |
| 642 | [`mradermacher/Huihui-MiroThinker-v1.0-72B-abliterated-i1-GGUF`](https://huggingface.co/mradermacher/Huihui-MiroThinker-v1.0-72B-abliterated-i1-GGUF) | 83.0K | `qwen2` | `Q4_K_M` | `unsupported plain decoder RoPE scaling` |
| 655 | [`bartowski/Ornith-1.5-122B-GGUF`](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) | 81.1K | `qwen35moe` | `IQ2_S` | converted |
| 656 | [`0bserverx/Muse-Glimmer-30B-Heretic-Uncensored-GGUF`](https://huggingface.co/0bserverx/Muse-Glimmer-30B-Heretic-Uncensored-GGUF) | 81.0K | `muse-glimmer` | `Q4_K_M` | converted |
| 658 | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) | 80.5K | `minicpm5_moe` | `Q4_K_M` | `missing required metadata: minicpm5_moe.expert_gating_func` |
| 660 | [`mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-i1-GGUF`](https://huggingface.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-i1-GGUF) | 80.2K | `qwen35` | `Q4_K_M` | converted |

---

## Failure Categories Ordered by Download Impact

| Priority | Category | Repos | v2 Repos | Downloads | Diagnostic Log File | Top Specific Error Buckets |
| ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | **Unsupported GGUF architecture** | 29 | 44 | 21.96M | [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log) | `unsupported architecture: dflash` (5), `unsupported architecture: strata-ple` (3), `unsupported architecture: bert` (3) |
| 2 | **Context / prefill / loop capacity (Inkling2)** | 20 | 17 | 21.58M | [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log) | `unsupported configuration token/context capacities` (19), `unsupported format or context/prefill capacities` (1) |
| 3 | **Chat template compiler rejection** | 13 | 32 | 9.35M | [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log) | `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` (4), `tokenizer.chat_template:845:4: assistant call contains an unsupported repeated semantic sequence over request data` (1), `tokenizer.chat_template:3120:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` (1) |
| 4 | **Qwen4Exp tensor rank / storage / schema** | 3 | 53 | 3.84M | [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log) | `missing required tensor: token_embd.weight` (1), `missing required metadata: qwen4exp.block_count` (1), `unsupported tensor rank or storage for role: token_embd.weight` (1) |
| 5 | **Missing required tensor / metadata** | 3 | 6 | 2.17M | [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log) | `missing required metadata: qwen3vl.block_count` (1), `missing required tensor: token_embd.weight` (1), `missing required metadata: minicpm5_moe.expert_gating_func` (1) |
| 6 | **Other admission checks** | 12 | 10 | 1.56M | [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log) | `PLE physical table does not contain every logical hash row` (2), `unsupported architecture feature: qwen3.pooling_type` (2), `unsupported plain decoder RoPE scaling` (2) |
| 7 | **Tensor encoding / MoE / embedding** | 4 | 52 | 1.10M | [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log) | `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding: d2t (GGML type 27)` (1), `unable to read bounded GGUF metadata: invalid GGUF tensor rank` (1), `unsupported tensor name, shape or encoding: blk.*.attn_v_b.weight` (1) |
| 8 | **Tokenizer / EOS policy mismatch** | 4 | 31 | 0.67M | [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log) | `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'llama/default'; supply --tokenizer` (3), `external/hrx+/runtime/src/iree/tokenizer/special_tokens.c:256: RESOURCE_EXHAUSTED; too many distinct special token prefixes: 98 > 16` (1) |
| 9 | **Decoder geometry / rotary policy** | 1 | 8 | 0.32M | [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log) | `unsupported decoder geometry or rotary policy` (1) |
| | **Total** | **89** | **264** | **62.54M** | 9 grouped log files | |

---

## Per-Category Detail

<!-- CATEGORY-NOTES -->

### 1. Unsupported GGUF architecture (`29` repos · `21.96M` downloads)
- **Log:** [`reports/logs/02-unsupported-architecture.log`](logs/02-unsupported-architecture.log)
- **Architectures:** `dflash` (5), `strata-ple` (3), `bert` (3), `t5encoder` (2), `strata-embd` (2), `acestep-dit` (1), `yue2` (1), `eagle3` (1)
- **Error buckets:**
  - `unsupported architecture: dflash` — 5 repo(s), 6.56M downloads
  - `unsupported architecture: strata-ple` — 3 repo(s), 3.31M downloads
  - `unsupported architecture: bert` — 3 repo(s), 3.16M downloads
  - `unsupported architecture: t5encoder` — 2 repo(s), 2.94M downloads
  - `unsupported architecture: strata-embd` — 2 repo(s), 1.83M downloads
  - `unsupported architecture: acestep-dit` — 1 repo(s), 903.1K downloads
  - `unsupported architecture: yue2` — 1 repo(s), 760.1K downloads
  - `unsupported architecture: eagle3` — 1 repo(s), 622.5K downloads
  - …and 11 more distinct buckets in the log
- **Top repros:** [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) (`Q8_0`, 1 part(s), ctx `262144`, 2.75M dl); [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) (`Q4_K_M`, 1 part(s), ctx `1048576`, 2.50M dl); [`city96/umt5-xxl-encoder-gguf`](https://huggingface.co/city96/umt5-xxl-encoder-gguf) (`Q4_K_M`, 1 part(s), ctx `512`, 2.45M dl)

### 2. Context / prefill / loop capacity (Inkling2) (`20` repos · `21.58M` downloads)
- **Log:** [`reports/logs/06-inkling2-context-capacity.log`](logs/06-inkling2-context-capacity.log)
- **Architectures:** `inkling2_loop` (18), `inkling2` (1), `llama` (1)
- **Error buckets:**
  - `unsupported configuration token/context capacities` — 19 repo(s), 21.43M downloads
  - `unsupported format or context/prefill capacities` — 1 repo(s), 150.4K downloads
- **Top repros:** [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `1048576`, 9.76M dl); [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) (`Q8_0`, 1 part(s), ctx `1048576`, 5.68M dl); [`ggml-org/Inkling-2-Mini-GGUF`](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) (`Q8_0`, 1 part(s), ctx `1048576`, 1.30M dl)

### 3. Chat template compiler rejection (`13` repos · `9.35M` downloads)
- **Log:** [`reports/logs/05-chat-template-compiler.log`](logs/05-chat-template-compiler.log)
- **Architectures:** `qwen35` (7), `k2-horizon` (2), `lfm2moe` (1), `gemma4` (1), `qwen35moe` (1), `qwen4exp` (1)
- **Error buckets:**
  - `tokenizer.chat_template:363:17: value codec contains additional literal or capture framing` — 4 repo(s), 2.46M downloads
  - `tokenizer.chat_template:845:4: assistant call contains an unsupported repeated semantic sequence over request data` — 1 repo(s), 1.68M downloads
  - `tokenizer.chat_template:3120:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` — 1 repo(s), 1.29M downloads
  - `tokenizer.chat_template:3119:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` — 1 repo(s), 1.27M downloads
  - `tokenizer.chat_template:3256:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` — 1 repo(s), 1.27M downloads
  - `tokenizer.chat_template:1:1: no supported assistant content emission was found` — 1 repo(s), 568.4K downloads
  - `tokenizer.chat_template:5:12: assistant body contains an unsupported repeated semantic sequence` — 1 repo(s), 359.9K downloads
  - `tokenizer.chat_template:3399:6: cold reasoning effort is rewritten from history loop state; a single request admission domain cannot be prov` — 1 repo(s), 236.1K downloads
  - …and 2 more distinct buckets in the log
- **Top repros:** [`peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF`](https://huggingface.co/peculiar-ragdoll/Dirk-Qwen3.8-27B-GGUF) (`UD-Q4_K_XL`, 1 part(s), ctx `262144`, 1.80M dl); [`OsaurusAI/Diplodocus-preview-GGUF`](https://huggingface.co/OsaurusAI/Diplodocus-preview-GGUF) (`Q4_K_M`, 1 part(s), ctx `524288`, 1.68M dl); [`DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF`](https://huggingface.co/DavidAU/Qwen3.8-27B-Turbo-Brilliance-50X-Reasoning-Instruct-NEO-MAX-MTP-GGUF) (`Q4_K_M`, 1 part(s), ctx `262144`, 1.29M dl)

### 4. Qwen4Exp tensor rank / storage / schema (`3` repos · `3.84M` downloads)
- **Log:** [`reports/logs/01-qwen4exp-tensor-rank-storage.log`](logs/01-qwen4exp-tensor-rank-storage.log)
- **Architectures:** `qwen4exp` (3)
- **Error buckets:**
  - `missing required tensor: token_embd.weight` — 1 repo(s), 3.47M downloads
  - `missing required metadata: qwen4exp.block_count` — 1 repo(s), 250.9K downloads
  - `unsupported tensor rank or storage for role: token_embd.weight` — 1 repo(s), 120.9K downloads
- **Top repros:** [`agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) (`IQ4_NL`, 1 part(s), ctx `262144`, 3.47M dl); [`Delgon/Qwen3.8-Flash-Next-PLE-GGUF`](https://huggingface.co/Delgon/Qwen3.8-Flash-Next-PLE-GGUF) (`IQ4_NL`, 1 part(s), ctx `None`, 250.9K dl); [`HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced`](https://huggingface.co/HauhauCS/Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced) (`IQ4_XS`, 1 part(s), ctx `1048576`, 120.9K dl)

### 5. Missing required tensor / metadata (`3` repos · `2.17M` downloads)
- **Log:** [`reports/logs/09-missing-tensor-metadata.log`](logs/09-missing-tensor-metadata.log)
- **Architectures:** `qwen3vl` (1), `gpt2` (1), `minicpm5_moe` (1)
- **Error buckets:**
  - `missing required metadata: qwen3vl.block_count` — 1 repo(s), 1.91M downloads
  - `missing required tensor: token_embd.weight` — 1 repo(s), 181.1K downloads
  - `missing required metadata: minicpm5_moe.expert_gating_func` — 1 repo(s), 80.5K downloads
- **Top repros:** [`DeepBeepMeep/MiniMax-H3`](https://huggingface.co/DeepBeepMeep/MiniMax-H3) (`Q4_K_M`, 1 part(s), ctx `None`, 1.91M dl); [`onicubag/xTTSv2-GGUF`](https://huggingface.co/onicubag/xTTSv2-GGUF) (`Q4_K_M`, 1 part(s), ctx `2048`, 181.1K dl); [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) (`Q4_K_M`, 1 part(s), ctx `524288`, 80.5K dl)

### 6. Other admission checks (`12` repos · `1.56M` downloads)
- **Log:** [`reports/logs/10-other-admission-checks.log`](logs/10-other-admission-checks.log)
- **Architectures:** `qwen4exp` (4), `qwen3` (2), `qwen35moe` (2), `dots1` (1), `gpt2` (1), `bailingmoe3` (1), `qwen2` (1)
- **Error buckets:**
  - `PLE physical table does not contain every logical hash row` — 2 repo(s), 397.2K downloads
  - `unsupported architecture feature: qwen3.pooling_type` — 2 repo(s), 368.4K downloads
  - `unable to admit complete GGUF split set: conflicting split metadata facts` — 1 repo(s), 172.9K downloads
  - `unsupported plain decoder RoPE scaling` — 2 repo(s), 169.9K downloads
  - `unsupported decoder routing policy` — 1 repo(s), 94.4K downloads
  - `token convention infer-eot: native ID/piece mismatch for <\|endoftext\|> at 50256` — 1 repo(s), 92.5K downloads
  - `analyzed assistant frame has no native special terminal: "\u000a</think>\u000a\u000a"` — 1 repo(s), 92.0K downloads
  - `unsupported Qwen4Exp Hadamard expert rotation or symmetric Q2_0` — 1 repo(s), 90.0K downloads
  - …and 1 more distinct buckets in the log
- **Top repros:** [`banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF`](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF) (`Q4_K_M`, 1 part(s), ctx `1048576`, 285.7K dl); [`Qwen/Qwen3-Embedding-0.6B-GGUF`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) (`Q8_0`, 1 part(s), ctx `32768`, 285.3K dl); [`QUASAR-QAT/Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-GGUF) (`Q4_K_XL`, 2 part(s), ctx `1048576`, 172.9K dl)

### 7. Tensor encoding / MoE / embedding (`4` repos · `1.10M` downloads)
- **Log:** [`reports/logs/03-tensor-encoding-moe-embedding.log`](logs/03-tensor-encoding-moe-embedding.log)
- **Architectures:** `eagle3` (1), `wan` (1), `bailingmoe3` (1), `nemotron_h_moe` (1)
- **Error buckets:**
  - `unable to read bounded GGUF metadata: unsupported GGUF tensor encoding: d2t (GGML type 27)` — 1 repo(s), 681.0K downloads
  - `unable to read bounded GGUF metadata: invalid GGUF tensor rank` — 1 repo(s), 205.2K downloads
  - `unsupported tensor name, shape or encoding: blk.*.attn_v_b.weight` — 1 repo(s), 124.5K downloads
  - `unsupported tensor rank or storage for role: blk.*.ffn_up_shexp.weight` — 1 repo(s), 91.7K downloads
- **Top repros:** [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) (`Q8_0`, 1 part(s), ctx `131072`, 681.0K dl); [`BigDannyPt/Wan-2.2-Remix-GGUF`](https://huggingface.co/BigDannyPt/Wan-2.2-Remix-GGUF) (`Q4_K_M`, 1 part(s), ctx `None`, 205.2K dl); [`mradermacher/Ling-3.0-flash-VL-i1-GGUF`](https://huggingface.co/mradermacher/Ling-3.0-flash-VL-i1-GGUF) (`IQ2_S`, 1 part(s), ctx `131072`, 124.5K dl)

### 8. Tokenizer / EOS policy mismatch (`4` repos · `0.67M` downloads)
- **Log:** [`reports/logs/04-tokenizer-eos-policy.log`](logs/04-tokenizer-eos-policy.log)
- **Architectures:** `llama` (3), `qwen35` (1)
- **Error buckets:**
  - `cannot reconstruct GGUF tokenizer: unsupported tokenizer.ggml.model/pre 'llama/default'; supply --tokenizer` — 3 repo(s), 539.2K downloads
  - `external/hrx+/runtime/src/iree/tokenizer/special_tokens.c:256: RESOURCE_EXHAUSTED; too many distinct special token prefixes: 98 > 16` — 1 repo(s), 133.3K downloads
- **Top repros:** [`llm-jp/llm-jp-4-33b-thinking-gguf`](https://huggingface.co/llm-jp/llm-jp-4-33b-thinking-gguf) (`Q4_K_M`, 1 part(s), ctx `65536`, 332.9K dl); [`datalab-to/surya-ocr-2.5-gguf`](https://huggingface.co/datalab-to/surya-ocr-2.5-gguf) (`Q8_0`, 1 part(s), ctx `262144`, 133.3K dl); [`Quant-Cartel/SorcererLM-8x22b-iMat-GGUF`](https://huggingface.co/Quant-Cartel/SorcererLM-8x22b-iMat-GGUF) (`IQ2_S`, 1 part(s), ctx `65536`, 106.1K dl)

### 9. Decoder geometry / rotary policy (`1` repos · `0.32M` downloads)
- **Log:** [`reports/logs/08-decoder-geometry-rotary.log`](logs/08-decoder-geometry-rotary.log)
- **Architectures:** `llama` (1)
- **Error buckets:**
  - `unsupported decoder geometry or rotary policy` — 1 repo(s), 319.2K downloads
- **Top repros:** [`ggml-org-dev/test-model-router-download`](https://huggingface.co/ggml-org-dev/test-model-router-download) (`F16`, 1 part(s), ctx `2048`, 319.2K dl)

---

## Architecture Coverage (Top 25)

| Architecture | Attempted | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `qwen35` | 106 | 98 | 8 | 92.5% | 97.96M |
| `qwen4exp` | 62 | 54 | 8 | 87.1% | 98.75M |
| `gemma4` | 41 | 40 | 1 | 97.6% | 28.67M |
| `qwen3` | 39 | 37 | 2 | 94.9% | 10.78M |
| `qwen35moe` | 37 | 34 | 3 | 91.9% | 21.72M |
| `llama` | 28 | 23 | 5 | 82.1% | 6.38M |
| `qwen2` | 25 | 24 | 1 | 96.0% | 6.82M |
| `inkling2_loop` | 18 | 0 | 18 | 0.0% | 20.96M |
| `gemma3` | 10 | 10 | 0 | 100.0% | 1.93M |
| `qwen3vl` | 9 | 8 | 1 | 88.9% | 7.15M |
| `qwen3moe` | 9 | 9 | 0 | 100.0% | 2.54M |
| `lfm2` | 9 | 9 | 0 | 100.0% | 2.39M |
| `qwen3next` | 7 | 7 | 0 | 100.0% | 1.66M |
| `spark2_5` | 6 | 6 | 0 | 100.0% | 4.10M |
| `bailingmoe3` | 6 | 4 | 2 | 66.7% | 1.14M |
| `dflash` | 5 | 0 | 5 | 0.0% | 6.56M |
| `lfm2moe` | 5 | 4 | 1 | 80.0% | 4.17M |
| `qwen2vl` | 5 | 5 | 0 | 100.0% | 1.98M |
| `lfm3` | 5 | 5 | 0 | 100.0% | 1.86M |
| `granite` | 4 | 4 | 0 | 100.0% | 1.14M |
| `nemotron_h_moe` | 4 | 3 | 1 | 75.0% | 0.99M |
| `muse-glimmer` | 4 | 4 | 0 | 100.0% | 0.71M |
| `flint` | 4 | 4 | 0 | 100.0% | 0.48M |
| `strata-ple` | 3 | 0 | 3 | 0.0% | 3.31M |
| `bert` | 3 | 0 | 3 | 0.0% | 3.16M |
| _Other (33 architectures)_ | 46 | 19 | 27 | 41.3% | 18.24M |

## Conversion Rate by Attempt Band

| Attempt Band | Converted | Unsupported | Conversion Rate | Downloads |
| --- | ---: | ---: | ---: | ---: |
| `1–100` | 79 | 21 | 79.0% | 259.8M |
| `101–200` | 82 | 18 | 82.0% | 50.5M |
| `201–300` | 84 | 16 | 84.0% | 22.8M |
| `301–400` | 85 | 15 | 85.0% | 13.4M |
| `401–500` | 81 | 19 | 81.0% | 9.1M |

## Pre-Export Skips (160 across 660 scanned · 87.6M downloads)

| Skip Reason | Repos | Downloads |
| --- | ---: | ---: |
| Exceeds 50 GB cap | 80 | 48.7M |
| No matching quant in priority list | 71 | 31.7M |
| Other skip | 5 | 6.5M |
| Big-endian GGUF v3 | 3 | 0.6M |
| Gated / auth required | 1 | 0.1M |

---

## Methodology & Reproducibility

- **`loom-port`:** nightly wheel `loom_port-0.2.0.dev0-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` from `c78994a9570a94d0da032681a66503a79bf138f7` (HRX `4804a0259e18`).
- **Sweep scripts:** `.github/workflows/scripts` and `reports/tools` at `c78994a9570a94d0da032681a66503a79bf138f7`; `loom_draft.DEFAULT_QUANT` priority list with deterministic tie-breaking, size-aware fallback (`max_gb=50`), `prefill_capacity=512`, 300 s export timeout, 8 workers.
- **Discovery:** `HfApi.list_models(filter="gguf", sort="downloads")` filtered by `draft_sync.is_llm_model`, streamed in rank order until exactly 500 checkpoints were attempted (skips do not count).
- **Header-only fetch:** bounded GGUF header reads via HTTP `Range` into sparse local files sized to the Hub LFS entry; no full weights are downloaded.
- **Diagnostics:** every unsupported model was re-run with full stdout/stderr capture, `loom-model-inspect --catalog`, GGUF scalar metadata, and chat-template context extraction (`89 / 89` captured cleanly).
- **Timing:** converted models took a median 11.29s end to end (7.77s in `loom-port`).
