---
base_model: amd/Qwen3.8-27B-Quark-AWQ-MXFP4
tags:
- loom
- loom-serve
- safetensors
- radeon-r9700
- speculative-decoding
- mtp
- vision
- image-text-to-text
---

# Qwen3.8-27B-Quark-AWQ-MXFP4 for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified safetensors checkpoint [amd/Qwen3.8-27B-Quark-AWQ-MXFP4](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4) (`model.safetensors`), generated on an AMD Radeon AI PRO R9700 with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/amd-Qwen3.8-27B-Quark-AWQ-MXFP4-loom:chat-r9700 --materialize=copy --output=qwen3.8-27b-mxfp4
loom-serve --model=qwen3.8-27b-mxfp4 '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-27b-mxfp4", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 110,592 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 110,592 for its 32 GB. The programs, weights and tokenizer are the same.

AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151): not a target of this package, not measured: the fast path is FP8 WMMA (gfx12); gfx11 (Strix Halo) has none, and the GGUF Q4_K_M card serves it. Owner decision 2026-11-15: MXFP4 safetensors cards have no Strix rows.

## Performance vs vLLM

| metric | vLLM | Loom | margin | roofline | Loom % of roofline |
|---|---|---|---|---|---|
| decode tok/s, short prompt | 10.9 | 77.5 | +611 % | 94.3 | 82 % |
| decode tok/s, 2k context | 10.7 | 77.1 | +621 % | 97.2 | 79 % |
| decode tok/s, 32k context | — | 58.1 | — | 83.5 | 70 % |
| prefill tok/s, 1k document | 1045.4 | 2479.2 | +137 % | 4376.1 | 57 % |
| prefill tok/s, 2k document | 1132.4 | 3138.1 | +177 % | 4358.6 | 72 % |
| prefill tok/s, 8k document | — | 3301.2 | — | 4256.3 | 78 % |
| prefill tok/s, 16k document | — | 3137.1 | — | 4127.2 | 76 % |
| prefill tok/s, 32k document | — | 2851.6 | — | 3891.2 | 73 % |
| 4 streams, aggregate decode tok/s | 19.0 | 132.8 | +599 % | 156.7 | 85 % |
| speculative decoding, drafted tokens accepted | — | 60 % | — | n/a | n/a |

**Methodology**

- Compared: Loom against vLLM ROCm `vllm/0.18.0`; the same checkpoint, the same DevLab runner type, different jobs, the same prompts (llama.cpp cannot read a safetensors checkpoint); Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); both engines are timed by the client (first streamed token and the stream's token rate).
- vLLM measured on 2026-11-16 ([DevLab Dispatch run 43920731237](https://github.com/loom-fun/loom-skills/actions/runs/43920731237/job/133487104076)), Loom on 2026-11-17 ([DevLab Dispatch run 44162729495](https://github.com/loom-fun/loom-skills/actions/runs/44162729495/job/134320648967)): same runner type, different jobs (vLLM was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; vLLM ROCm runs its defaults plus only the server arguments listed below. No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, vLLM 3 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- vLLM ROCm server arguments: `--max-model-len 40960 --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`.
- Not supported / not measured: vLLM ROCm: vLLM's KV cache holds 5600 tokens: the 8k/16k/32k rows are not measured (vLLM reports: GPU KV cache size: 5,600 tokens; Model loading took 23.63 GiB; Available KV cache memory: 1.48 GiB).
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-134320648967, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 44162729495](https://github.com/loom-fun/loom-skills/actions/runs/44162729495/job/134320648967).
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this checkpoint on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `1fa5131`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 46 %, decode at 2k 49 %, decode at 32k 46 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, medium, xhigh (default xhigh) |
| speculative decoding | ✅ | MTP, depth 3, on by default |
| image input | ✅ | OpenAI-style `image_url` parts; projector `model.safetensors` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | result |
|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (89/89) ¹ |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ² |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ² |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ² |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ² |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ² |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ² |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ² |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ² |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable |

- ¹ [DevLab Dispatch run 44162729495](https://github.com/loom-fun/loom-skills/actions/runs/44162729495/job/134320648967), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-134320648967, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ² [DevLab Dispatch run 44162729495](https://github.com/loom-fun/loom-skills/actions/runs/44162729495/job/134320648967), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-134320648967, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `1c503ee`; hrx-loom `0.2.0` (install fingerprint `c6c6e800197899e8`); card generator `c65093d`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [amd/Qwen3.8-27B-Quark-AWQ-MXFP4](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4) @ `93245f7`, `model.safetensors`
- projector: [amd/Qwen3.8-27B-Quark-AWQ-MXFP4](https://huggingface.co/amd/Qwen3.8-27B-Quark-AWQ-MXFP4) @ `93245f7`, `model.safetensors`
