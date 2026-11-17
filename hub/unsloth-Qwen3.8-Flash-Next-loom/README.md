---
base_model: unsloth/Qwen3.8-Flash-Next-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- speculative-decoding
- mtp
- vision
- image-text-to-text
---

# Qwen3.8-Flash-Next (UD-Q4_K_XL) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`), generated on an AMD Ryzen AI Max+ 395 "Strix Halo" with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
git clone https://github.com/loom-fun/loom-skills
loom-skills/skills/loom-setup/scripts/install_loom.sh ~/loom-13628412621 ci:13628412621
source ~/loom-13628412621/.venv/bin/activate
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3.8-Flash-Next-loom/resolve/main/model.json --materialize=copy --output=Qwen3.8-Flash-Next-loom
loom-serve --model=Qwen3.8-Flash-Next-loom/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

This package needs an hrx-loom development build (hrx-loom 0.2.0.dev0, ROCm/hrx-system `314238a8`, CI artifact `13628412621`); the PyPI release does not run it yet. `install_loom.sh` downloads that wheel with an authenticated GitHub CLI (`gh auth login`). **These instructions expire on 2026-11-22**, when GitHub deletes the CI artifact; after that the package's SDK pin has to be refreshed to a newer build (or a PyPI release that has the features), and this card republished.

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

AMD Radeon AI PRO R9700 (gfx1201, 32 GB): this package does not fit its 32 GB (it needs about 118 GB).

## Performance vs llama.cpp

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 34.4 | 41.9 | +22 % | 51.6 | 81 % | 34.2 |
| decode tok/s, 2k context | 30.8 | 35.2 | +14 % | 45.8 | 77 % | 29.3 |
| decode tok/s, 32k context | 24.2 | 33.2 | +37 % | 42.7 | 78 % | 24.0 |
| prefill tok/s, 1k document | 417.9 | 1143.9 | +174 % | 4829.0 | 24 % | 327.4 |
| prefill tok/s, 2k document | 442.3 | 1154.6 | +161 % | 4770.8 | 24 % | 352.4 |
| prefill tok/s, 8k document | 451.8 | 1179.0 | +161 % | 4651.1 | 25 % | 359.0 |
| prefill tok/s, 16k document | 425.5 | 1203.6 | +183 % | 4646.6 | 26 % | 340.2 |
| prefill tok/s, 32k document | 378.7 | 1196.2 | +216 % | 4637.6 | 26 % | 309.5 |
| 4 streams, aggregate decode tok/s | 57.2 | 67.6 | +18 % | 135.1 | 50 % | 55.5 |
| speculative decoding, drafted tokens accepted | — | 77 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1371`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP (unsloth/Qwen3.8-Flash-Next-GGUF / mtp-Qwen3.8-Flash-Next-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:unsloth/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf -ngl 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model hf:unsloth/Qwen3.8-Flash-Next-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf -ngl 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D05), Linux; hrx-loom `0.2.0.dev0` (hrx-system `314238a`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300576).
- ¹ Measured 2026-11-11; device not recorded; hrx-loom unknown; source: [DevLab Dispatch run 43100466508](https://github.com/loom-fun/loom-skills/actions/runs/43100466508/job/130790234113).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300576). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 52 %, decode at 2k 42 %, decode at 32k 38 %; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, medium, high, xhigh (default xhigh) |
| speculative decoding | ✅ | MTP, depth 3, on by default; drafter [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | result |
|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (61/61) ¹ |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ² |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ² |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ² |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ² |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ² |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ² |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ² |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ² |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | — not applicable |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable |

- ¹ [DevLab Dispatch run 43100466508](https://github.com/loom-fun/loom-skills/actions/runs/43100466508/job/130790232964), 2026-11-11; device not recorded; hrx-loom unknown.
- ² [DevLab Dispatch run 43100466508](https://github.com/loom-fun/loom-skills/actions/runs/43100466508/job/130790234113), LEVEL=full, 2026-11-11; device not recorded; hrx-loom unknown.
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `d2be038`; hrx-loom `0.2.0.dev0` (hrx-system `314238a`); card generator `d2be038`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) @ `766911a`, `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf`
- drafter: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) @ `766911a`, `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
- projector: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) @ `766911a`, `mmproj-BF16.gguf`
