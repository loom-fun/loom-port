---
base_model: unsloth/Qwen3-VL-4B-Instruct-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- vision
- image-text-to-text
---

# Qwen3-VL-4B-Instruct (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) (`Qwen3-VL-4B-Instruct-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3-VL-4B-Instruct-loom/resolve/main/model.json --preset=chat --materialize=copy --output=Qwen3-VL-4B-Instruct
loom-serve --model=Qwen3-VL-4B-Instruct/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=56000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3-VL-4B-Instruct-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=Qwen3-VL-4B-Instruct
loom-serve --model=Qwen3-VL-4B-Instruct/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 187,392 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 187,392, `pool_capacity` 187,392 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 71.1 | 75.3 | +6 % | 86.7 | 87 % | 71.9 |
| decode tok/s, 2k context | 63.5 | 64.8 | +2 % | 77.5 | 84 % | 64.4 |
| decode tok/s, 32k context | 28.6 | 28.5 | +0 % | 30.0 | 95 % | 27.7 |
| prefill tok/s, 1k document | 2071.2 | 2934.0 | +42 % | 7802.6 | 38 % | 1703.7 |
| prefill tok/s, 2k document | 2053.7 | 3013.2 | +47 % | 7509.7 | 40 % | 1642.6 |
| prefill tok/s, 8k document | 1643.1 | 2503.1 | +52 % | 6129.3 | 41 % | 1200.1 |
| prefill tok/s, 16k document | 1249.8 | 1814.9 | +45 % | 4922.7 | 37 % | 886.7 |
| prefill tok/s, 32k document | 838.3 | 1161.1 | +39 % | 3532.1 | 33 % | 599.5 |
| 4 streams, aggregate decode tok/s | 205.0 | 268.2 | +31 % | 303.7 | 88 % | 214.2 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 2–3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300344).
- Strix Halo performance measured on programs `25fc7df`; the default path of this package (sha256 `785956b`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 005ecc67be; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `25fc7df` on 2026-11-14: within the per-row bands (methodology, 2-4 %) of the published values except prefill_16k, prefill_8k (faster, confirmed in 2 runs; new values shown) ([DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087884), [DevLab Dispatch run 43639195821](https://github.com/loom-fun/loom-skills/actions/runs/43639195821/job/132582713311)).
- prefill_16k, prefill_8k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; prefill_16k 1834.6 and 1795.3, prefill_8k 2550.4 and 2455.7); the published value was prefill_16k 1732.6, prefill_8k 2287.9; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300344). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 142.3 | 178.5 | +25 % | 246.1 | 73 % | 162.7 |
| decode tok/s, 2k context | 132.5 | 150.6 | +14 % | 220.0 | 68 % | 149.1 |
| decode tok/s, 32k context | 66.6 | 72.0 | +8 % | 85.0 | 85 % | 72.2 |
| prefill tok/s, 1k document | 6332.3 | 9228.2 | +46 % | 28301.1 | 33 % | 4705.0 |
| prefill tok/s, 2k document | 6256.4 | 9442.1 | +51 % | 27238.7 | 35 % | 4810.2 |
| prefill tok/s, 8k document | 5162.2 | 7905.0 | +53 % | 22231.6 | 36 % | 3996.7 |
| prefill tok/s, 16k document | 4039.0 | 6216.5 | +54 % | 17855.3 | 35 % | 3124.9 |
| prefill tok/s, 32k document | 2805.3 | 3794.9 | +35 % | 12811.4 | 30 % | 2152.5 |
| 4 streams, aggregate decode tok/s | 383.6 | 613.6 | +60 % | 861.8 | 71 % | 513.4 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132564945391, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087915).
- Radeon AI PRO R9700 performance measured on programs `25fc7df`; the default path of this package (sha256 `785956b`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 005ecc67be; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087915). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `f61fc2d`).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 187,392 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (64/64) ¹ | ✅ pass (64/64) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token (1 EOG steps); top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token (1 EOG steps); top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676029), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676017), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945492, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676029), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676017), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945492, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43721362070](https://github.com/loom-fun/loom-skills/actions/runs/43721362070/job/132837019502), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43721368522](https://github.com/loom-fun/loom-skills/actions/runs/43721368522/job/132835931139), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132835931139, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `d2be038`; hrx-loom unknown; card generator `d2be038`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) @ `00c00da`, `Qwen3-VL-4B-Instruct-Q4_K_M.gguf`
- projector: [unsloth/Qwen3-VL-4B-Instruct-GGUF](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) @ `00c00da`, `mmproj-F16.gguf`
