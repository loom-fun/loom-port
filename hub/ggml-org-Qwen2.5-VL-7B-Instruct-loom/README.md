---
base_model: ggml-org/Qwen2.5-VL-7B-Instruct-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- vision
- image-text-to-text
---

# Qwen2.5-VL-7B-Instruct (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF) (`Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen2.5-VL-7B-Instruct-loom/resolve/main/model.json --materialize=copy --output=Qwen2.5-VL-7B-Instruct
```

Serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-serve --model=Qwen2.5-VL-7B-Instruct/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=21000000000
```

Serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-serve --model=Qwen2.5-VL-7B-Instruct/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 46.2 | 47.9 | +4 % | 49.4 | 97 % | 44.2 |
| decode tok/s, 2k context | 43.6 | 45.1 | +3 % | 48.2 | 94 % | 43.3 |
| decode tok/s, 32k context | 21.8 | 33.6 | +54 % | 34.8 | 97 % | 32.2 |
| prefill tok/s, 1k document | 1383.9 | 1910.9 | +38 % | 4452.4 | 43 % | 1092.9 |
| prefill tok/s, 2k document | 1395.0 | 2005.5 | +44 % | 4386.0 | 46 % | 1113.5 |
| prefill tok/s, 8k document | 1249.1 | 1791.0 | +43 % | 4025.6 | 44 % | 982.2 |
| prefill tok/s, 16k document | 1062.1 | 1613.9 | +52 % | 3628.1 | 44 % | 833.6 |
| prefill tok/s, 32k document | 807.2 | 1188.9 | +47 % | 3029.8 | 39 % | 645.4 |
| 4 streams, aggregate decode tok/s | 142.5 | 177.9 | +25 % | 191.7 | 93 % | 141.6 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43392598780](https://github.com/loom-fun/loom-skills/actions/runs/43392598780/job/131775918554).
- Strix Halo performance measured on programs `53df3ff`; the default path of this package (sha256 `6f5ddb5`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision fa10a00e8f; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `53df3ff` on 2026-11-14: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087878)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43392598780](https://github.com/loom-fun/loom-skills/actions/runs/43392598780/job/131775918554). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 107.6 | 116.5 | +8 % | 140.3 | 83 % | 115.4 |
| decode tok/s, 2k context | 104.0 | 107.9 | +4 % | 136.7 | 79 % | 112.3 |
| decode tok/s, 32k context | 68.7 | 69.8 | +2 % | 98.8 | 71 % | 84.8 |
| prefill tok/s, 1k document | 4388.9 | 5924.4 | +35 % | 16149.4 | 37 % | 3149.7 |
| prefill tok/s, 2k document | 4381.9 | 6295.6 | +44 % | 15908.4 | 40 % | 3253.4 |
| prefill tok/s, 8k document | 3934.2 | 5801.6 | +47 % | 14601.3 | 40 % | 2985.4 |
| prefill tok/s, 16k document | 3385.0 | 5173.5 | +53 % | 13159.6 | 39 % | 2630.7 |
| prefill tok/s, 32k document | 2647.9 | 3768.3 | +42 % | 10989.5 | 34 % | 2094.4 |
| 4 streams, aggregate decode tok/s | 292.7 | 424.6 | +45 % | 543.9 | 78 % | 358.9 |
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
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-132564945399, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087870).
- Radeon AI PRO R9700 performance measured on programs `53df3ff`; the default path of this package (sha256 `6f5ddb5`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision fa10a00e8f; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087870). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `8c1dac1`).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | — | not applicable |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 128,000 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (58/58) ¹ | ✅ pass (58/58) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | — not applicable | — not applicable |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token (1 EOG steps); top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token (1 EOG steps); top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676032), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676011), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-132579169517, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676032), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676011), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-132579169517, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43721362070](https://github.com/loom-fun/loom-skills/actions/runs/43721362070/job/132837019534), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43721368522](https://github.com/loom-fun/loom-skills/actions/runs/43721368522/job/132835931192), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-132835931149, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF) @ `508edd0`, `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf`
- projector: [ggml-org/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF) @ `508edd0`, `mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf`
