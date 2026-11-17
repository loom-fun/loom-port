---
base_model: unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
---

# Qwen3-30B-A3B-Instruct-2507 (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3-30B-A3B-Instruct-2507-loom/resolve/main/model.json --preset=chat --materialize=copy --output=Qwen3-30B-A3B-Instruct-2507
loom-serve --model=Qwen3-30B-A3B-Instruct-2507/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=63000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3-30B-A3B-Instruct-2507-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=Qwen3-30B-A3B-Instruct-2507
loom-serve --model=Qwen3-30B-A3B-Instruct-2507/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 99,328 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 99,328, `pool_capacity` 99,328 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 76.5 | 85.8 | +12 % | 112.5 | 76 % | 82.7 |
| decode tok/s, 2k context | 70.3 | 71.7 | +2 % | 102.1 | 70 % | 71.9 |
| decode tok/s, 32k context | 36.4 | 35.6 | -2 % | 42.6 | 84 % | 35.6 |
| prefill tok/s, 1k document | 1489.4 | 2326.6 | +56 % | 10078.2 | 23 % | 1091.3 |
| prefill tok/s, 2k document | 1492.4 | 2370.1 | +59 % | 9443.9 | 25 % | 1125.9 |
| prefill tok/s, 8k document | 1240.8 | 1954.2 | +57 % | 6855.1 | 29 % | 922.5 |
| prefill tok/s, 16k document | 946.7 | 1523.6 | +61 % | 5020.2 | 30 % | 695.6 |
| prefill tok/s, 32k document | 634.8 | 924.5 | +46 % | 3269.8 | 28 % | 471.1 |
| 4 streams, aggregate decode tok/s | 151.9 | 180.3 | +19 % | 400.8 | 45 % | 158.9 |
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
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300491).
- Strix Halo performance measured on programs `4146698`; the default path of this package (sha256 `99af9c1`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 295922b428; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `4146698` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426860)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300491). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 124.4 | 176.8 | +42 % | 319.3 | 55 % | 169.4 |
| decode tok/s, 2k context | 117.1 | 144.6 | +23 % | 289.7 | 50 % | 155.9 |
| decode tok/s, 32k context | 73.2 | 68.7 | -6 % | 121.0 | 57 % | 87.5 |
| prefill tok/s, 1k document | 4301.8 | 7030.2 | +63 % | 36555.0 | 19 % | 3157.7 |
| prefill tok/s, 2k document | 4364.0 | 7302.0 | +67 % | 34254.2 | 21 % | 3302.1 |
| prefill tok/s, 8k document | 3674.8 | 6285.1 | +71 % | 24864.3 | 25 % | 2715.1 |
| prefill tok/s, 16k document | 2911.0 | 4803.7 | +65 % | 18209.0 | 26 % | 2158.7 |
| prefill tok/s, 32k document | 2060.0 | 3115.9 | +51 % | 11860.0 | 26 % | 1530.9 |
| 4 streams, aggregate decode tok/s | 315.9 | 406.3 | +29 % | 1137.5 | 36 % | 364.1 |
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
- Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132666426819, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426793).
- Radeon AI PRO R9700 performance measured on programs `4146698`; the default path of this package (sha256 `99af9c1`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 295922b428; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426793). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `7ba98d4`); the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | available, disabled (dflash) |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 99,328 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (52/52) ¹ | ✅ pass (52/52) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token (4 EOG steps); top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token (4 EOG steps); top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426860), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426793), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132666426819, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426860), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43666323013](https://github.com/loom-fun/loom-skills/actions/runs/43666323013/job/132666426793), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132666426819, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43721362070](https://github.com/loom-fun/loom-skills/actions/runs/43721362070/job/132837019576), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43721368522](https://github.com/loom-fun/loom-skills/actions/runs/43721368522/job/132835931069), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132835931102, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `d2be038`; hrx-loom `0.1.0` (install fingerprint `4358bf6e19ba3594`); card generator `d2be038`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF) @ `eea7b2b`, `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf`
