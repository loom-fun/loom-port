---
base_model: bartowski/MiniCPM-V-4.7-35B-A3B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
---

# MiniCPM-V-4.7-35B-A3B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/MiniCPM-V-4.7-35B-A3B-GGUF](https://huggingface.co/bartowski/MiniCPM-V-4.7-35B-A3B-GGUF) (`MiniCPM-V-4.7-35B-A3B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/bartowski-MiniCPM-V-4.7-35B-A3B-loom/resolve/main/model.json --preset=chat --materialize=copy --output=MiniCPM-V-4.7-35B-A3B
loom-serve --model=MiniCPM-V-4.7-35B-A3B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=36000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/bartowski-MiniCPM-V-4.7-35B-A3B-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=MiniCPM-V-4.7-35B-A3B
loom-serve --model=MiniCPM-V-4.7-35B-A3B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `pool_capacity` 262,144, `prefill_capacity` 2,048 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 52.6 | 59.0 | +12 % | 78.5 | 75 % | 56.1 |
| decode tok/s, 2k context | 51.8 | 57.3 | +11 % | 77.4 | 74 % | 54.1 |
| decode tok/s, 32k context | 44.9 | 48.2 | +7 % | 63.4 | 76 % | 43.8 |
| prefill tok/s, 1k document | 1271.6 | 2322.7 | +83 % | 11902.0 | 20 % | 974.3 |
| prefill tok/s, 2k document | 1373.1 | 2518.3 | +83 % | 11708.5 | 22 % | 1094.6 |
| prefill tok/s, 8k document | 1376.1 | 2630.1 | +91 % | 10668.0 | 25 % | 1120.6 |
| prefill tok/s, 16k document | 1260.9 | 2383.5 | +89 % | 9537.8 | 25 % | 1031.7 |
| prefill tok/s, 32k document | 1068.8 | 2110.2 | +97 % | 7870.2 | 27 % | 882.4 |
| 4 streams, aggregate decode tok/s | 126.1 | 155.5 | +23 % | 308.6 | 50 % | 121.5 |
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
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300488).
- Strix Halo performance measured on programs `b9dc6cb`; the default path of this package (sha256 `8fc3bca`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2b3f9fe9b8; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `b9dc6cb` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of the published values except prefill_32k (faster, confirmed in 2 runs; new values shown) ([DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945448), [DevLab Dispatch run 43646278564](https://github.com/loom-fun/loom-skills/actions/runs/43646278564/job/132604732944)).
- prefill_32k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; prefill_32k 2103.0 and 2117.3); the published value was prefill_32k 2055.5; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300488). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 90.5 | 134.9 | +49 % | 222.8 | 61 % | 112.9 |
| decode tok/s, 2k context | 88.6 | 129.0 | +46 % | 219.6 | 59 % | 111.0 |
| decode tok/s, 32k context | 78.8 | 111.7 | +42 % | 180.0 | 62 % | 97.9 |
| prefill tok/s, 1k document | 3617.9 | 6142.8 | +70 % | 43170.0 | 14 % | 2966.6 |
| prefill tok/s, 2k document | 4052.2 | 6495.3 | +60 % | 42468.2 | 15 % | 3305.4 |
| prefill tok/s, 8k document | 4265.7 | 7148.5 | +68 % | 38693.9 | 18 % | 3426.8 |
| prefill tok/s, 16k document | 3997.3 | 6567.5 | +64 % | 34594.6 | 19 % | 3193.0 |
| prefill tok/s, 32k document | 3540.5 | 5716.7 | +61 % | 28546.0 | 20 % | 2819.1 |
| 4 streams, aggregate decode tok/s | 240.6 | 362.1 | +50 % | 875.7 | 41 % | 283.1 |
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
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132564945492, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945492).
- Radeon AI PRO R9700 performance measured on programs `b9dc6cb`; the default path of this package (sha256 `8fc3bca`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2b3f9fe9b8; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945492). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `f88ef2b`); the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | ❌ | not supported by Loom (the upstream model has it) |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (64/64) ¹ | ✅ pass (64/64) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43694754501](https://github.com/loom-fun/loom-skills/actions/runs/43694754501/job/132752771901), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43706111354](https://github.com/loom-fun/loom-skills/actions/runs/43706111354/job/132787477751), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-132787477719, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43646278564](https://github.com/loom-fun/loom-skills/actions/runs/43646278564/job/132604732944), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945492), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132564945492, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43694754501](https://github.com/loom-fun/loom-skills/actions/runs/43694754501/job/132752771901), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43706111354](https://github.com/loom-fun/loom-skills/actions/runs/43706111354/job/132787477751), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-132787477719, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [bartowski/MiniCPM-V-4.7-35B-A3B-GGUF](https://huggingface.co/bartowski/MiniCPM-V-4.7-35B-A3B-GGUF) @ `098bdee`, `MiniCPM-V-4.7-35B-A3B-Q4_K_M.gguf`
