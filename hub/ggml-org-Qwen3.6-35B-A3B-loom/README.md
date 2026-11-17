---
base_model: ggml-org/Qwen3.6-35B-A3B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- dflash
- vision
- image-text-to-text
---

# Qwen3.6-35B-A3B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) (`Qwen3.6-35B-A3B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3.6-35B-A3B-loom/resolve/main/model.json --preset=chat --materialize=copy --output=Qwen3.6-35B-A3B
loom-serve --model=Qwen3.6-35B-A3B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=48000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3.6-35B-A3B-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=Qwen3.6-35B-A3B
loom-serve --model=Qwen3.6-35B-A3B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 84,992 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 84,992, `pool_capacity` 84,992, `prefill_capacity` 2,048 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 57.1 | 89.1 | +56 % | 122.5 | 73 % | 50.7 |
| decode tok/s, 2k context | 50.2 | 69.0 | +37 % | 109.8 | 63 % | 46.8 |
| decode tok/s, 32k context | 45.3 | 51.8 | +14 % | 99.8 | 52 % | 36.0 |
| prefill tok/s, 1k document | 1222.5 | 2213.5 | +81 % | 11902.0 | 19 % | 930.6 |
| prefill tok/s, 2k document | 1316.3 | 2406.2 | +83 % | 11708.5 | 21 % | 1032.8 |
| prefill tok/s, 8k document | 1331.6 | 2555.2 | +92 % | 10668.0 | 24 % | 1061.7 |
| prefill tok/s, 16k document | 1229.9 | 2331.7 | +90 % | 9537.8 | 24 % | 979.6 |
| prefill tok/s, 32k document | 1048.3 | 2063.5 | +97 % | 7870.2 | 26 % | 843.4 |
| 4 streams, aggregate decode tok/s | 127.6 | 165.2 | +29 % | 315.1 | 52 % | 124.6 |
| speculative decoding, drafted tokens accepted | — | 62 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 2–3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF / Qwen3.6-35B-A3B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:ggml-org/Qwen3.6-35B-A3B-GGUF/dflash-Qwen3.6-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:ggml-org/Qwen3.6-35B-A3B-GGUF/dflash-Qwen3.6-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Not supported / not measured: llama.cpp ROCm: llama.cpp loads ggml-org/Qwen3.6-35B-A3B-GGUF dflash-Q8_0 (a conversion of the same z-lab/Qwen3.6-35B-A3B-DFlash drafter): the card's magnitudedev conversion fails to load in llama.cpp b1374/b12211; llama.cpp Vulkan: llama.cpp loads ggml-org/Qwen3.6-35B-A3B-GGUF dflash-Q8_0 (a conversion of the same z-lab/Qwen3.6-35B-A3B-DFlash drafter): the card's magnitudedev conversion fails to load in llama.cpp b1374/b12211.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43400168275](https://github.com/loom-fun/loom-skills/actions/runs/43400168275/job/131800803291).
- ¹ Measured 2026-11-12; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43216994388](https://github.com/loom-fun/loom-skills/actions/runs/43216994388).
- Strix Halo performance measured on programs `79206e9`; the default path of this package (sha256 `590f30e`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 37ca27a50d; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `79206e9` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of the published values except prefill_32k (faster, confirmed in 2 runs; new values shown), and decode_2k -4.4 %, decode_32k -6.1 % (not repeated in the same direction by the first run) ([DevLab Dispatch run 43673518827](https://github.com/loom-fun/loom-skills/actions/runs/43673518827/job/132688581632), [DevLab Dispatch run 43677221656](https://github.com/loom-fun/loom-skills/actions/runs/43677221656/job/132699930612)).
- prefill_32k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; prefill_32k 2047.7 and 2079.3); the published value was prefill_32k 2026.5; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43400168275](https://github.com/loom-fun/loom-skills/actions/runs/43400168275/job/131800803291). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 48 %, decode at 2k 40 %, decode at 32k 43 %; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 101.8 | 209.0 | +105 % | 344.6 | 61 % | 123.1 |
| decode tok/s, 2k context | 81.2 | 152.9 | +88 % | 301.0 | 51 % | 105.4 |
| decode tok/s, 32k context | 85.2 | 93.9 | +10 % | 274.3 | 34 % | 92.9 |
| prefill tok/s, 1k document | 3478.8 | 5863.9 | +69 % | 43170.0 | 14 % | 2605.2 |
| prefill tok/s, 2k document | 3861.6 | 6294.5 | +63 % | 42468.2 | 15 % | 2798.6 |
| prefill tok/s, 8k document | 4128.6 | 7021.1 | +70 % | 38693.9 | 18 % | 2873.2 |
| prefill tok/s, 16k document | 3883.9 | 6457.4 | +66 % | 34594.6 | 19 % | 2702.5 |
| prefill tok/s, 32k document | 3463.3 | 5635.1 | +63 % | 28546.0 | 20 % | 2452.1 |
| 4 streams, aggregate decode tok/s | 242.5 | 387.4 | +60 % | 894.3 | 43 % | 293.7 |
| speculative decoding, drafted tokens accepted | — | 59 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF / Qwen3.6-35B-A3B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:ggml-org/Qwen3.6-35B-A3B-GGUF/dflash-Qwen3.6-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:ggml-org/Qwen3.6-35B-A3B-GGUF/dflash-Qwen3.6-35B-A3B-Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132688949258, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43677221656](https://github.com/loom-fun/loom-skills/actions/runs/43677221656/job/132699930380).
- Radeon AI PRO R9700 performance measured on programs `79206e9`; the default path of this package (sha256 `590f30e`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 37ca27a50d; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43677221656](https://github.com/loom-fun/loom-skills/actions/runs/43677221656/job/132699930380). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `17d6848`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 47 %, decode at 2k 38 %, decode at 32k 40 %; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF](https://huggingface.co/magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Qwen3.6-35B-A3B-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 84,992 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (50/50) ¹ | ✅ pass (50/50) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083803), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43711366147](https://github.com/loom-fun/loom-skills/actions/runs/43711366147/job/132803455286), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132803455286, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43677221656](https://github.com/loom-fun/loom-skills/actions/runs/43677221656/job/132699930612), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43677221656](https://github.com/loom-fun/loom-skills/actions/runs/43677221656/job/132699930380), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132688949258, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083803), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43711366147](https://github.com/loom-fun/loom-skills/actions/runs/43711366147/job/132803455286), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132803455286, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) @ `52f9f9b`, `Qwen3.6-35B-A3B-Q4_K_M.gguf`
- drafter: [magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF](https://huggingface.co/magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF) @ `4f5e4df`, `Qwen3.6-35B-A3B-DFlash-Q8_0.gguf`
- projector: [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) @ `52f9f9b`, `mmproj-Qwen3.6-35B-A3B-BF16.gguf`
