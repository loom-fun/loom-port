---
base_model: ggml-org/Qwen3.6-27B-GGUF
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

# Qwen3.6-27B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) (`Qwen3.6-27B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3.6-27B-loom/resolve/main/model.json --preset=chat --materialize=copy --output=Qwen3.6-27B
loom-serve --model=Qwen3.6-27B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=57000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3.6-27B-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=Qwen3.6-27B
loom-serve --model=Qwen3.6-27B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 69,632 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 69,632, `pool_capacity` 69,632 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 15.8 | 22.8 | +44 % | 26.4 | 86 % | 9.2 |
| decode tok/s, 2k context | 15.0 | 21.3 | +42 % | 25.8 | 83 % | 8.9 |
| decode tok/s, 32k context | 13.5 | 18.4 | +36 % | 24.7 | 74 % | 7.4 |
| prefill tok/s, 1k document | 354.7 | 527.3 | +49 % | 1206.5 | 44 % | 294.9 |
| prefill tok/s, 2k document | 366.7 | 533.2 | +45 % | 1201.7 | 44 % | 301.9 |
| prefill tok/s, 8k document | 369.4 | 535.4 | +45 % | 1173.5 | 46 % | 303.2 |
| prefill tok/s, 16k document | 351.5 | 510.8 | +45 % | 1137.9 | 45 % | 287.8 |
| prefill tok/s, 32k document | 317.2 | 462.7 | +46 % | 1072.8 | 43 % | 260.7 |
| 4 streams, aggregate decode tok/s | 36.3 | 43.9 | +21 % | 46.6 | 94 % | 36.5 |
| speculative decoding, drafted tokens accepted | — | 76 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (Anbeeld/Qwen3.6-27B-DFlash-GGUF / Qwen3.6-27B-DFlash-Q4_K_M.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.6-27B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.6-27B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300448).
- ¹ Measured 2026-11-12; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43193329620](https://github.com/loom-fun/loom-skills/actions/runs/43193329620).
- Strix Halo performance measured on programs `b7978e1`; the default path of this package (sha256 `8c63a4a`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision fcd68c6212; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `b7978e1` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43670579634](https://github.com/loom-fun/loom-skills/actions/runs/43670579634/job/132679519118)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300448). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 42 %, decode at 2k 40 %, decode at 32k 45 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 38.9 | 60.1 | +54 % | 77.7 | 77 % | 24.7 |
| decode tok/s, 2k context | 38.2 | 53.2 | +39 % | 72.7 | 73 % | 24.7 |
| decode tok/s, 32k context | 33.7 | 50.7 | +50 % | 75.1 | 68 % | 20.0 |
| prefill tok/s, 1k document | 1200.8 | 1523.2 | +27 % | 4376.1 | 35 % | 857.1 |
| prefill tok/s, 2k document | 1284.4 | 1595.1 | +24 % | 4358.6 | 37 % | 907.2 |
| prefill tok/s, 8k document | 1332.0 | 1684.7 | +26 % | 4256.3 | 40 % | 950.4 |
| prefill tok/s, 16k document | 1276.0 | 1623.5 | +27 % | 4127.2 | 39 % | 913.8 |
| prefill tok/s, 32k document | 1164.3 | 1503.2 | +29 % | 3891.2 | 39 % | 842.5 |
| 4 streams, aggregate decode tok/s | 80.2 | 113.4 | +41 % | 132.3 | 86 % | 94.4 |
| speculative decoding, drafted tokens accepted | — | 80 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (Anbeeld/Qwen3.6-27B-DFlash-GGUF / Qwen3.6-27B-DFlash-Q4_K_M.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.6-27B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 61440 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.6-27B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132343556125, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43560709637](https://github.com/loom-fun/loom-skills/actions/runs/43560709637/job/132343556137).
- Radeon AI PRO R9700 performance measured on programs `b7978e1`; the default path of this package (sha256 `8c63a4a`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision fcd68c6212; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43560709637](https://github.com/loom-fun/loom-skills/actions/runs/43560709637/job/132343556137). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `3be706c`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 44 %, decode at 2k 40 %, decode at 32k 50 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [Anbeeld/Qwen3.6-27B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3.6-27B-DFlash-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Qwen3.6-27B-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 69,632 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (53/53) ¹ | ✅ pass (53/53) ² |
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

- ¹ [DevLab Dispatch run 43670579634](https://github.com/loom-fun/loom-skills/actions/runs/43670579634/job/132679519118), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43560709637](https://github.com/loom-fun/loom-skills/actions/runs/43560709637/job/132343556137), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132343556125, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43670579634](https://github.com/loom-fun/loom-skills/actions/runs/43670579634/job/132679519118), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43560709637](https://github.com/loom-fun/loom-skills/actions/runs/43560709637/job/132343556137), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132343556125, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083689), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43711366147](https://github.com/loom-fun/loom-skills/actions/runs/43711366147/job/132803455300), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132803455300, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) @ `1132d03`, `Qwen3.6-27B-Q4_K_M.gguf`
- drafter: [Anbeeld/Qwen3.6-27B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3.6-27B-DFlash-GGUF) @ `f14c6b3`, `Qwen3.6-27B-DFlash-Q4_K_M.gguf`
- projector: [ggml-org/Qwen3.6-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF) @ `1132d03`, `mmproj-Qwen3.6-27B-BF16.gguf`
