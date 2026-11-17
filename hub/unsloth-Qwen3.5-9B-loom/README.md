---
base_model: unsloth/Qwen3.5-9B-GGUF
license: apache-2.0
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

# Qwen3.5-9B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (`Qwen3.5-9B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
loom-fetch https://huggingface.co/loom-fun/unsloth-Qwen3.5-9B-loom/resolve/main/model.json --materialize=copy --output=Qwen3.5-9B
```

Serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-serve --model=Qwen3.5-9B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=32000000000
```

Serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-serve --model=Qwen3.5-9B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 36.5 | 60.7 | +66 % | 97.9 | 62 % | 38.6 |
| decode tok/s, 2k context | 37.0 | 57.3 | +55 % | 102.0 | 56 % | 36.8 |
| decode tok/s, 32k context | 31.6 | 44.2 | +40 % | 78.3 | 56 % | 23.8 |
| prefill tok/s, 1k document | 1018.3 | 1568.7 | +54 % | 4243.3 | 37 % | 797.9 |
| prefill tok/s, 2k document | 1038.4 | 1599.1 | +54 % | 4223.4 | 38 % | 815.8 |
| prefill tok/s, 8k document | 1043.6 | 1603.3 | +54 % | 4107.8 | 39 % | 827.4 |
| prefill tok/s, 16k document | 990.5 | 1545.4 | +56 % | 3963.1 | 39 % | 791.5 |
| prefill tok/s, 32k document | 884.2 | 1418.2 | +60 % | 3702.4 | 38 % | 715.0 |
| 4 streams, aggregate decode tok/s | 111.4 | 147.7 | +33 % | 166.9 | 88 % | 110.1 |
| speculative decoding, drafted tokens accepted | — | 72 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (AtomicChat/Qwen3.5-9B-DFlash-GGUF / Qwen3.5-9B-DFlash.Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.5-9B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.5-9B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300389).
- ¹ Measured 2026-11-12; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43325632377](https://github.com/loom-fun/loom-skills/actions/runs/43325632377).
- Strix Halo performance measured on programs `cf6c9b3`; the default path of this package (sha256 `82de384`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 60e3f73418; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `cf6c9b3` on 2026-11-14: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026450)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300389). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 44 %, decode at 2k 48 %, decode at 32k 41 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 76.2 | 146.4 | +92 % | 267.5 | 55 % | 92.7 |
| decode tok/s, 2k context | 72.6 | 137.6 | +90 % | 282.9 | 49 % | 92.9 |
| decode tok/s, 32k context | 61.7 | 105.3 | +71 % | 222.1 | 47 % | 73.5 |
| prefill tok/s, 1k document | 3418.0 | 4833.9 | +41 % | 15391.1 | 31 % | 2661.2 |
| prefill tok/s, 2k document | 3627.5 | 5165.6 | +42 % | 15318.9 | 34 % | 2768.5 |
| prefill tok/s, 8k document | 3748.6 | 5394.2 | +44 % | 14899.5 | 36 % | 2836.2 |
| prefill tok/s, 16k document | 3617.5 | 5174.6 | +43 % | 14374.8 | 36 % | 2743.8 |
| prefill tok/s, 32k document | 3335.7 | 4723.9 | +42 % | 13428.9 | 35 % | 2526.9 |
| 4 streams, aggregate decode tok/s | 231.6 | 361.7 | +56 % | 473.7 | 76 % | 277.1 |
| speculative decoding, drafted tokens accepted | — | 72 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (AtomicChat/Qwen3.5-9B-DFlash-GGUF / Qwen3.5-9B-DFlash.Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.5-9B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3.5-9B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945464, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026427).
- ¹ Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-5-132600067384, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43644835047](https://github.com/loom-fun/loom-skills/actions/runs/43644835047/job/132600203273).
- Radeon AI PRO R9700 performance measured on programs `cf6c9b3`; the default path of this package (sha256 `82de384`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 60e3f73418; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026427). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `b069336`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 41 %, decode at 2k 46 %, decode at 32k 41 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [AtomicChat/Qwen3.5-9B-DFlash-GGUF](https://huggingface.co/AtomicChat/Qwen3.5-9B-DFlash-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (68/68) ¹ | ✅ pass (68/68) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token (5 EOG steps); top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token (5 EOG steps); top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43644835047](https://github.com/loom-fun/loom-skills/actions/runs/43644835047/job/132600203288), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43644835047](https://github.com/loom-fun/loom-skills/actions/runs/43644835047/job/132600203273), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-5-132600067384, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43644835047](https://github.com/loom-fun/loom-skills/actions/runs/43644835047/job/132600203288), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43644835047](https://github.com/loom-fun/loom-skills/actions/runs/43644835047/job/132600203273), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-5-132600067384, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43721362070](https://github.com/loom-fun/loom-skills/actions/runs/43721362070/job/132837019537), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43721368522](https://github.com/loom-fun/loom-skills/actions/runs/43721368522/job/132835931108), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-5-132835931108, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) @ `3885219`, `Qwen3.5-9B-Q4_K_M.gguf`
- drafter: [AtomicChat/Qwen3.5-9B-DFlash-GGUF](https://huggingface.co/AtomicChat/Qwen3.5-9B-DFlash-GGUF) @ `de44b85`, `Qwen3.5-9B-DFlash.Q8_0.gguf`
- projector: [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) @ `3885219`, `mmproj-F16.gguf`
