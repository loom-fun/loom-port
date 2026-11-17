---
base_model: ggml-org/Muse-Glimmer-30B-GGUF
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

# Muse-Glimmer-30B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Muse-Glimmer-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) (`Muse-Glimmer-30B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Muse-Glimmer-30B-loom/resolve/main/model.json --preset=chat --materialize=copy --output=final
loom-serve --model=final/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=44000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-Muse-Glimmer-30B-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=final
loom-serve --model=final/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 32,768 tokens per request there (its native context is 131,072); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 32,768, `pool_capacity` 32,768 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 21.0 | 28.2 | +34 % | 31.5 | 90 % | 13.2 |
| decode tok/s, 2k context | 19.4 | 24.5 | +26 % | 30.3 | 81 % | 11.4 |
| decode tok/s, 32k context | 21.0 | 24.2 | +15 % | 31.9 | 76 % | 12.6 |
| prefill tok/s, 1k document | 361.0 | 477.0 | +32 % | 1162.5 | 41 % | 281.1 |
| prefill tok/s, 2k document | 369.7 | 504.6 | +36 % | 1152.8 | 44 % | 291.0 |
| prefill tok/s, 8k document | 379.2 | 496.6 | +31 % | 1124.1 | 44 % | 290.8 |
| prefill tok/s, 16k document | 373.8 | 493.7 | +32 % | 1106.1 | 45 % | 285.8 |
| prefill tok/s, 32k document | 357.9 | 472.3 | +32 % | 1071.9 | 44 % | 272.5 |
| 4 streams, aggregate decode tok/s | 40.1 | 49.2 | +23 % | 48.2 | 102 % ‡ | 44.4 |
| speculative decoding, drafted tokens accepted | — | 71 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (z-lab/Muse-Glimmer-30B-DFlash2-GGUF / Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300479).
- ¹ Measured 2026-11-12; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43171038918](https://github.com/loom-fun/loom-skills/actions/runs/43171038918).
- Strix Halo performance measured on programs `f42a112`; the default path of this package (sha256 `6462c3a`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 877355d32e; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `f42a112` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43653648982](https://github.com/loom-fun/loom-skills/actions/runs/43653648982/job/132627376306)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300479). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- ‡ measured above the modeled ceiling; the roofline is an estimate (216 GB/s effective bandwidth).
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 53 %, decode at 2k 50 %, decode at 32k 57 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 54.8 | 72.6 | +32 % | 90.0 | 81 % | 33.8 |
| decode tok/s, 2k context | 54.5 | 61.0 | +12 % | 85.6 | 71 % | 35.5 |
| decode tok/s, 32k context | 55.0 | 59.1 | +7 % | 92.4 | 64 % | 38.8 |
| prefill tok/s, 1k document | 1265.8 | 1607.9 | +27 % | 4216.5 | 38 % | 840.7 |
| prefill tok/s, 2k document | 1315.7 | 1747.2 | +33 % | 4181.4 | 42 % | 877.3 |
| prefill tok/s, 8k document | 1369.7 | 1733.7 | +27 % | 4077.1 | 43 % | 902.2 |
| prefill tok/s, 16k document | 1349.5 | 1729.1 | +28 % | 4012.0 | 43 % | 894.5 |
| prefill tok/s, 32k document | 1287.4 | 1657.5 | +29 % | 3887.8 | 43 % | 855.7 |
| 4 streams, aggregate decode tok/s | 87.4 | 128.3 | +47 % | 136.7 | 94 % | 114.2 |
| speculative decoding, drafted tokens accepted | — | 81 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (z-lab/Muse-Glimmer-30B-DFlash2-GGUF / Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 45056 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132564945391, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087899).
- ¹ Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945487, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676021).
- Radeon AI PRO R9700 performance measured on programs `f42a112`; the default path of this package (sha256 `6462c3a`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 877355d32e; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633469234](https://github.com/loom-fun/loom-skills/actions/runs/43633469234/job/132565087899). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `521d711`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 54 %, decode at 2k 50 %, decode at 32k 59 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | always on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [z-lab/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Muse-Glimmer-30B-BF16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 131,072 tokens per request; Radeon AI PRO R9700 up to 32,768 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (61/61) ¹ | ✅ pass (61/61) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43653648982](https://github.com/loom-fun/loom-skills/actions/runs/43653648982/job/132627376306), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676021), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945487, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43653648982](https://github.com/loom-fun/loom-skills/actions/runs/43653648982/job/132627376306), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43637245392](https://github.com/loom-fun/loom-skills/actions/runs/43637245392/job/132576676021), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945487, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43707836647](https://github.com/loom-fun/loom-skills/actions/runs/43707836647/job/132792699664), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D01), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43710068392](https://github.com/loom-fun/loom-skills/actions/runs/43710068392/job/132799524429), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-132799524442, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Muse-Glimmer-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) @ `5da9c17`, `Muse-Glimmer-30B-Q4_K_M.gguf`
- drafter: [z-lab/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2-GGUF) @ `8808826`, `Muse-Glimmer-30B-DFlash2-Q4_K_M.gguf`
- projector: [ggml-org/Muse-Glimmer-30B-GGUF](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) @ `5da9c17`, `mmproj-Muse-Glimmer-30B-BF16.gguf`
