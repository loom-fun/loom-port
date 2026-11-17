---
base_model: bartowski/Qwen3.8-27B-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- mtp
- vision
- image-text-to-text
---

# Qwen3.8-27B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) (`Qwen3.8-27B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/bartowski-Qwen3.8-27B-loom/resolve/main/model.json --preset=chat --materialize=copy --output=qwen3.8-27b
loom-serve --model=qwen3.8-27b/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=52000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/bartowski-Qwen3.8-27B-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=qwen3.8-27b
loom-serve --model=qwen3.8-27b/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 120,832 tokens per request there (its native context is 262,144); the package files are the same on every GPU.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `context_capacity` 120,832, `pool_capacity` 120,832 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 21.1 | 28.1 † | +33 % | 32.6 | 86 % | 21.8 |
| decode tok/s, 2k context | 21.2 | 26.4 † | +25 % | 32.0 | 82 % | 20.8 |
| decode tok/s, 32k context | 19.2 | 23.2 † | +21 % | 29.1 | 80 % | 18.0 |
| prefill tok/s, 1k document | 333.6 | 524.9 † | +57 % | 1185.9 | 44 % | 272.5 |
| prefill tok/s, 2k document | 341.4 | 529.9 † | +55 % | 1181.2 | 45 % | 275.6 |
| prefill tok/s, 8k document | 342.8 | 536.2 † | +56 % | 1154.0 | 46 % | 273.7 |
| prefill tok/s, 16k document | 326.0 | 511.8 † | +57 % | 1119.5 | 46 % | 261.2 |
| prefill tok/s, 32k document | 293.6 | 465.0 † | +58 % | 1056.5 | 44 % | 236.6 |
| 4 streams, aggregate decode tok/s | 38.3 | 46.9 † | +22 % | 51.2 | 92 % | 38.9 |
| speculative decoding, drafted tokens accepted | — | 66 % ¹ † | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 2–3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D03), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975716).
- ¹ Measured 2026-11-13; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43376641501](https://github.com/loom-fun/loom-skills/actions/runs/43376641501).
- Strix Halo re-measured on this package on 2026-11-16: within the per-row bands (methodology, 2-4 %) of the published values except decode, decode_2k, decode_32k (faster, confirmed in 2 runs; new values shown) ([DevLab Dispatch run 43777015820](https://github.com/loom-fun/loom-skills/actions/runs/43777015820/job/133005529211), [DevLab Dispatch run 43777015820](https://github.com/loom-fun/loom-skills/actions/runs/43777015820/job/133005529211)).
- decode, decode_2k, decode_32k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; decode 28.0 and 28.1, decode_2k 26.5 and 26.3, decode_32k 23.6 and 22.8); the published value was decode 25.2, decode_2k 24.1, decode_32k 21.0; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975716). Archive sha256 `9759acd`.
- † Measured on programs other than this repository's (sha256 `f2da83e`, this repository's `1400e5b`): the value describes another build of the package until a session re-measures it.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 51 %, decode at 2k 50 %, decode at 32k 51 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 45.8 | 73.5 | +60 % | 95.3 | 77 % | 55.3 |
| decode tok/s, 2k context | 45.1 | 67.3 | +49 % | 90.6 | 74 % | 53.8 |
| decode tok/s, 32k context | 40.9 | 56.3 | +38 % | 84.5 | 67 % | 49.9 |
| prefill tok/s, 1k document | 1069.2 | 1603.5 | +50 % | 4301.4 | 37 % | 786.6 |
| prefill tok/s, 2k document | 1129.5 | 1696.0 | +50 % | 4284.5 | 40 % | 820.5 |
| prefill tok/s, 8k document | 1165.5 | 1799.7 | +54 % | 4185.6 | 43 % | 854.7 |
| prefill tok/s, 16k document | 1119.8 | 1728.5 | +54 % | 4060.7 | 43 % | 822.8 |
| prefill tok/s, 32k document | 1026.2 | 1592.5 | +55 % | 3832.0 | 42 % | 761.1 |
| 4 streams, aggregate decode tok/s | 84.0 | 116.8 | +39 % | 145.3 | 80 % | 100.2 |
| speculative decoding, drafted tokens accepted | — | 64 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132984561736, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `9aec878`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 53 %, decode at 2k 50 %, decode at 32k 53 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, medium, xhigh (default xhigh) |
| speculative decoding | ✅ | MTP, depth 3, on by default |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Qwen3.8-27B-f16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 120,832 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (85/85) ¹ | ✅ pass (86/86) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `d3a423f`; the nightly gates re-run it) | ? not re-run on this package (the last pass was on a previous build, sha256 `d3a423f`; the nightly gates re-run it) |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43777015820](https://github.com/loom-fun/loom-skills/actions/runs/43777015820/job/133005529211), 2026-11-16; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132984561736, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43777015820](https://github.com/loom-fun/loom-skills/actions/runs/43777015820/job/133005529211), LEVEL=dev, 2026-11-16; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D02), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132984561736, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `9aec878`; hrx-loom `0.1.0` (install fingerprint `4358bf6e19ba3594`); card generator `473de95`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) @ `87410e7`, `Qwen3.8-27B-Q4_K_M.gguf`
- projector: [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) @ `87410e7`, `mmproj-Qwen3.8-27B-f16.gguf`
