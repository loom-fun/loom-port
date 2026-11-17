---
base_model: bartowski/Ornith-1.5-122B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- speculative-decoding
- dflash
- vision
- image-text-to-text
---

# Ornith-1.5-122B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) (`Ornith-1.5-122B-Q4_K_M/Ornith-1.5-122B-Q4_K_M-00001-of-00002.gguf`), generated on an AMD Ryzen AI Max+ 395 "Strix Halo" with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
loom-fetch https://huggingface.co/loom-fun/bartowski-Ornith-1.5-122B-loom/resolve/main/model.json --materialize=copy --output=Ornith-1.5-122B
loom-serve --model=Ornith-1.5-122B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=106000000000
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

AMD Radeon AI PRO R9700 (gfx1201, 32 GB): this package does not fit its 32 GB (it needs about 82 GB).

## Performance vs llama.cpp

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 10.2 | 27.7 | +172 % | 33.1 | 84 % | 6.0 |
| decode tok/s, 2k context | 10.1 | 24.5 | +143 % | 31.3 | 78 % | 5.8 |
| decode tok/s, 32k context | 9.3 | 20.9 | +125 % | 30.1 | 69 % | 5.8 |
| prefill tok/s, 1k document | 398.5 | 795.8 | +100 % | 3459.7 | 23 % | 289.8 |
| prefill tok/s, 2k document | 420.0 | 901.3 | +115 % | 3420.3 | 26 % | 315.3 |
| prefill tok/s, 8k document | 426.3 | 932.2 | +119 % | 3201.4 | 29 % | 329.0 |
| prefill tok/s, 16k document | 400.4 | 860.8 | +115 % | 2949.6 | 29 % | 309.1 |
| prefill tok/s, 32k document | 355.9 | 762.0 | +114 % | 2548.8 | 30 % | 278.9 |
| 4 streams, aggregate decode tok/s | 47.9 | 54.6 | +14 % | 104.6 | 52 % | 45.6 |
| speculative decoding, drafted tokens accepted | — | 76 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (kaivoss/Ornith-1.5-122B-DFlash2-GGUF / Ornith-1.5-122B-DFlash2-Q4_K_M.gguf) on both engines; draft depth: Loom 1, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:kaivoss/Ornith-1.5-122B-DFlash2-GGUF/Ornith-1.5-122B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:kaivoss/Ornith-1.5-122B-DFlash2-GGUF/Ornith-1.5-122B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Not supported / not measured: Loom: MTP head present but not yet supported by Loom (q4_0 NextN experts).
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D01), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43392400146](https://github.com/loom-fun/loom-skills/actions/runs/43392400146/job/131775276661).
- ¹ Measured 2026-11-12; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43320824063](https://github.com/loom-fun/loom-skills/actions/runs/43320824063).
- Strix Halo performance measured on programs `80b132c`; the default path of this package (sha256 `f274301`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision d4501d79f0; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `80b132c` on 2026-11-14: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43636425163](https://github.com/loom-fun/loom-skills/actions/runs/43636425163/job/132574149755)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43392400146](https://github.com/loom-fun/loom-skills/actions/runs/43392400146/job/131775276661). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 1) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 59 %, decode at 2k 51 %, decode at 32k 56 %; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 1, on by default; drafter [kaivoss/Ornith-1.5-122B-DFlash2-GGUF](https://huggingface.co/kaivoss/Ornith-1.5-122B-DFlash2-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Ornith-1.5-122B-f16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 108,544 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | result |
|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ❌ fail on a previous build (sha256 `80b132c`), not re-run on this package ¹ |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ² |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ² |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ² |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ² |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ² |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ² |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ² |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ² |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ fail (llama.cpp top-k differs; embed_probe not fully verified) ³ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable |

- ¹ [DevLab Dispatch run 43636425163](https://github.com/loom-fun/loom-skills/actions/runs/43636425163/job/132574149755), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43636425163](https://github.com/loom-fun/loom-skills/actions/runs/43636425163/job/132574149755), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ³ [DevLab Dispatch run 43706098134](https://github.com/loom-fun/loom-skills/actions/runs/43706098134/job/132787428090), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D01), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `d2be038`; hrx-loom `0.1.0` (hrx-system `d01d1c1`); card generator `d2be038`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) @ `a8bc08f`, `Ornith-1.5-122B-Q4_K_M/Ornith-1.5-122B-Q4_K_M-00001-of-00002.gguf`
- drafter: [kaivoss/Ornith-1.5-122B-DFlash2-GGUF](https://huggingface.co/kaivoss/Ornith-1.5-122B-DFlash2-GGUF) @ `d8a9bcb`, `Ornith-1.5-122B-DFlash2-Q4_K_M.gguf`
- projector: [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) @ `a8bc08f`, `mmproj-Ornith-1.5-122B-f16.gguf`
