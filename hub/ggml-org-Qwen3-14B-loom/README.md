---
base_model: ggml-org/Qwen3-14B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
---

# Qwen3-14B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen3-14B-GGUF](https://huggingface.co/ggml-org/Qwen3-14B-GGUF) (`Qwen3-14B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3-14B-loom/resolve/main/model.json --materialize=copy --output=Qwen3-14B
```

Serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-serve --model=Qwen3-14B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=31000000000
```

Serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-serve --model=Qwen3-14B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 24.5 | 25.6 | +4 % | 25.2 | 102 % ‡ | 24.1 |
| decode tok/s, 2k context | 22.4 | 24.0 | +7 % | 24.3 | 99 % | 23.2 |
| decode tok/s, 32k context | 7.5 | 15.2 | +103 % | 15.7 | 97 % | 15.4 |
| prefill tok/s, 1k document | 691.2 | 979.7 | +42 % | 2198.7 | 45 % | 566.4 |
| prefill tok/s, 2k document | 691.8 | 1014.0 | +47 % | 2165.7 | 47 % | 561.6 |
| prefill tok/s, 8k document | 581.5 | 864.7 | +49 % | 1986.5 | 44 % | 488.4 |
| prefill tok/s, 16k document | 467.3 | 719.1 | +54 % | 1789.1 | 40 % | 410.7 |
| prefill tok/s, 32k document | 331.4 | 582.7 | +76 % | 1492.5 | 39 % | 315.5 |
| 4 streams, aggregate decode tok/s | 76.5 | 95.6 | +25 % | 96.5 | 99 % | 82.4 |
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
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43392598780](https://github.com/loom-fun/loom-skills/actions/runs/43392598780/job/131775918465).
- Strix Halo performance measured on programs `17fdccd`; the default path of this package (sha256 `cf7ab74`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2eb8a5168d; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `17fdccd` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of these values ([DevLab Dispatch run 43649821117](https://github.com/loom-fun/loom-skills/actions/runs/43649821117/job/132615633337)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43392598780](https://github.com/loom-fun/loom-skills/actions/runs/43392598780/job/131775918465). Archive sha256 `9759acd`.
- ‡ measured above the modeled ceiling; the roofline is an estimate (216 GB/s effective bandwidth).
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 57.2 | 65.0 | +14 % | 71.6 | 91 % | 62.6 |
| decode tok/s, 2k context | 55.0 | 60.0 | +9 % | 69.0 | 87 % | 60.4 |
| decode tok/s, 32k context | 35.5 | 39.9 | +12 % | 44.4 | 90 % | 40.9 |
| prefill tok/s, 1k document | 2263.0 | 3075.1 | +36 % | 7975.0 | 39 % | 1637.7 |
| prefill tok/s, 2k document | 2262.5 | 3258.1 | +44 % | 7855.1 | 41 % | 1679.8 |
| prefill tok/s, 8k document | 1960.6 | 3010.4 | +54 % | 7205.2 | 42 % | 1524.0 |
| prefill tok/s, 16k document | 1615.1 | 2635.2 | +63 % | 6489.2 | 41 % | 1334.1 |
| prefill tok/s, 32k document | 1167.3 | 1944.0 | +67 % | 5413.4 | 36 % | 1051.8 |
| 4 streams, aggregate decode tok/s | 160.7 | 240.3 | +50 % | 273.9 | 88 % | 215.2 |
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
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-132564945399, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633449157](https://github.com/loom-fun/loom-skills/actions/runs/43633449157/job/132565020336).
- Radeon AI PRO R9700 performance measured on programs `17fdccd`; the default path of this package (sha256 `cf7ab74`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2eb8a5168d; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633449157](https://github.com/loom-fun/loom-skills/actions/runs/43633449157/job/132565020336). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `ba84a7a`).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 40,960 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (59/59) ¹ | ✅ pass (59/59) ² |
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

- ¹ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083728), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43710068392](https://github.com/loom-fun/loom-skills/actions/runs/43710068392/job/132799524442), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132799524427, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43649821117](https://github.com/loom-fun/loom-skills/actions/runs/43649821117/job/132615633337), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D01), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43638050231](https://github.com/loom-fun/loom-skills/actions/runs/43638050231/job/132579169367), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945391, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083728), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43710068392](https://github.com/loom-fun/loom-skills/actions/runs/43710068392/job/132799524442), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132799524427, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen3-14B-GGUF](https://huggingface.co/ggml-org/Qwen3-14B-GGUF) @ `af3732e`, `Qwen3-14B-Q4_K_M.gguf`
