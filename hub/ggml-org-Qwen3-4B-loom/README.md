---
base_model: ggml-org/Qwen3-4B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- dflash
---

# Qwen3-4B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen3-4B-GGUF](https://huggingface.co/ggml-org/Qwen3-4B-GGUF) (`Qwen3-4B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
loom-fetch https://huggingface.co/loom-fun/ggml-org-Qwen3-4B-loom/resolve/main/model.json --materialize=copy --output=Qwen3-4B
```

Serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-serve --model=Qwen3-4B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=25000000000
```

Serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-serve --model=Qwen3-4B/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 74.1 | 104.2 | +41 % | 167.3 | 62 % | 42.4 |
| decode tok/s, 2k context | 69.2 | 87.6 | +27 % | 164.5 | 53 % | 41.1 |
| decode tok/s, 32k context | 35.3 | 28.9 | -18 % | 30.0 | 96 % | 15.7 |
| prefill tok/s, 1k document | 2160.7 | 2955.5 | +37 % | 7802.6 | 38 % | 1780.7 |
| prefill tok/s, 2k document | 2143.2 | 3017.3 | +41 % | 7509.7 | 40 % | 1649.6 |
| prefill tok/s, 8k document | 1704.9 | 2446.6 | +44 % | 6129.3 | 40 % | 1226.2 |
| prefill tok/s, 16k document | 1296.9 | 1777.8 | +37 % | 4922.7 | 36 % | 892.5 |
| prefill tok/s, 32k document | 868.0 | 1185.3 | +37 % | 3532.1 | 34 % | 602.5 |
| 4 streams, aggregate decode tok/s | 211.8 | 274.1 | +29 % | 303.7 | 90 % | 219.3 |
| speculative decoding, drafted tokens accepted | — | 48 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 2–3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (AtomicChat/Qwen3-4B-DFlash-GGUF / Qwen3-4B-DFlash.Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3-4B-DFlash.Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3-4B-DFlash.Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300485).
- ¹ Measured 2026-11-13; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43334726130](https://github.com/loom-fun/loom-skills/actions/runs/43334726130).
- Strix Halo performance measured on programs `8b49eae`; the default path of this package (sha256 `1dbe275`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision b46d1a2536; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `8b49eae` on 2026-11-15: within the per-row bands (methodology, 2-4 %) of the published values except prefill_16k, prefill_8k (faster, confirmed in 2 runs; new values shown) ([DevLab Dispatch run 43633449157](https://github.com/loom-fun/loom-skills/actions/runs/43633449157/job/132565020364), [DevLab Dispatch run 43649821117](https://github.com/loom-fun/loom-skills/actions/runs/43649821117/job/132615633409)).
- prefill_16k, prefill_8k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; prefill_16k 1764.8 and 1790.7, prefill_8k 2417.5 and 2475.6); the published value was prefill_16k 1745.3, prefill_8k 2300.4; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300485). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 31 %, decode at 2k 37 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 129.8 | 230.7 | +78 % | 471.9 | 49 % | 110.8 |
| decode tok/s, 2k context | 125.7 | 175.2 | +39 % | 453.0 | 39 % | 105.3 |
| decode tok/s, 32k context | 73.9 | 71.2 | -4 % | 85.0 | 84 % | 56.7 |
| prefill tok/s, 1k document | 6366.5 | 8539.1 | +34 % | 28301.1 | 30 % | 4728.3 |
| prefill tok/s, 2k document | 6345.0 | 9045.8 | +43 % | 27238.7 | 33 % | 4842.1 |
| prefill tok/s, 8k document | 5222.4 | 7777.9 | +49 % | 22231.6 | 35 % | 3993.1 |
| prefill tok/s, 16k document | 4074.4 | 6140.2 | +51 % | 17855.3 | 34 % | 3120.3 |
| prefill tok/s, 32k document | 2826.5 | 3770.4 | +33 % | 12811.4 | 29 % | 2153.0 |
| 4 streams, aggregate decode tok/s | 390.3 | 610.8 | +56 % | 861.8 | 71 % | 512.1 |
| speculative decoding, drafted tokens accepted | — | 34 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (AtomicChat/Qwen3-4B-DFlash-GGUF / Qwen3-4B-DFlash.Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3-4B-DFlash.Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Qwen3-4B-DFlash.Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132600067410, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43661796072](https://github.com/loom-fun/loom-skills/actions/runs/43661796072/job/132652561266).
- Radeon AI PRO R9700 performance measured on programs `8b49eae`; the default path of this package (sha256 `1dbe275`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision b46d1a2536; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43661796072](https://github.com/loom-fun/loom-skills/actions/runs/43661796072/job/132652561266). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `f61a09b`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 31 %, decode at 2k 35 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [AtomicChat/Qwen3-4B-DFlash-GGUF](https://huggingface.co/AtomicChat/Qwen3-4B-DFlash-GGUF) |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 40,960 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (66/66) ¹ | ✅ pass (66/66) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083746), 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43710068392](https://github.com/loom-fun/loom-skills/actions/runs/43710068392/job/132799524427), 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132799524433, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43649821117](https://github.com/loom-fun/loom-skills/actions/runs/43649821117/job/132615633409), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43661796072](https://github.com/loom-fun/loom-skills/actions/runs/43661796072/job/132652561266), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132600067410, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43708274368](https://github.com/loom-fun/loom-skills/actions/runs/43708274368/job/132794083746), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43710068392](https://github.com/loom-fun/loom-skills/actions/runs/43710068392/job/132799524427), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132799524433, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen3-4B-GGUF](https://huggingface.co/ggml-org/Qwen3-4B-GGUF) @ `2f3b082`, `Qwen3-4B-Q4_K_M.gguf`
- drafter: [AtomicChat/Qwen3-4B-DFlash-GGUF](https://huggingface.co/AtomicChat/Qwen3-4B-DFlash-GGUF) @ `700be51`, `Qwen3-4B-DFlash.Q8_0.gguf`
