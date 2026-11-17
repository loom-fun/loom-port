---
base_model: ggml-org/gemma-3-1b-it-GGUF
license: gemma
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
---

# gemma-3-1b-it (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/gemma-3-1b-it-GGUF](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) (`gemma-3-1b-it-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-gemma-3-1b-it-loom/resolve/main/model.json --preset=chat --materialize=copy --output=gemma-3-1b-it
loom-serve --model=gemma-3-1b-it/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=7000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/ggml-org-gemma-3-1b-it-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=gemma-3-1b-it
loom-serve --model=gemma-3-1b-it/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `prefill_capacity` 4,096 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 168.3 | 209.9 | +25 % | 270.2 | 78 % | 184.6 |
| decode tok/s, 2k context | 163.7 | 201.7 | +23 % | 263.7 | 76 % | 168.9 |
| decode tok/s, 32k context | n/a | n/a | n/a | n/a | n/a | n/a |
| prefill tok/s, 1k document | 7862.6 | 10438.5 | +33 % | 40724.2 | 26 % | 6905.1 |
| prefill tok/s, 2k document | 8211.8 | 11415.1 | +39 % | 40465.1 | 28 % | 7108.6 |
| prefill tok/s, 8k document | 8974.7 | 11610.8 | +29 % | 39145.5 | 30 % | 7676.0 |
| prefill tok/s, 16k document | 8213.0 | 10404.5 | +27 % | 37514.3 | 28 % | 6880.4 |
| prefill tok/s, 32k document | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 streams, aggregate decode tok/s | 446.8 | 714.2 | +60 % | 1009.9 | 71 % | 443.4 |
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
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300498).
- Strix Halo performance measured on programs `b5996ea`; the default path of this package (sha256 `b1059ec`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision e177216e40; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `b5996ea` on 2026-11-14: within the per-row bands (methodology, 2-4 %) of the published values except prefill_16k, prefill_1k, prefill_2k, prefill_8k (faster, confirmed in 2 runs; new values shown) ([DevLab Dispatch run 43633464433](https://github.com/loom-fun/loom-skills/actions/runs/43633464433/job/132565078095), [DevLab Dispatch run 43644790955](https://github.com/loom-fun/loom-skills/actions/runs/43644790955/job/132600067352)).
- prefill_16k, prefill_1k, prefill_2k, prefill_8k: the card value is the mean of the two re-measure runs' medians (each the median of 3 sessions; prefill_16k 10372.9 and 10436.2, prefill_1k 10381.5 and 10495.5, prefill_2k 11384.8 and 11445.5, prefill_8k 11573.6 and 11648.0); the published value was prefill_16k 7516.5, prefill_1k 8778.1, prefill_2k 9229.5, prefill_8k 8686.2; llama.cpp values are as published (not re-measured).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300498). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`).
- — not measured; n/a not applicable (decode_32k, prefill_32k: the document is longer than the model's native 32768-token context).

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 221.0 | 400.1 | +81 % | 766.7 | 52 % | 321.9 |
| decode tok/s, 2k context | 217.8 | 379.2 | +74 % | 748.2 | 51 % | 314.0 |
| decode tok/s, 32k context | n/a | n/a | n/a | n/a | n/a | n/a |
| prefill tok/s, 1k document | 14669.1 | 29057.8 | +98 % | 147711.3 | 20 % | 15522.6 |
| prefill tok/s, 2k document | 17810.0 | 31556.7 | +77 % | 146771.9 | 22 % | 16837.6 |
| prefill tok/s, 8k document | 21601.0 | 32569.2 | +51 % | 141985.4 | 23 % | 22317.0 |
| prefill tok/s, 16k document | 21741.2 | 31811.2 | +46 % | 136068.9 | 23 % | 21902.8 |
| prefill tok/s, 32k document | n/a | n/a | n/a | n/a | n/a | n/a |
| 4 streams, aggregate decode tok/s | 758.8 | 1424.7 | +88 % | 2866.2 | 50 % | 685.1 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-132565020360, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633464433](https://github.com/loom-fun/loom-skills/actions/runs/43633464433/job/132565078112).
- Radeon AI PRO R9700 performance measured on programs `b5996ea`; the default path of this package (sha256 `b1059ec`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision e177216e40; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43633464433](https://github.com/loom-fun/loom-skills/actions/runs/43633464433/job/132565078112). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `6937224`).
- — not measured; n/a not applicable (decode_32k, prefill_32k: the document is longer than the model's native 32768-token context).

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | — | not applicable |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 32,768 tokens per request |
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
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | — not applicable | — not applicable |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁵ | ✅ pass (argmax = device token; top-5 = llama.cpp's) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43644790955](https://github.com/loom-fun/loom-skills/actions/runs/43644790955/job/132600067352), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43644790955](https://github.com/loom-fun/loom-skills/actions/runs/43644790955/job/132600067343), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-132565020360, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43644790955](https://github.com/loom-fun/loom-skills/actions/runs/43644790955/job/132600067352), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43644790955](https://github.com/loom-fun/loom-skills/actions/runs/43644790955/job/132600067343), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-132565020360, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43706706276](https://github.com/loom-fun/loom-skills/actions/runs/43706706276/job/132789296547), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D08), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43708947980](https://github.com/loom-fun/loom-skills/actions/runs/43708947980/job/132796140366), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-132796140360, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/gemma-3-1b-it-GGUF](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF) @ `f9c28bc`, `gemma-3-1b-it-Q4_K_M.gguf`
