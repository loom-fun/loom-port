---
base_model: ggml-org/Laguna-XS-2.1-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- dflash
---

# Laguna-XS-2.1 (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Laguna-XS-2.1-GGUF](https://huggingface.co/ggml-org/Laguna-XS-2.1-GGUF) (`Laguna-XS-2.1-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/ggml-org-Laguna-XS-2.1-loom:chat --materialize=copy --output=Laguna-XS-2.1
loom-serve --model=Laguna-XS-2.1 '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "poolside/Laguna-XS-2.1", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/ggml-org-Laguna-XS-2.1-loom:chat-r9700 --materialize=copy --output=Laguna-XS-2.1
loom-serve --model=Laguna-XS-2.1 '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 24,576 tokens per request (its native context is 262,144).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "poolside/Laguna-XS-2.1", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | — | 42.6 | — | 62.9 | 68 % | — |
| decode tok/s, 2k context | — | 33.0 | — | 54.7 | 60 % | — |
| decode tok/s, 32k context | — | 15.7 | — | 58.3 | 27 % | — |
| prefill tok/s, 1k document | — | 1966.4 | — | 10055.9 | 20 % | — |
| prefill tok/s, 2k document | — | 2113.6 | — | 9763.7 | 22 % | — |
| prefill tok/s, 8k document | — | 2190.3 | — | 8397.6 | 26 % | — |
| prefill tok/s, 16k document | — | 1780.8 | — | 7077.2 | 25 % | — |
| prefill tok/s, 32k document | — | 1474.8 | — | 5384.2 | 27 % | — |
| 4 streams, aggregate decode tok/s | 148.4 | 171.5 | +13 % | 322.4 | 53 % | 151.6 |
| speculative decoding, drafted tokens accepted | — | 9 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975620)), Loom on 2026-11-17 ([DevLab Dispatch run 44088677167](https://github.com/loom-fun/loom-skills/actions/runs/44088677167/job/134057871341)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (dev7a/Laguna-XS-2.1-DFlash-GGUF / Laguna-XS-2.1-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:dev7a/Laguna-XS-2.1-DFlash-GGUF/Laguna-XS-2.1-DFlash-Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:dev7a/Laguna-XS-2.1-DFlash-GGUF/Laguna-XS-2.1-DFlash-Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Not supported / not measured: llama.cpp ROCm: 1-stream rows: not supported: the DFlash drafter dev7a/Laguna-XS-2.1-DFlash-GGUF (a conversion of poolside/Laguna-XS-2.1-DFlash) does not load in llama.cpp b1374 (ROCm) or b12211 (Vulkan).
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088677167](https://github.com/loom-fun/loom-skills/actions/runs/44088677167/job/134057871341).
- llama.cpp Vulkan: measured not recorded; source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975620). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `88b290f`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 4 %, decode at 2k 1 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | — | 101.0 | — | 181.5 | 56 % | — |
| decode tok/s, 2k context | — | 70.2 | — | 154.4 | 45 % | — |
| decode tok/s, 32k context | doesn't fit | doesn't fit | doesn't fit | doesn't fit | doesn't fit | doesn't fit |
| prefill tok/s, 1k document | — | 6296.1 | — | 36474.1 | 17 % | — |
| prefill tok/s, 2k document | — | 7113.1 | — | 35414.0 | 20 % | — |
| prefill tok/s, 8k document | — | 7771.2 | — | 30458.9 | 26 % | — |
| prefill tok/s, 16k document | — | 7021.2 | — | 25670.0 | 27 % | — |
| prefill tok/s, 32k document | doesn't fit | doesn't fit | doesn't fit | doesn't fit | doesn't fit | doesn't fit |
| 4 streams, aggregate decode tok/s | 255.6 | 394.9 | +24 % | 915.0 | 43 % | 318.6 |
| speculative decoding, drafted tokens accepted | — | 9 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-14 ([DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945470)), Loom on 2026-11-17 ([DevLab Dispatch run 43993232852](https://github.com/loom-fun/loom-skills/actions/runs/43993232852/job/133738871343)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (dev7a/Laguna-XS-2.1-DFlash-GGUF / Laguna-XS-2.1-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:dev7a/Laguna-XS-2.1-DFlash-GGUF/Laguna-XS-2.1-DFlash-Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:dev7a/Laguna-XS-2.1-DFlash-GGUF/Laguna-XS-2.1-DFlash-Q8_0.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738848793, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43993232852](https://github.com/loom-fun/loom-skills/actions/runs/43993232852/job/133738871343).
- llama.cpp Vulkan: measured not recorded; source: [DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945470). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `203cf33`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 5 %, decode at 2k 0 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- doesn't fit (decode_32k, prefill_32k): the document is longer than the 24,576-token context this GPU serves; not expected to be measured, not a failure.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [dev7a/Laguna-XS-2.1-DFlash-GGUF](https://huggingface.co/dev7a/Laguna-XS-2.1-DFlash-GGUF) |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 24,576 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (97/97) ¹ | ✅ pass (97/97) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `05ce0e2`; the nightly gates re-run it) | ? not re-run on this package (the last pass was on a previous build, sha256 `05ce0e2`; the nightly gates re-run it) |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44088677167](https://github.com/loom-fun/loom-skills/actions/runs/44088677167/job/134057871341), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 43993232852](https://github.com/loom-fun/loom-skills/actions/runs/43993232852/job/133738871343), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738848793, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088677167](https://github.com/loom-fun/loom-skills/actions/runs/44088677167/job/134057871341), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 43993232852](https://github.com/loom-fun/loom-skills/actions/runs/43993232852/job/133738871343), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738848793, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills unknown; hrx-loom unknown; card generator `926f475`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [ggml-org/Laguna-XS-2.1-GGUF](https://huggingface.co/ggml-org/Laguna-XS-2.1-GGUF) @ `1c7823d`, `Laguna-XS-2.1-Q4_K_M.gguf`
- drafter: [dev7a/Laguna-XS-2.1-DFlash-GGUF](https://huggingface.co/dev7a/Laguna-XS-2.1-DFlash-GGUF) @ `335be33`, `Laguna-XS-2.1-DFlash-Q8_0.gguf`
