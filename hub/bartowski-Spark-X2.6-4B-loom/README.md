---
base_model: bartowski/Spark-X2.6-4B-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- gfx1201-16gb
---

# Spark-X2.6-4B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/Spark-X2.6-4B-GGUF](https://huggingface.co/bartowski/Spark-X2.6-4B-GGUF) (`Spark-X2.6-4B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo", AMD Radeon AI PRO R9700 and AMD Radeon gfx1201 16 GB class (RX 9070 XT, RX 9070) GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Spark-X2.6-4B-loom:chat --materialize=copy --output=Spark-X2.6-4B
loom-serve --model=Spark-X2.6-4B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "XHToken/Spark-X2.6-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Spark-X2.6-4B-loom:chat-r9700 --materialize=copy --output=Spark-X2.6-4B
loom-serve --model=Spark-X2.6-4B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 194,560 tokens per request (its native context is 1,048,576).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "XHToken/Spark-X2.6-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Spark-X2.6-4B-loom:chat-16gb --materialize=copy --output=Spark-X2.6-4B
loom-serve --model=Spark-X2.6-4B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=15000000000 --state_slab_bytes=4mib --weight_slab_bytes=64mib --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.
- `--state_slab_bytes` sets the allocation slab size for state memory.
- `--weight_slab_bytes` sets the allocation slab size for weight memory.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, `--memory_bytes=15000000000` bounds the memory pool: this package serves up to 75,776 tokens per request (its native context is 1,048,576).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "XHToken/Spark-X2.6-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 61.5 | 69.6 | +12 % | 82.6 | 84 % | 61.9 |
| decode tok/s, 2k context | 55.9 | 66.2 | +14 % | 78.7 | 84 % | 57.9 |
| decode tok/s, 32k context | 42.2 | 49.5 | +16 % | 56.1 | 88 % | 42.6 |
| prefill tok/s, 1k document | 1750.6 | 2754.4 | +57 % | 7518.2 | 37 % | 1478.8 |
| prefill tok/s, 2k document | 1851.2 | 2775.0 | +50 % | 7443.3 | 37 % | 1563.4 |
| prefill tok/s, 8k document | 1804.3 | 2712.5 | +50 % | 7049.8 | 38 % | 1575.6 |
| prefill tok/s, 16k document | 1632.4 | 2496.2 | +53 % | 6585.7 | 38 % | 1411.3 |
| prefill tok/s, 32k document | 1339.9 | 2130.5 | +59 % | 5819.4 | 37 % | 1158.7 |
| 4 streams, aggregate decode tok/s | 155.6 | 245.4 | +49 % | 294.8 | 83 % | 164.9 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975630)), Loom on 2026-11-17 ([DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825529)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825529).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975630). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `8fef91d`).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 132.4 | 162.5 | +23 % | 234.4 | 69 % | 120.3 |
| decode tok/s, 2k context | 124.0 | 151.6 | +16 % | 223.2 | 68 % | 131.2 |
| decode tok/s, 32k context | 100.1 | 115.5 | +11 % | 159.1 | 73 % | 103.8 |
| prefill tok/s, 1k document | 5036.7 | 8920.2 | +77 % | 27269.5 | 33 % | 4097.3 |
| prefill tok/s, 2k document | 5680.8 | 9155.6 | +61 % | 26997.6 | 34 % | 4647.6 |
| prefill tok/s, 8k document | 5966.3 | 9044.1 | +52 % | 25570.5 | 35 % | 4705.3 |
| prefill tok/s, 16k document | 5592.1 | 8293.0 | +48 % | 23887.0 | 35 % | 4453.6 |
| prefill tok/s, 32k document | 4841.1 | 6971.2 | +44 % | 21107.7 | 33 % | 3807.7 |
| 4 streams, aggregate decode tok/s | 287.7 | 552.5 | +92 % | 836.7 | 66 % | 248.7 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-15 ([DevLab Dispatch run 43633464433](https://github.com/loom-fun/loom-skills/actions/runs/43633464433/job/132565078062)), Loom on 2026-11-17 ([DevLab Dispatch run 43993223590](https://github.com/loom-fun/loom-skills/actions/runs/43993223590/job/133738848948)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-133738799806, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43993223590](https://github.com/loom-fun/loom-skills/actions/runs/43993223590/job/133738848948).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43633464433](https://github.com/loom-fun/loom-skills/actions/runs/43633464433/job/132565078062). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `203cf33`).
- — not measured; n/a not applicable.

### Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline |
|---|---|---|---|---|---|
| decode tok/s, short prompt | 131.6 | 159.6 | +21 % | 244.7 | 65 % |
| decode tok/s, 2k context | 125.3 | 148.7 | +19 % | 233.1 | 64 % |
| decode tok/s, 32k context | 100.2 | 113.8 | +14 % | 166.1 | 69 % |
| prefill tok/s, 1k document | 5122.3 | 8607.0 | +68 % | 24797.4 | 35 % |
| prefill tok/s, 2k document | 5724.5 | 8841.7 | +54 % | 24550.1 | 36 % |
| prefill tok/s, 8k document | 5974.8 | 8775.0 | +47 % | 23252.4 | 38 % |
| prefill tok/s, 16k document | 5555.8 | 7883.6 | +42 % | 21721.6 | 36 % |
| prefill tok/s, 32k document | 4812.8 | 6564.2 | +36 % | 19194.2 | 34 % |
| 4 streams, aggregate decode tok/s | 299.1 | 558.5 | +87 % | 873.5 | 64 % |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`; the same GGUF, the same machine and session, the same prompts; Loom served with the active wait. Values are the median of 2 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- Measured on AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04, a named machine (this GPU has no DevLab runner); both engines ran on it.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: named-machine run.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon RX 9070 XT (gfx1201, 16 GB) at 640 GB/s and 195 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `1c503ee`).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | ✅ | `reasoning_effort`: low, high (default high) |
| speculative decoding | — | not applicable |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 194,560 (its memory); Radeon gfx1201 16 GB up to 75,776 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 | Radeon gfx1201 16 GB |
|---|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (79/79) ¹ | ✅ pass (79/79) ² | ❌ no evidence |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `3b8cb88`; the nightly gates re-run it) | ? not re-run on this package (the last pass was on a previous build, sha256 `3b8cb88`; the nightly gates re-run it) | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825529), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 43993223590](https://github.com/loom-fun/loom-skills/actions/runs/43993223590/job/133738848948), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-133738799806, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825529), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D05), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 43993223590](https://github.com/loom-fun/loom-skills/actions/runs/43993223590/job/133738848948), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-133738799806, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [bartowski/Spark-X2.6-4B-GGUF](https://huggingface.co/bartowski/Spark-X2.6-4B-GGUF) @ `17682e3`, `Spark-X2.6-4B-Q4_K_M.gguf`
