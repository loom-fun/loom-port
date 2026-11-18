---
base_model: unsloth/Qwen3.5-0.8B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- gfx1201-16gb
- vision
- image-text-to-text
---

# Qwen3.5-0.8B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (`Qwen3.5-0.8B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo", AMD Radeon AI PRO R9700 and AMD Radeon gfx1201 16 GB class (RX 9070 XT, RX 9070) GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-0.8B-loom:chat --materialize=copy --output=Qwen3.5-0.8B
loom-serve --model=Qwen3.5-0.8B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-0.8B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-0.8B-loom:chat --materialize=copy --output=Qwen3.5-0.8B
loom-serve --model=Qwen3.5-0.8B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-0.8B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-0.8B-loom:chat-16gb --materialize=copy --output=Qwen3.5-0.8B
loom-serve --model=Qwen3.5-0.8B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=15000000000 --state_slab_bytes=4mib --weight_slab_bytes=64mib --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.
- `--state_slab_bytes` sets the allocation slab size for state memory.
- `--weight_slab_bytes` sets the allocation slab size for weight memory.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-0.8B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 202.0 | 264.8 | +16 % | 414.1 | 64 % | 228.6 |
| decode tok/s, 2k context | 194.3 | 248.8 | +17 % | 395.5 | 63 % | 213.0 |
| decode tok/s, 32k context | 143.3 | 168.4 | +15 % | 236.1 | 71 % | 146.1 |
| prefill tok/s, 1k document | 8815.7 | 12890.2 | +46 % | 57804.0 | 22 % | 7342.5 |
| prefill tok/s, 2k document | 9494.1 | 13238.5 | +39 % | 56444.9 | 23 % | 7841.3 |
| prefill tok/s, 8k document | 9141.6 | 13204.0 | +44 % | 49466.7 | 27 % | 7751.8 |
| prefill tok/s, 16k document | 7454.1 | 11352.8 | +52 % | 42466.5 | 27 % | 6150.8 |
| prefill tok/s, 32k document | 5638.8 | 8870.0 | +57 % | 33098.7 | 27 % | 4673.1 |
| 4 streams, aggregate decode tok/s | 455.5 | 790.1 | +30 % | 1567.9 | 50 % | 607.5 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300521)), Loom on 2026-11-17 ([DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002301)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002301).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300521). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `b03c0be`).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 252.4 | 492.3 | +46 % | 1175.3 | 42 % | 337.6 |
| decode tok/s, 2k context | 245.7 | 457.4 | +38 % | 1122.4 | 41 % | 331.7 |
| decode tok/s, 32k context | 207.2 | 351.1 | +31 % | 670.1 | 52 % | 267.1 |
| prefill tok/s, 1k document | 16082.8 | 31257.3 | +94 % | 209662.0 | 15 % | 14658.8 |
| prefill tok/s, 2k document | 19249.0 | 33695.9 | +75 % | 204732.5 | 16 % | 17579.1 |
| prefill tok/s, 8k document | 21466.3 | 34259.0 | +60 % | 179421.5 | 19 % | 18663.5 |
| prefill tok/s, 16k document | 19922.8 | 30292.8 | +52 % | 154031.0 | 20 % | 16864.9 |
| prefill tok/s, 32k document | 16958.6 | 25117.7 | +48 % | 120053.0 | 21 % | 13761.0 |
| 4 streams, aggregate decode tok/s | 690.1 | 1537.8 | +123 % | 4449.7 | 35 % | 691.1 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-14 ([DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026257)), Loom on 2026-11-17 ([DevLab Dispatch run 43993251192](https://github.com/loom-fun/loom-skills/actions/runs/43993251192/job/133738939658)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43993251192](https://github.com/loom-fun/loom-skills/actions/runs/43993251192/job/133738939658).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026257). Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `203cf33`).
- — not measured; n/a not applicable.

### Radeon RX 9070 XT

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 235.1 | 461.2 | +25 % | 1227.1 | 38 % | 368.6 |
| decode tok/s, 2k context | 231.2 | 434.3 | +21 % | 1171.9 | 37 % | 359.2 |
| decode tok/s, 32k context | 198.1 | 337.7 | +20 % | 699.6 | 48 % | 281.6 |
| prefill tok/s, 1k document | 16311.6 | 29184.5 | +79 % | 190655.3 | 15 % | 16034.0 |
| prefill tok/s, 2k document | 19477.8 | 32033.1 | +64 % | 186172.6 | 17 % | 19554.2 |
| prefill tok/s, 8k document | 21747.2 | 32551.8 | +50 % | 163156.1 | 20 % | 21169.8 |
| prefill tok/s, 16k document | 19772.5 | 29273.2 | +48 % | 140067.5 | 21 % | 19254.3 |
| prefill tok/s, 32k document | 16533.9 | 24450.1 | +48 % | 109169.7 | 22 % | 15844.0 |
| 4 streams, aggregate decode tok/s | 700.9 | 1487.8 | +62 % | 4645.7 | 32 % | 916.6 |
| speculative decoding, drafted tokens accepted | n/a | n/a | n/a | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same machine and session, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): no drafting on either engine (no MTP head in the GGUF and no drafter published for this exact model). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 -c 36864 -np 1`.
- Measured on AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04, a named machine (this GPU has no DevLab runner); both engines ran on it.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: named-machine run.
- llama.cpp Vulkan: measured 2026-11-17; source: named-machine run. Archive sha256 `9759acd`.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon RX 9070 XT (gfx1201, 16 GB) at 640 GB/s and 195 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `963ead9`).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | — | not applicable |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 | Radeon RX 9070 XT |
|---|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (72/72) ¹ | ✅ pass (72/72) ² | ✅ pass (72/72) ⁵ |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | — not applicable | — not applicable | — not applicable |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ✅ pass ⁶ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `10f41fd`; the nightly gates re-run it) | ? not re-run on this package (the last pass was on a previous build, sha256 `10f41fd`; the nightly gates re-run it) | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002301), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 43993251192](https://github.com/loom-fun/loom-skills/actions/runs/43993251192/job/133738939658), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002301), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 43993251192](https://github.com/loom-fun/loom-skills/actions/runs/43993251192/job/133738939658), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-2-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ⁵ named-machine run, 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`).
- ⁶ named-machine run, LEVEL=dev, 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`).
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

- checkpoint: [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) @ `6ab4614`, `Qwen3.5-0.8B-Q4_K_M.gguf`
- projector: [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) @ `6ab4614`, `mmproj-F16.gguf`
