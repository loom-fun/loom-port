---
base_model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- gfx1201-16gb
- speculative-decoding
- dflash
- vision
- image-text-to-text
- gemma4
---

# NVIDIA-Nemotron-3.5-Bolt-E4B-4GB (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) (`Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo", AMD Radeon AI PRO R9700 and AMD Radeon gfx1201 16 GB class (RX 9070 XT, RX 9070) GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom:chat --materialize=copy --output=nemotron-3.5-bolt-e4b
loom-serve --model=nemotron-3.5-bolt-e4b '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "nemotron-3.5-bolt-e4b", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom:chat --materialize=copy --output=nemotron-3.5-bolt-e4b
loom-serve --model=nemotron-3.5-bolt-e4b '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "nemotron-3.5-bolt-e4b", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom:chat-16gb --materialize=copy --output=nemotron-3.5-bolt-e4b
loom-serve --model=nemotron-3.5-bolt-e4b '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=15000000000 --state_slab_bytes=4mib --weight_slab_bytes=64mib --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.
- `--state_slab_bytes` sets the allocation slab size for state memory.
- `--weight_slab_bytes` sets the allocation slab size for weight memory.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, `--memory_bytes=15000000000` bounds the memory pool: this package serves up to 35,840 tokens per request (its native context is 131,072).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "nemotron-3.5-bolt-e4b", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 54.9 | 97.7 | +57 % | 143.6 | 68 % | 62.3 |
| decode tok/s, 2k context | 51.5 | 84.9 | +65 % | 134.1 | 63 % | 50.5 |
| decode tok/s, 32k context | 41.8 | 63.2 | +51 % | 106.4 | 59 % | 34.4 |
| prefill tok/s, 1k document | 1672.1 | 2821.1 | +69 % | 7146.0 | 39 % | 1409.2 |
| prefill tok/s, 2k document | 1711.0 | 3052.7 | +78 % | 7093.8 | 43 % | 1496.7 |
| prefill tok/s, 8k document | 1641.6 | 3079.6 | +88 % | 6812.0 | 45 % | 1430.2 |
| prefill tok/s, 16k document | 1480.9 | 2775.4 | +87 % | 6469.3 | 43 % | 1291.1 |
| prefill tok/s, 32k document | 1218.7 | 2386.9 | +96 % | 5878.0 | 41 % | 1071.8 |
| 4 streams, aggregate decode tok/s | 163.9 | 219.6 | +29 % | 255.2 | 86 % | 170.7 |
| speculative decoding, drafted tokens accepted | — | 66 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 2 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43400470470](https://github.com/loom-fun/loom-skills/actions/runs/43400470470/job/131801831202)), Loom on 2026-11-17 ([DevLab Dispatch run 44170988612](https://github.com/loom-fun/loom-skills/actions/runs/44170988612/job/134349810010)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash / Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: [DevLab Dispatch run 44170988612](https://github.com/loom-fun/loom-skills/actions/runs/44170988612/job/134349810010).
- ¹ Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D02), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: [DevLab Dispatch run 44176500311](https://github.com/loom-fun/loom-skills/actions/runs/44176500311/job/134369226378).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43400470470](https://github.com/loom-fun/loom-skills/actions/runs/43400470470/job/131801831202). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `92f41d4`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 37 %, decode at 2k 34 %, decode at 32k 34 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 102.7 | 228.0 | +59 % | 409.2 | 56 % | 143.1 |
| decode tok/s, 2k context | 98.4 | 192.8 | +44 % | 374.3 | 52 % | 133.9 |
| decode tok/s, 32k context | 75.8 | 148.7 | +39 % | 294.5 | 50 % | 106.6 |
| prefill tok/s, 1k document | 4789.0 | 8818.7 | +84 % | 25919.3 | 34 % | 3744.9 |
| prefill tok/s, 2k document | 5158.2 | 9928.8 | +92 % | 25729.9 | 39 % | 4330.8 |
| prefill tok/s, 8k document | 4907.7 | 10114.5 | +106 % | 24707.8 | 41 % | 4399.0 |
| prefill tok/s, 16k document | 4223.5 | 9585.6 | +127 % | 23464.9 | 41 % | 4154.3 |
| prefill tok/s, 32k document | 3263.3 | 8218.9 | +125 % | 21320.1 | 39 % | 3655.5 |
| 4 streams, aggregate decode tok/s | 313.0 | 508.0 | +36 % | 724.3 | 70 % | 374.9 |
| speculative decoding, drafted tokens accepted | — | 67 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-14 ([DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980)), Loom on 2026-11-17 ([DevLab Dispatch run 44176500311](https://github.com/loom-fun/loom-skills/actions/runs/44176500311/job/134369226345)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash / Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-134369226273, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown); source: [DevLab Dispatch run 44176500311](https://github.com/loom-fun/loom-skills/actions/runs/44176500311/job/134369226345).
- ¹ Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-134399138898, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown); source: [DevLab Dispatch run 44184998256](https://github.com/loom-fun/loom-skills/actions/runs/44184998256/job/134399138898).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `92f41d4`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 37 %, decode at 2k 33 %, decode at 32k 33 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 101.1 | 226.9 † | +57 % | 427.2 | 53 % | 144.1 |
| decode tok/s, 2k context | 97.4 | 194.1 † | +52 % | 395.5 | 49 % | 128.0 |
| decode tok/s, 32k context | 80.8 | 153.9 † | +36 % | 317.7 | 48 % | 112.8 |
| prefill tok/s, 1k document | 4875.8 | 7463.8 † | +53 % | 23569.6 | 32 % | 4421.7 |
| prefill tok/s, 2k document | 5161.8 | 8598.6 † | +67 % | 23397.4 | 37 % | 5128.5 |
| prefill tok/s, 8k document | 4891.5 | 8444.9 † | +57 % | 22467.9 | 38 % | 5375.8 |
| prefill tok/s, 16k document | 4210.2 | 7938.0 † | +57 % | 21337.7 | 37 % | 5069.8 |
| prefill tok/s, 32k document | 3260.9 | 5946.4 † | +34 % | 19387.3 | 31 % | 4423.5 |
| 4 streams, aggregate decode tok/s | 310.6 | 506.1 † | +35 % | 756.2 | 67 % | 374.9 |
| speculative decoding, drafted tokens accepted | — | 63 % † | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same machine and session, the same prompts; Loom served with the active wait. Values are the median of 2 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash / Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04, a named machine (this GPU has no DevLab runner); both engines ran on it.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: named-machine run.
- llama.cpp Vulkan: measured 2026-11-17; source: named-machine run. Archive sha256 `9759acd`.
- † Measured on programs other than this repository's (sha256 `0589ed2`, this repository's `c0f2fff`): the value describes another build of the package until a session re-measures it.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon RX 9070 XT (gfx1201, 16 GB) at 640 GB/s and 195 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `8925205`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 37 %, decode at 2k 34 %, decode at 32k 35 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | ? | not determined |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 131,072 tokens per request; Radeon gfx1201 16 GB up to 35,840 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 | Radeon gfx1201 16 GB |
|---|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (89/89) ¹ | ✅ pass (89/89) ² | ❌ no evidence |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ❌ fail on a previous build (sha256 `0589ed2`), not re-run on this package ⁵ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ | ❌ fail on a previous build (sha256 `0589ed2`), not re-run on this package ⁵ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ? not re-run on this package (the last pass was on a previous build, sha256 `0589ed2`; the nightly gates re-run it) |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ fail on a previous build (sha256 `87c2b99`), not re-run on this package ⁶ | ❌ fail on a previous build (sha256 `87c2b99`), not re-run on this package ⁷ | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44176500311](https://github.com/loom-fun/loom-skills/actions/runs/44176500311/job/134369226378), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D02), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`).
- ² [DevLab Dispatch run 44184998256](https://github.com/loom-fun/loom-skills/actions/runs/44184998256/job/134399138898), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-134399138898, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown).
- ³ [DevLab Dispatch run 44176500311](https://github.com/loom-fun/loom-skills/actions/runs/44176500311/job/134369226378), LEVEL=full, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D02), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`).
- ⁴ [DevLab Dispatch run 44184998256](https://github.com/loom-fun/loom-skills/actions/runs/44184998256/job/134399138898), LEVEL=full, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-134399138898, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown).
- ⁵ named-machine run, LEVEL=dev, 2026-11-17; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`).
- ⁶ [DevLab Dispatch run 43708727219](https://github.com/loom-fun/loom-skills/actions/runs/43708727219/job/132795459714), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁷ [DevLab Dispatch run 43712511169](https://github.com/loom-fun/loom-skills/actions/runs/43712511169/job/132806976715), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132806976715, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.

## Files

- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).
- `program/*.loom`, `weights.loom`: the generated Loom programs.
- `tokenizer.json`: the tokenizer.
- `llm_config.json`: the configuration the programs were generated from.
- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the files above.
- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.

Versions: card schema `loom-card/3`; loom-skills `77e9d31`; hrx-loom `0.2.0` (install fingerprint `c6c6e800197899e8`); card generator `318fcac`.

Source files, fetched by `loom-fetch` from their own repositories:

- checkpoint: [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) @ `1db54d5`, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`
- drafter: [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash) @ `0949a2e`, `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`
- projector: [unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) @ `b738967`, `mmproj-F16.gguf`
