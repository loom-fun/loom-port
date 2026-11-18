---
base_model: unsloth/Qwen3.5-4B-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- gfx1201-16gb
- gfx1150
- speculative-decoding
- dflash
- vision
- image-text-to-text
---

# Qwen3.5-4B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (`Qwen3.5-4B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo", AMD Radeon AI PRO R9700, AMD Radeon gfx1201 16 GB class (RX 9070 XT, RX 9070) and AMD Radeon 890M GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-4B-loom:chat --materialize=copy --output=Qwen3.5-4B
loom-serve --model=Qwen3.5-4B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-4B-loom:chat --materialize=copy --output=Qwen3.5-4B
loom-serve --model=Qwen3.5-4B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-4B-loom:chat-16gb --materialize=copy --output=Qwen3.5-4B
loom-serve --model=Qwen3.5-4B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=15000000000 --state_slab_bytes=4mib --weight_slab_bytes=64mib --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.
- `--state_slab_bytes` sets the allocation slab size for state memory.
- `--weight_slab_bytes` sets the allocation slab size for weight memory.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, `--memory_bytes=15000000000` bounds the memory pool: this package serves up to 151,552 tokens per request (its native context is 262,144).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon 890M (gfx1150)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/unsloth-Qwen3.5-4B-loom:chat-gfx1150 --materialize=copy --output=Qwen3.5-4B
loom-serve --model=Qwen3.5-4B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=14000000000 --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--memory_bytes` sets the serving memory budget for this GPU.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, `--memory_bytes=14000000000` bounds the memory pool: this package serves up to 63,488 tokens per request (its native context is 262,144).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 55.9 | 87.6 | +57 % | 156.7 | 56 % | 49.9 |
| decode tok/s, 2k context | 58.8 | 84.2 | +43 % | 178.3 | 47 % | 48.4 |
| decode tok/s, 32k context | 49.0 | 64.2 | +31 % | 128.7 | 50 % | 31.9 |
| prefill tok/s, 1k document | 1681.3 | 2839.5 | +69 % | 8188.4 | 35 % | 1361.5 |
| prefill tok/s, 2k document | 1776.6 | 2888.9 | +63 % | 8114.6 | 36 % | 1436.9 |
| prefill tok/s, 8k document | 1761.1 | 2889.1 | +64 % | 7698.3 | 38 % | 1453.6 |
| prefill tok/s, 16k document | 1614.1 | 2668.5 | +65 % | 7205.4 | 37 % | 1356.8 |
| prefill tok/s, 32k document | 1352.6 | 2322.1 | +72 % | 6387.4 | 36 % | 1152.6 |
| 4 streams, aggregate decode tok/s | 166.0 | 228.2 | +37 % | 307.6 | 74 % | 160.5 |
| speculative decoding, drafted tokens accepted | — | 53 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43400168275](https://github.com/loom-fun/loom-skills/actions/runs/43400168275/job/131800803214)), Loom on 2026-11-17 ([DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002131)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.5-4B-DFlash-GGUF / Qwen3.5-4B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Not supported / not measured: llama.cpp ROCm: llama.cpp loads AtomicChat/Qwen3.5-4B-DFlash-GGUF (a conversion of the same z-lab/Qwen3.5-4B-DFlash drafter): the card's magnitudedev conversion fails to load in llama.cpp b1374/b12211; llama.cpp Vulkan: llama.cpp loads AtomicChat/Qwen3.5-4B-DFlash-GGUF (a conversion of the same z-lab/Qwen3.5-4B-DFlash drafter): the card's magnitudedev conversion fails to load in llama.cpp b1374/b12211.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002131).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43400168275](https://github.com/loom-fun/loom-skills/actions/runs/43400168275/job/131800803214). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `8fef91d`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 33 %, decode at 2k 44 %, decode at 32k 42 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 94.0 | 204.3 | +66 % | 450.9 | 45 % | 123.4 |
| decode tok/s, 2k context | 109.9 | 193.8 | +60 % | 503.5 | 38 % | 120.9 |
| decode tok/s, 32k context | 100.9 | 145.7 | +44 % | 365.2 | 40 % | 91.4 |
| prefill tok/s, 1k document | 4985.2 | 8337.0 | +67 % | 29700.4 | 28 % | 4154.3 |
| prefill tok/s, 2k document | 5555.1 | 8784.9 | +58 % | 29432.7 | 30 % | 4541.5 |
| prefill tok/s, 8k document | 5811.0 | 8927.8 | +54 % | 27922.6 | 32 % | 4650.6 |
| prefill tok/s, 16k document | 5496.7 | 8288.9 | +51 % | 26134.8 | 32 % | 4378.2 |
| prefill tok/s, 32k document | 4896.7 | 7208.4 | +47 % | 23167.9 | 31 % | 3855.0 |
| 4 streams, aggregate decode tok/s | 332.4 | 535.5 | +37 % | 873.0 | 61 % | 390.9 |
| speculative decoding, drafted tokens accepted | — | 54 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-14 ([DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026297)), Loom on 2026-11-17 ([DevLab Dispatch run 43993264125](https://github.com/loom-fun/loom-skills/actions/runs/43993264125/job/133738991621)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.5-4B-DFlash-GGUF / Qwen3.5-4B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43993264125](https://github.com/loom-fun/loom-skills/actions/runs/43993264125/job/133738991621).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633451014](https://github.com/loom-fun/loom-skills/actions/runs/43633451014/job/132565026297). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `203cf33`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 34 %, decode at 2k 43 %, decode at 32k 42 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline |
|---|---|---|---|---|---|
| decode tok/s, short prompt | 94.6 | 202.5 | +114 % | 470.7 | 43 % |
| decode tok/s, 2k context | 107.6 | 197.7 | +84 % | 540.8 | 37 % |
| decode tok/s, 32k context | 101.1 | 146.3 | +45 % | 381.3 | 38 % |
| prefill tok/s, 1k document | 5134.4 | 8016.4 | +56 % | 27007.9 | 30 % |
| prefill tok/s, 2k document | 5565.4 | 8526.0 | +53 % | 26764.5 | 32 % |
| prefill tok/s, 8k document | 5804.9 | 8609.7 | +48 % | 25391.3 | 34 % |
| prefill tok/s, 16k document | 5461.8 | 8073.1 | +48 % | 23765.5 | 34 % |
| prefill tok/s, 32k document | 4850.8 | 6936.4 | +43 % | 21067.7 | 33 % |
| 4 streams, aggregate decode tok/s | 333.5 | 542.2 | +63 % | 911.5 | 59 % |
| speculative decoding, drafted tokens accepted | — | — | — | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`; the same GGUF, the same machine and session, the same prompts; Loom served with the active wait. Values are the median of 2 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.5-4B-DFlash-GGUF / Qwen3.5-4B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- Measured on AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04, a named machine (this GPU has no DevLab runner); both engines ran on it.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-16; device AMD Ryzen 7 9800X3D 8-Core Processor, AMD Radeon RX 9070 XT, Ubuntu 26.04; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: named-machine run.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon RX 9070 XT (gfx1201, 16 GB) at 640 GB/s and 195 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `1c503ee`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 34 %, decode at 2k 45 %, decode at 32k 42 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon 890M (gfx1150)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 21.7 | 31.1 † | +43 % | 35.2 | 88 % | 21.1 |
| decode tok/s, 2k context | 24.0 | 28.2 † | +18 % | 34.3 | 82 % | 21.2 |
| decode tok/s, 32k context | 17.2 | 22.4 † | +30 % | 25.4 | 88 % | 14.5 |
| prefill tok/s, 1k document | 702.7 | 995.5 † | +42 % | 3303.1 | 30 % | 608.0 |
| prefill tok/s, 2k document | 703.4 | 1016.4 † | +44 % | 3273.4 | 31 % | 640.5 |
| prefill tok/s, 8k document | 624.7 | 1021.2 † | +62 % | 3105.4 | 33 % | 631.5 |
| prefill tok/s, 16k document | 497.2 | 1040.7 † | +78 % | 2906.6 | 36 % | 583.4 |
| prefill tok/s, 32k document | 356.8 | 929.2 † | +88 % | 2576.6 | 36 % | 495.1 |
| 4 streams, aggregate decode tok/s | 74.4 | 82.3 † | +11 % | 136.7 | 60 % | 69.4 |
| speculative decoding, drafted tokens accepted | — | 53 % † | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same machine and session, the same prompts; Loom served with the active wait. Values are the median of 1 sessions (a session's value is the median of its samples: 2 samples for decode, decode_2k, decode_32k, prefill_1k, prefill_2k, prefill_8k, prefill_16k, prefill_32k) (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (magnitudedev/Qwen3.5-4B-DFlash-GGUF / Qwen3.5-4B-DFlash-Q8_0.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:AtomicChat/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash.Q8_0.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD Ryzen AI 9 HX 375 w/ Radeon 890M (HP OmniBook Ultra 14, 32 GB LPDDR5X-7500; local machine hp-omni-1, not a DevLab runner), AMD Radeon 890M Graphics (gfx1150), Ubuntu 26.04, Linux 7.0.0-43-generic, a named machine (this GPU has no DevLab runner); both engines ran on it.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-16; device AMD Ryzen AI 9 HX 375 w/ Radeon 890M (HP OmniBook Ultra 14, 32 GB LPDDR5X-7500; local machine hp-omni-1, not a DevLab runner), AMD Radeon 890M Graphics (gfx1150), Ubuntu 26.04, Linux 7.0.0-43-generic; hrx-loom `0.2.0` (hrx-system `0cd370f`); source: named-machine run.
- llama.cpp Vulkan: measured 2026-11-16; source: named-machine run. Archive sha256 `9759acd`.
- † Measured on programs other than this repository's (sha256 `0d6ec6f`, this repository's `6a47f53`): the value describes another build of the package until a session re-measures it.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon 890M (gfx1150) at 96 GB/s and 24 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `0c53160`); single-pass ceiling (no acceptance measured on this package) for decode, decode at 2k, decode at 32k; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 3, on by default; drafter [magnitudedev/Qwen3.5-4B-DFlash-GGUF](https://huggingface.co/magnitudedev/Qwen3.5-4B-DFlash-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon gfx1201 16 GB up to 151,552 (its memory); Radeon 890M up to 63,488 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 | Radeon gfx1201 16 GB | Radeon 890M |
|---|---|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (73/73) ¹ | ✅ pass (73/73) ² | ❌ no evidence | ❌ no evidence |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ | ❌ no evidence | ? not re-run on this package (the last pass was on a previous build, sha256 `0d6ec6f`; the nightly gates re-run it) |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `1b31c06`; the nightly gates re-run it) | ? not re-run on this package (the last pass was on a previous build, sha256 `1b31c06`; the nightly gates re-run it) | ❌ no evidence | ❌ no evidence |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002131), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 43993264125](https://github.com/loom-fun/loom-skills/actions/runs/43993264125/job/133738991621), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088715568](https://github.com/loom-fun/loom-skills/actions/runs/44088715568/job/134058002131), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D07), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 43993264125](https://github.com/loom-fun/loom-skills/actions/runs/43993264125/job/133738991621), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-7-133738799762, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) @ `e87f176`, `Qwen3.5-4B-Q4_K_M.gguf`
- drafter: [magnitudedev/Qwen3.5-4B-DFlash-GGUF](https://huggingface.co/magnitudedev/Qwen3.5-4B-DFlash-GGUF) @ `0094e74`, `Qwen3.5-4B-DFlash-Q8_0.gguf`
- projector: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) @ `e87f176`, `mmproj-F16.gguf`
