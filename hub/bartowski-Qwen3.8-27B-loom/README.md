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

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Qwen3.8-27B-loom:chat --materialize=copy --output=qwen3.8-27b
loom-serve --model=qwen3.8-27b '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Qwen3.8-27B-loom:chat-r9700 --materialize=copy --output=qwen3.8-27b
loom-serve --model=qwen3.8-27b '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 120,832 tokens per request (its native context is 262,144).

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 21.1 | 28.3 | +30 % | 32.3 | 88 % | 21.8 |
| decode tok/s, 2k context | 21.2 | 26.6 | +25 % | 31.4 | 85 % | 20.8 |
| decode tok/s, 32k context | 19.2 | 23.2 | +21 % | 28.6 | 81 % | 18.0 |
| prefill tok/s, 1k document | 333.6 | 543.4 | +63 % | 1185.9 | 46 % | 272.5 |
| prefill tok/s, 2k document | 341.4 | 546.8 | +60 % | 1181.2 | 46 % | 275.6 |
| prefill tok/s, 8k document | 342.8 | 553.4 | +61 % | 1154.0 | 48 % | 273.7 |
| prefill tok/s, 16k document | 326.0 | 525.7 | +61 % | 1119.5 | 47 % | 261.2 |
| prefill tok/s, 32k document | 293.6 | 475.7 | +62 % | 1056.5 | 45 % | 236.6 |
| 4 streams, aggregate decode tok/s | 38.3 | 46.8 | +20 % | 51.2 | 91 % | 38.9 |
| speculative decoding, drafted tokens accepted | — | 64 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975716)), Loom on 2026-11-17 ([DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825618)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825618).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975716). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `9217c8e`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 50 %, decode at 2k 48 %, decode at 32k 50 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 45.8 | 74.2 | +34 % | 95.3 | 78 % | 55.3 |
| decode tok/s, 2k context | 45.1 | 67.7 | +26 % | 89.2 | 76 % | 53.8 |
| decode tok/s, 32k context | 40.9 | 55.0 | +10 % | 81.2 | 68 % | 49.9 |
| prefill tok/s, 1k document | 1069.2 | 1715.4 | +60 % | 4301.4 | 40 % | 786.6 |
| prefill tok/s, 2k document | 1129.5 | 1774.2 | +57 % | 4284.5 | 41 % | 820.5 |
| prefill tok/s, 8k document | 1165.5 | 1840.0 | +58 % | 4185.6 | 44 % | 854.7 |
| prefill tok/s, 16k document | 1119.8 | 1759.1 | +57 % | 4060.7 | 43 % | 822.8 |
| prefill tok/s, 32k document | 1026.2 | 1617.6 | +58 % | 3832.0 | 42 % | 761.1 |
| 4 streams, aggregate decode tok/s | 84.0 | 117.9 | +18 % | 145.3 | 81 % | 100.2 |
| speculative decoding, drafted tokens accepted | — | 64 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-15 ([DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736)), Loom on 2026-11-17 ([DevLab Dispatch run 44021706241](https://github.com/loom-fun/loom-skills/actions/runs/44021706241/job/133832514032)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): MTP on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-133832514026, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 44021706241](https://github.com/loom-fun/loom-skills/actions/runs/44021706241/job/133832514032).
- llama.cpp Vulkan: measured 2026-11-15; source: [DevLab Dispatch run 43770309370](https://github.com/loom-fun/loom-skills/actions/runs/43770309370/job/132984561736). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `040b6bf`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 53 %, decode at 2k 48 %, decode at 32k 50 %; 4 streams run without drafting, so its ceiling is single-pass.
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

- ¹ [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825618), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 44021706241](https://github.com/loom-fun/loom-skills/actions/runs/44021706241/job/133832514032), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-133832514026, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088665443](https://github.com/loom-fun/loom-skills/actions/runs/44088665443/job/134057825618), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D03), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 44021706241](https://github.com/loom-fun/loom-skills/actions/runs/44021706241/job/133832514032), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-133832514026, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) @ `87410e7`, `Qwen3.8-27B-Q4_K_M.gguf`
- projector: [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) @ `87410e7`, `mmproj-Qwen3.8-27B-f16.gguf`
