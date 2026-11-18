---
base_model: ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF
license: apache-2.0
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- dflash
---

# Qwen3-Coder-30B-A3B-Instruct (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF) (`Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

Open your GPU and copy its commands.

<details>
<summary>AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/ggml-org-Qwen3-Coder-30B-A3B-Instruct-loom:chat --materialize=copy --output=Qwen3-Coder-30B-A3B-Instruct
loom-serve --model=Qwen3-Coder-30B-A3B-Instruct '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

In another terminal, send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

</details>

<details>
<summary>AMD Radeon AI PRO R9700 (gfx1201, 32 GB)</summary>

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/ggml-org-Qwen3-Coder-30B-A3B-Instruct-loom:chat-r9700 --materialize=copy --output=Qwen3-Coder-30B-A3B-Instruct
loom-serve --model=Qwen3-Coder-30B-A3B-Instruct '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed --parameter_mode=preload
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.
- `--parameter_mode=preload` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.

On this GPU, the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front): this package serves up to 94,208 tokens per request (its native context is 262,144).

In another terminal, send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "messages": [{"role": "user", "content": "Hello"}]}'
```

</details>

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 28.9 | 68.0 | +135 % | 82.9 | 82 % | 17.7 |
| decode tok/s, 2k context | 33.5 | 60.4 | +80 % | 88.5 | 68 % | 22.8 |
| decode tok/s, 32k context | 18.9 | 34.5 | +83 % | 39.2 | 88 % | 9.8 |
| prefill tok/s, 1k document | 1498.6 | 2275.2 | +52 % | 10078.2 | 23 % | 1100.4 |
| prefill tok/s, 2k document | 1517.0 | 2323.2 | +53 % | 9443.9 | 25 % | 1133.6 |
| prefill tok/s, 8k document | 1256.0 | 2046.2 | +63 % | 6855.1 | 30 % | 933.7 |
| prefill tok/s, 16k document | 963.3 | 1525.5 | +58 % | 5020.2 | 30 % | 705.0 |
| prefill tok/s, 32k document | 648.4 | 961.3 | +48 % | 3269.8 | 29 % | 478.7 |
| 4 streams, aggregate decode tok/s | 131.7 | 187.9 | +37 % | 332.4 | 57 % | 136.7 |
| speculative decoding, drafted tokens accepted | — | 58 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975653)), Loom on 2026-11-17 ([DevLab Dispatch run 44088689861](https://github.com/loom-fun/loom-skills/actions/runs/44088689861/job/134057909660)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF / Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf) on both engines; draft depth: Loom 1, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF/Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF/Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088689861](https://github.com/loom-fun/loom-skills/actions/runs/44088689861/job/134057909660).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43390795404](https://github.com/loom-fun/loom-skills/actions/runs/43390795404/job/131769975653). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `b03c0be`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 1) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 27 %, decode at 2k 44 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 54.8 | 158.3 | +189 % | 236.2 | 67 % | 44.9 |
| decode tok/s, 2k context | 64.1 | 134.2 | +109 % | 256.0 | 52 % | 56.0 |
| decode tok/s, 32k context | 42.7 | 67.0 | +57 % | 111.3 | 60 % | 31.5 |
| prefill tok/s, 1k document | 4423.0 | 7072.0 | +60 % | 36555.0 | 19 % | 3282.1 |
| prefill tok/s, 2k document | 4506.0 | 6900.7 | +53 % | 34254.2 | 20 % | 3399.1 |
| prefill tok/s, 8k document | 3819.8 | 6335.6 | +66 % | 24864.3 | 25 % | 2925.0 |
| prefill tok/s, 16k document | 3005.8 | 4899.0 | +63 % | 18209.0 | 27 % | 2295.8 |
| prefill tok/s, 32k document | 2106.8 | 3107.3 | +47 % | 11860.0 | 26 % | 1599.7 |
| 4 streams, aggregate decode tok/s | 277.6 | 464.5 | +56 % | 943.2 | 49 % | 297.4 |
| speculative decoding, drafted tokens accepted | — | 56 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-14 ([DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945408)), Loom on 2026-11-17 ([DevLab Dispatch run 43993245028](https://github.com/loom-fun/loom-skills/actions/runs/43993245028/job/133738926272)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF / Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf) on both engines; draft depth: Loom 1, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF/Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF/Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-133738799824, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43993245028](https://github.com/loom-fun/loom-skills/actions/runs/43993245028/job/133738926272).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633426669](https://github.com/loom-fun/loom-skills/actions/runs/43633426669/job/132564945408). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `203cf33`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 1) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 28 %, decode at 2k 47 %; single-pass ceiling (no acceptance measured on this package) for decode at 32k; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | — | not applicable |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 1, on by default; drafter [Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF) |
| image input | — | not applicable |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 262,144 tokens per request; Radeon AI PRO R9700 up to 94,208 (its memory) |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (51/51) ¹ | ✅ pass (51/51) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | — not applicable | — not applicable |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | — not applicable | — not applicable |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ? not re-run on this package (the last pass was on a previous build, sha256 `c6a4c97`; the nightly gates re-run it) | ❌ fail on a previous build (sha256 `c6a4c97`), not re-run on this package ⁵ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 44088689861](https://github.com/loom-fun/loom-skills/actions/runs/44088689861/job/134057909660), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 43993245028](https://github.com/loom-fun/loom-skills/actions/runs/43993245028/job/133738926272), 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-133738799824, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 44088689861](https://github.com/loom-fun/loom-skills/actions/runs/44088689861/job/134057909660), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ⁴ [DevLab Dispatch run 43993245028](https://github.com/loom-fun/loom-skills/actions/runs/43993245028/job/133738926272), LEVEL=dev, 2026-11-17; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-3-133738799824, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.2.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43711366147](https://github.com/loom-fun/loom-skills/actions/runs/43711366147/job/132803455332), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132803455283, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF) @ `0ca5112`, `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf`
- drafter: [Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF](https://huggingface.co/Anbeeld/Qwen3-Coder-30B-A3B-DFlash-GGUF) @ `313e1f5`, `Qwen3-Coder-30B-A3B-DFlash-Q4_K_M.gguf`
