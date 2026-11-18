---
base_model: bartowski/Ornith-1.5-122B-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- speculative-decoding
- dflash
- vision
- image-text-to-text
---

# Ornith-1.5-122B (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) (`Ornith-1.5-122B-Q4_K_M/Ornith-1.5-122B-Q4_K_M-00001-of-00002.gguf`), generated on an AMD Ryzen AI Max+ 395 "Strix Halo" with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.2.0"
loom-fetch huggingface:loom-fun/bartowski-Ornith-1.5-122B-loom:chat --materialize=copy --output=Ornith-1.5-122B
loom-serve --model=Ornith-1.5-122B '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

- `--materialize=copy` puts copies of the fetched package files in the output directory.
- `completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.
- `--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.

On a stock host (8 MiB memlock) start loom-serve as `systemd-run --user --pty --same-dir -p SystemCallFilter=~io_uring_setup -p SystemCallErrorNumber=ENOSYS loom-serve ...` (no root; IREE falls back to its POSIX proactor), or raise `ulimit -l`.

In another terminal, send a request (optional thinking is turned off):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "ornith-ai/Ornith-1.5-122B", "messages": [{"role": "user", "content": "Hello"}], "chat_template_kwargs": {"enable_thinking": false}}'
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

AMD Radeon AI PRO R9700 (gfx1201, 32 GB): this package does not fit its 32 GB (it needs about 82 GB).

## Performance vs llama.cpp

| metric | llama.cpp | Loom | margin vs best llama.cpp | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 10.2 | 27.9 | +174 % | 33.1 | 84 % | 6.0 |
| decode tok/s, 2k context | 10.1 | 25.5 | +152 % | 32.9 | 78 % | 5.8 |
| decode tok/s, 32k context | 9.3 | 19.5 | +110 % | 29.6 | 66 % | 5.8 |
| prefill tok/s, 1k document | 398.5 | 777.8 | +95 % | 3459.7 | 22 % | 289.8 |
| prefill tok/s, 2k document | 420.0 | 890.0 | +112 % | 3420.3 | 26 % | 315.3 |
| prefill tok/s, 8k document | 426.3 | 932.9 | +119 % | 3201.4 | 29 % | 329.0 |
| prefill tok/s, 16k document | 400.4 | 851.5 | +113 % | 2949.6 | 29 % | 309.1 |
| prefill tok/s, 32k document | 355.9 | 756.4 | +113 % | 2548.8 | 30 % | 278.9 |
| 4 streams, aggregate decode tok/s | 47.9 | 53.8 | +12 % | 104.6 | 51 % | 45.6 |
| speculative decoding, drafted tokens accepted | — | 76 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner type, different jobs, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- llama.cpp measured on 2026-11-13 ([DevLab Dispatch run 43392400146](https://github.com/loom-fun/loom-skills/actions/runs/43392400146/job/131775276661)), Loom on 2026-11-17 ([DevLab Dispatch run 44088653570](https://github.com/loom-fun/loom-skills/actions/runs/44088653570/job/134057765599)): same runner type, different jobs (llama.cpp was not re-measured for this package).
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (kaivoss/Ornith-1.5-122B-DFlash2-GGUF / Ornith-1.5-122B-DFlash2-Q4_K_M.gguf) on both engines; draft depth: Loom 1, llama.cpp --spec-draft-n-max 15 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:kaivoss/Ornith-1.5-122B-DFlash2-GGUF/Ornith-1.5-122B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model hf:kaivoss/Ornith-1.5-122B-DFlash2-GGUF/Ornith-1.5-122B-DFlash2-Q4_K_M.gguf --spec-draft-n-max 15 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Not supported / not measured: Loom: MTP head present but not yet supported by Loom (q4_0 NextN experts).
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured tokens/s for each row on this GPU. With only one valid backend, that backend is used; with neither, the margin is not measured. Raw backend values and their measurement sources are retained below and in the table.
- Measured 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered); source: [DevLab Dispatch run 44088653570](https://github.com/loom-fun/loom-skills/actions/runs/44088653570/job/134057765599).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43392400146](https://github.com/loom-fun/loom-skills/actions/runs/43392400146/job/131775276661). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `a1745dc`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 1) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 59 %, decode at 2k 59 %, decode at 32k 53 %; 4 streams run without drafting, so its ceiling is single-pass; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed).
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | DFlash, depth 1, on by default; drafter [kaivoss/Ornith-1.5-122B-DFlash2-GGUF](https://huggingface.co/kaivoss/Ornith-1.5-122B-DFlash2-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-Ornith-1.5-122B-f16.gguf` |
| audio input / output | — | not applicable |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 108,544 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | result |
|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ❌ fail (67/68; failed: moe_gemm_12) ¹ |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ² |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ² |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ² |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ² |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ² |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ² |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ² |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ² |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ fail on a previous build (sha256 `f274301`), not re-run on this package ³ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable |

- ¹ [DevLab Dispatch run 44088653570](https://github.com/loom-fun/loom-skills/actions/runs/44088653570/job/134057765599), 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ² [DevLab Dispatch run 44088653570](https://github.com/loom-fun/loom-skills/actions/runs/44088653570/job/134057765599), LEVEL=dev, 2026-11-17; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D06), Linux; hrx-loom `0.2.0` (hrx-system `0cd370f`, recovered).
- ³ [DevLab Dispatch run 43706098134](https://github.com/loom-fun/loom-skills/actions/runs/43706098134/job/132787428090), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S03-D01), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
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

- checkpoint: [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) @ `a8bc08f`, `Ornith-1.5-122B-Q4_K_M/Ornith-1.5-122B-Q4_K_M-00001-of-00002.gguf`
- drafter: [kaivoss/Ornith-1.5-122B-DFlash2-GGUF](https://huggingface.co/kaivoss/Ornith-1.5-122B-DFlash2-GGUF) @ `d8a9bcb`, `Ornith-1.5-122B-DFlash2-Q4_K_M.gguf`
- projector: [bartowski/Ornith-1.5-122B-GGUF](https://huggingface.co/bartowski/Ornith-1.5-122B-GGUF) @ `a8bc08f`, `mmproj-Ornith-1.5-122B-f16.gguf`
