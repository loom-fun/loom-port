---
base_model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- dflash
- vision
- image-text-to-text
- gemma4
---

# NVIDIA-Nemotron-3.5-Bolt-E4B-4GB (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) (`Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom/resolve/main/model.json --preset=chat --materialize=copy --output=nemotron-3.5-bolt-e4b
loom-serve --model=nemotron-3.5-bolt-e4b/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=36000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/nvidia-NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=nemotron-3.5-bolt-e4b
loom-serve --model=nemotron-3.5-bolt-e4b/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `pool_capacity` 131,072 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 54.9 | 97.9 | +78 % | 143.6 | 68 % | 62.3 |
| decode tok/s, 2k context | 51.5 | 82.3 | +60 % | 131.3 | 63 % | 50.5 |
| decode tok/s, 32k context | 41.8 | 63.1 | +51 % | 106.4 | 59 % | 34.4 |
| prefill tok/s, 1k document | 1672.1 | 2478.5 | +48 % | 7146.0 | 35 % | 1409.2 |
| prefill tok/s, 2k document | 1711.0 | 2683.3 | +57 % | 7093.8 | 38 % | 1496.7 |
| prefill tok/s, 8k document | 1641.6 | 2462.1 | +50 % | 6812.0 | 36 % | 1430.2 |
| prefill tok/s, 16k document | 1480.9 | 2299.1 | +55 % | 6469.3 | 36 % | 1291.1 |
| prefill tok/s, 32k document | 1218.7 | 1969.1 | +62 % | 5878.0 | 33 % | 1071.8 |
| 4 streams, aggregate decode tok/s | 163.9 | 219.4 | +34 % | 255.2 | 86 % | 170.7 |
| speculative decoding, drafted tokens accepted | — | 66 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash / Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43400470470](https://github.com/loom-fun/loom-skills/actions/runs/43400470470/job/131801831202).
- ¹ Measured 2026-11-13; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43384055274](https://github.com/loom-fun/loom-skills/actions/runs/43384055274).
- Strix Halo performance measured on programs `5dcc5f0`; the default path of this package (sha256 `87c2b99`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 1af453cac4; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `5dcc5f0` on 2026-11-14: within +-4 % of these values ([DevLab Dispatch run 43640416721](https://github.com/loom-fun/loom-skills/actions/runs/43640416721/job/132586612786)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43400470470](https://github.com/loom-fun/loom-skills/actions/runs/43400470470/job/131801831202). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 37 %, decode at 2k 33 %, decode at 32k 34 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 102.7 | 225.2 | +119 % | 409.2 | 55 % | 143.1 |
| decode tok/s, 2k context | 98.4 | 188.2 | +91 % | 368.7 | 51 % | 133.9 |
| decode tok/s, 32k context | 75.8 | 150.5 | +99 % | 302.0 | 50 % | 106.6 |
| prefill tok/s, 1k document | 4789.0 | 7576.2 | +58 % | 25919.3 | 29 % | 3744.9 |
| prefill tok/s, 2k document | 5158.2 | 8720.1 | +69 % | 25729.9 | 34 % | 4330.8 |
| prefill tok/s, 8k document | 4907.7 | 8521.0 | +74 % | 24707.8 | 34 % | 4399.0 |
| prefill tok/s, 16k document | 4223.5 | 8073.2 | +91 % | 23464.9 | 34 % | 4154.3 |
| prefill tok/s, 32k document | 3263.3 | 6932.0 | +112 % | 21320.1 | 33 % | 3655.5 |
| 4 streams, aggregate decode tok/s | 313.0 | 508.5 | +62 % | 724.3 | 70 % | 374.9 |
| speculative decoding, drafted tokens accepted | — | 63 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 3 sessions (4 streams: median of 6); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): DFlash (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash / Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf) on both engines; draft depth: Loom 3, llama.cpp --spec-draft-n-max 7 (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model card:parameter/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf --spec-draft-n-max 7 -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945464, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980).
- Radeon AI PRO R9700 performance measured on programs `5dcc5f0`; the default path of this package (sha256 `87c2b99`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 1af453cac4; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `5e18815`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 3) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 37 %, decode at 2k 32 %, decode at 32k 34 %; 4 streams run without drafting, so its ceiling is single-pass.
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
| audio input / output | ❌ | not supported by Loom (the upstream model has it) |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 131,072 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (82/82) ¹ | ✅ pass (82/82) ² |
| `golden` | llama.cpp reference recorded on the same GGUF: greedy tokens and top-5 log-probs, short prompts and 1k-32k documents | ✅ pass ³ | ✅ pass ⁴ |
| `compare` | Greedy output vs the llama.cpp reference, token by token; every divergence is a near-tie | ✅ pass ³ | ✅ pass ⁴ |
| `vision` | Image input vs llama.cpp with the same projector: identical prompt tokens, replies equal up to near-ties | ✅ pass ³ | ✅ pass ⁴ |
| `consistency` | Concurrent requests give the same output as the same requests run alone | ✅ pass ³ | ✅ pass ⁴ |
| `spec` | Speculative decoding on gives exactly the output of speculative decoding off | ✅ pass ³ | ✅ pass ⁴ |
| `agent` | Multi-turn tool-calling loop: exact prompt rendering, history reuse, valid tool calls, output vs llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `agent_think_off` | The tool-calling loop with thinking off | ✅ pass ³ | ✅ pass ⁴ |
| `sampling` | temperature, top_k and seed behave as specified; first-token distribution matches llama.cpp | ✅ pass ³ | ✅ pass ⁴ |
| `logits` | Host logits readback (llm.logits on): at T=0 every returned row's argmax is the device's token, the top-k matches llama.cpp, greedy text is unchanged | ❌ fail (llama.cpp top-k differs; embed_probe not fully verified) ⁵ | ❌ fail (llama.cpp top-k differs; embed_probe not fully verified) ⁶ |
| `decision` | Decision answers (choice, score, noul probabilities) vs llama.cpp on the same prompts | — not applicable | — not applicable |

- ¹ [DevLab Dispatch run 43640416721](https://github.com/loom-fun/loom-skills/actions/runs/43640416721/job/132586612786), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945464, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43640416721](https://github.com/loom-fun/loom-skills/actions/runs/43640416721/job/132586612786), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D06), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146980), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-0-132564945464, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43708727219](https://github.com/loom-fun/loom-skills/actions/runs/43708727219/job/132795459714), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43712511169](https://github.com/loom-fun/loom-skills/actions/runs/43712511169/job/132806976715), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-4-132806976715, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) @ `1db54d5`, `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf`
- drafter: [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash) @ `0949a2e`, `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`
- projector: [unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) @ `b738967`, `mmproj-F16.gguf`
