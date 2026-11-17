---
base_model: unsloth/gemma-4-E2B-it-GGUF
tags:
- loom
- loom-serve
- gguf
- strix-halo
- radeon-r9700
- speculative-decoding
- assist
- vision
- image-text-to-text
---

# gemma-4-E2B-it (Q4_K_M) for AMD Loom

A [Loom](https://github.com/ROCm/hrx-system) package (`.loom` programs and a `model.json` card) for the unmodified GGUF checkpoint [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) (`gemma-4-E2B-it-Q4_K_M.gguf`), for the AMD Ryzen AI Max+ 395 "Strix Halo" and AMD Radeon AI PRO R9700 GPUs, generated with the [loom-skills](https://github.com/loom-fun/loom-skills) workflow. Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).

## Quick start

```bash
pipx install "hrx-loom[hf]==0.1.0"
```

Fetch and serve on the AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-gemma-4-E2B-it-loom/resolve/main/model.json --preset=chat --materialize=copy --output=gemma-4-E2B-it
loom-serve --model=gemma-4-E2B-it/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=16000000000
```

Fetch and serve on the AMD Radeon AI PRO R9700 (gfx1201, 32 GB):

```bash
loom-fetch https://huggingface.co/loom-fun/unsloth-gemma-4-E2B-it-loom/resolve/main/model.json --preset=chat-r9700 --materialize=copy --output=gemma-4-E2B-it
loom-serve --model=gemma-4-E2B-it/model.json '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed
```

The server listens on `127.0.0.1:8080` and answers OpenAI-style `/v1/chat/completions` requests.

On the AMD Radeon AI PRO R9700, the Quick start fetches the `chat-r9700` preset of `model.json`: the default preset with `prefill_capacity` 4,096 for its 32 GB. The programs, weights and tokenizer are the same.

## Performance vs llama.cpp

### Strix Halo (gfx1151)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 108.6 | 149.3 | +37 % | 252.9 | 59 % | 122.0 |
| decode tok/s, 2k context | 113.5 | 151.6 | +34 % | 269.8 | 56 % | 125.9 |
| decode tok/s, 32k context | 72.8 | 103.6 | +42 % | 214.3 | 48 % | 74.6 |
| prefill tok/s, 1k document | 7033.7 | 3930.7 | -44 % | 14886.1 | 26 % | 6416.9 |
| prefill tok/s, 2k document | 7319.3 | 4156.9 | -43 % | 14663.8 | 28 % | 6909.1 |
| prefill tok/s, 8k document | 6920.8 | 3806.8 | -45 % | 13508.6 | 28 % | 6550.9 |
| prefill tok/s, 16k document | 5931.3 | 3349.0 | -44 % | 12224.6 | 27 % | 5557.2 |
| prefill tok/s, 32k document | 4432.1 | 2647.7 | -40 % | 10271.9 | 26 % | 4032.9 |
| 4 streams, aggregate decode tok/s | 247.9 | 397.6 | +60 % | 550.6 | 72 % | 270.4 |
| speculative decoding, drafted tokens accepted | — | 59 % ¹ | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1374`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the mean of 3 rounds (4 streams: median of 3); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): assistant drafter (AtomicChat/gemma-4-E2B-it-assistant-GGUF / gemma-4-E2B-it-assistant.Q8_0.gguf) on both engines; draft depth: Loom 2, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model card:parameter/gemma-4-E2B-it-assistant.Q8_0.gguf -ngld 99 -c 65536 -np 1; 4 streams: -ngl 99 -cram 0 -c 65536 -kvu -np 4`.
- llama.cpp Vulkan server arguments: `1-stream rows: -ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model card:parameter/gemma-4-E2B-it-assistant.Q8_0.gguf -ngld 99 -c 36864 -np 1; 4 streams: -ngl 99 -cram 0 -c 147456 -np 4`.
- Measured on AMD DevLab Dispatch Strix Halo runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-13; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D05), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered); source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300494).
- ¹ Measured 2026-11-13; device AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, AMD Radeon 8060S Graphics, Ubuntu 24.04; hrx-loom `0.1.0` (hrx-system `d01d1c1`); source: [DevLab Dispatch run 43338135937](https://github.com/loom-fun/loom-skills/actions/runs/43338135937).
- Strix Halo performance measured on programs `9341613`; the default path of this package (sha256 `ea0c0e5`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2fd6d8e10b; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- Strix Halo re-measured on programs `9341613` on 2026-11-14: within +-4 % of these values ([DevLab Dispatch run 43641290105](https://github.com/loom-fun/loom-skills/actions/runs/43641290105/job/132589254018)).
- llama.cpp Vulkan: measured 2026-11-13; source: [DevLab Dispatch run 43376548212](https://github.com/loom-fun/loom-skills/actions/runs/43376548212/job/131724300494). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151) at 216 GB/s and 59 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `acd9ac7`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 2) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 36 %, decode at 2k 45 %, decode at 32k 47 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

### Radeon AI PRO R9700 (gfx1201, 32 GB)

| metric | llama.cpp | Loom | margin | roofline | Loom % of roofline | llama.cpp Vulkan |
|---|---|---|---|---|---|---|
| decode tok/s, short prompt | 138.4 | 271.7 | +96 % | 691.0 | 39 % | 234.1 |
| decode tok/s, 2k context | 145.9 | 281.7 | +93 % | 760.1 | 37 % | 236.5 |
| decode tok/s, 32k context | 121.5 | 197.1 | +62 % | 585.5 | 34 % | 187.9 |
| prefill tok/s, 1k document | 16420.5 | 16952.7 | +3 % | 53993.8 | 31 % | 14352.8 |
| prefill tok/s, 2k document | 18832.8 | 18617.5 | -1 % | 53187.3 | 35 % | 15003.3 |
| prefill tok/s, 8k document | 18191.4 | 18535.7 | +2 % | 48997.4 | 38 % | 20037.8 |
| prefill tok/s, 16k document | 14677.6 | 17134.7 | +17 % | 44340.1 | 39 % | 18187.8 |
| prefill tok/s, 32k document | 10257.8 | 14288.8 | +39 % | 37257.3 | 38 % | 14519.2 |
| 4 streams, aggregate decode tok/s | 430.3 | 819.2 | +90 % | 1562.5 | 52 % | 602.7 |
| speculative decoding, drafted tokens accepted | — | 59 % | — | n/a | n/a | n/a |

**Methodology**

- Compared: Loom against llama.cpp ROCm `llamacpp-rocm/b1375`, llama.cpp Vulkan `llamacpp-vulkan/b12211`; the same GGUF, the same DevLab runner and job, the same prompts; Loom served with the active wait. Values are the median of 6 sessions (a session's value is the median of its samples: 3 samples for decode_2k, decode_32k, prefill_8k; one sample for the others) (4 streams: median of 12); Loom is timed by the client, llama.cpp by its server.
- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults plus only the server arguments listed below (offload, context and slots, and on the 1-stream rows the drafting flags that match Loom's drafting). No tuning sweep on either engine.
- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): assistant drafter (AtomicChat/gemma-4-E2B-it-assistant-GGUF / gemma-4-E2B-it-assistant.Q8_0.gguf) on both engines; draft depth: Loom 2, llama.cpp --spec-draft-n-max llama.cpp default (each engine its own). Each engine is loaded once for all these rows.
- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second.
- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within +-3 % (the measured same-runner noise) is a tie.
- llama.cpp ROCm server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model card:parameter/gemma-4-E2B-it-assistant.Q8_0.gguf -ngld 99 -c 65536 -np 1`.
- llama.cpp Vulkan server arguments: `-ngl 99 -cram 0 --spec-type draft-mtp --spec-draft-model card:parameter/gemma-4-E2B-it-assistant.Q8_0.gguf -ngld 99 -c 36864 -np 1`.
- Measured on AMD DevLab Dispatch R9700 runners (`devlab-perf` jobs); runners differ between sessions.
- Measured 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945445, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered); source: [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146973).
- Radeon AI PRO R9700 performance measured on programs `9341613`; the default path of this package (sha256 `ea0c0e5`) is identical after canonicalization (fleet/stage_equiv.py at d2be0384d7 against the measured revision 2fd6d8e10b; storage, prepare and control differ only inside the logits blocks; checked 2026-11-15).
- llama.cpp Vulkan: measured 2026-11-14; source: [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146973). Archive sha256 `9759acd`.
- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the `spec` gate's requests.
- Roofline: the hardware ceiling for this GGUF on AMD Radeon AI PRO R9700S (gfx1201, 32 GB, 2.35 GHz) at 613 GB/s and 214 TFLOP/s, from loom-roofline `roofline.py` (loom-skills `5e18815`); decode rows with speculative decoding: verify passes × (1 + acceptance × depth 2) tokens per pass, the drafter's cost not counted, with the acceptance measured in the row's own session: decode 33 %, decode at 2k 44 %, decode at 32k 43 %; 4 streams run without drafting, so its ceiling is single-pass.
- — not measured; n/a not applicable.

## Features

| feature | status | detail |
|---|---|---|
| API | ✅ | OpenAI-style `/v1/chat/completions` |
| tool calling | ✅ | OpenAI-style `tools` and `tool_calls` |
| reasoning / thinking | ✅ | off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on |
| reasoning effort | — | not applicable |
| speculative decoding | ✅ | assistant drafter, depth 2, on by default; drafter [AtomicChat/gemma-4-E2B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-E2B-it-assistant-GGUF) |
| image input | ✅ | OpenAI-style `image_url` parts; projector `mmproj-F16.gguf` |
| audio input / output | ❌ | not supported by Loom (the upstream model has it) |
| sampling | ✅ | `temperature`, `top_p`, `top_k`, `seed` |
| context size | ✅ | 131,072 tokens per request |
| concurrency | ✅ | 4 concurrent requests |
| max output tokens | ✅ | 4,096 (preset `max_tokens`) |

## Correctness

| gate | description | Strix Halo | Radeon AI PRO R9700 |
|---|---|---|---|
| `kernel_tests` | Unit tests of the generated kernels against reference implementations | ✅ pass (69/69) ¹ | ✅ pass (72/72) ² |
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

- ¹ [DevLab Dispatch run 43641290105](https://github.com/loom-fun/loom-skills/actions/runs/43641290105/job/132589254018), 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ² [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146973), 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945445, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ³ [DevLab Dispatch run 43641290105](https://github.com/loom-fun/loom-skills/actions/runs/43641290105/job/132589254018), LEVEL=dev, 2026-11-14; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S01-D04), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁴ [DevLab Dispatch run 43633487644](https://github.com/loom-fun/loom-skills/actions/runs/43633487644/job/132565146973), LEVEL=dev, 2026-11-14; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-6-132564945445, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
- ⁵ [DevLab Dispatch run 43709383032](https://github.com/loom-fun/loom-skills/actions/runs/43709383032/job/132797451278), LEVEL=dev, 2026-11-15; device AMD Strix Halo (DevLab Dispatch runner X2-LA03-S04-D07), Linux; hrx-loom `0.1.0` (hrx-system `d01d1c1`, recovered).
- ⁶ [DevLab Dispatch run 43712511169](https://github.com/loom-fun/loom-skills/actions/runs/43712511169/job/132806976586), LEVEL=dev, 2026-11-15; device DevLab Dispatch runner ephemeral-devlab-sm-01-02-r9700s-1-132806976552, AMD Radeon AI PRO R9700S (gfx1201), Linux; hrx-loom `0.1.0` (hrx-system commit unknown, recovered).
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

- checkpoint: [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) @ `0314792`, `gemma-4-E2B-it-Q4_K_M.gguf`
- drafter: [AtomicChat/gemma-4-E2B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-E2B-it-assistant-GGUF) @ `c540008`, `gemma-4-E2B-it-assistant.Q8_0.gguf`
- projector: [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) @ `0314792`, `mmproj-F16.gguf`
