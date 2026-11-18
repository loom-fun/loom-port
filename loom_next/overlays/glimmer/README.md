# Muse-Glimmer overlay (arch `muse-glimmer`)

What the generator needs for `muse-glimmer` models, first written for `unsloth/Muse-Glimmer-30B-GGUF` (UD-Q5_K_M, 30B
dense; full gates PASS, agent loop 7/7). The kernels need no changes: `norm` (interleaved) RoPE,
weightless embedding norm, NoPE on global layers (i % 4 == 3) and SWA elsewhere, and the logit softcap
in the sampling logits are generator features driven by the config.

| File | Adds |
|---|---|
| `chat/atem.loom`, `chat/atem_rodata.py` | the ATEM channel format (`<|start|>assistant to=self<|message|>...` reasoning, `to=user` answers, tool headers `to=functions.NAME`) on `generator/templates/control_channels.loom` (shared with harmony: `output_next`, `parse_tools`, helpers; the kit's `@ch_header_state` maps a header to a state and its calls become XML for the generic parser; a zero-length span must not change state). `build.py` splices `chat/<call_format>.loom` over the generic chat functions |
| `chat/atem.json` | the chat block (`derive()` can't model the ATEM format): `inspect_gguf.py` takes it for `muse-glimmer` and verifies it against the template |
| `generator.patch` | `chat_probe.py`: the ATEM model (`simulate()` verified against the Jinja template, `raw_from_chat()` / `raw_alternatives()` for the benchmark); `inspect_gguf.py`: loads `chat/atem.json`; `make_kernel_tests.py`: mixed-format matvec tests |
| published config | [loom-fun/ggml-org-Muse-Glimmer-30B-loom](https://huggingface.co/loom-fun/ggml-org-Muse-Glimmer-30B-loom) (Q4_K_M), in `corpus/headers/ggml-org-Muse-Glimmer-30B-loom/`; its rows-fastest GEMM tiles are a choice in `choices/model/ggml-org-Muse-Glimmer-30B-loom/` |

Its `make_kernel_tests.py` reads the kernels to test from `KTEST_LLM` (default `pkg/program/llm.loom`):
for a variant package, set it and the same env switches (`MV_WG4=...`) the variant was built with, or
the cases silently test the old build (9 of 14 ran in a trial).

The model sometimes writes `<|eom|>` before the `to=user` header: `chat_probe.raw_alternatives()` lists
both raw texts and `agent_golden.py` compares the closer one. The sampling gate's seed-variety check is
skipped when the prompt is near-deterministic for the model (it is for this one).

Cost note: llama.cpp decodes this model at ~9 tok/s, so the gates are slow (the golden alone took 22 min
before the golden set was halved).
