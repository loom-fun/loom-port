# gpt-oss overlay (arch `gpt-oss`)

What the generator needs for `gpt-oss` models, first written for `unsloth/gpt-oss-20b-GGUF` (Q4_K_M: the experts stay MXFP4,
attention Q5_0/Q8_0/Q4_K, embedding Q5_0, head Q8_0).

| File | Adds |
|---|---|
| `chat/harmony.loom`, `chat/harmony_rodata.py` | OpenAI's harmony channel format: `chat_begin` renders the whole conversation (system block with the reasoning effort, the developer block with the first system message and the tools as a TypeScript namespace, analysis / final / commentary turns, tool results framed with the last call's name), on `generator/templates/control_channels.loom` (shared with the ATEM kit: `output_next`, `parse_tools`): `@ch_header_state` maps a header to a channel (analysis -> reasoning, final and commentary preambles -> content, a `to=functions.NAME` header -> the call) and `@ch_calls_text` turns the call into hermes text for the generic `@hermes_calls` |
| `generator.patch` | `chat_probe.py`: the harmony model (`harmony_simulate`, `raw_from_chat`, `raw_alternatives`, `derive` and `verify` for harmony templates); `inspect_gguf.py`: `<|call|>` as an end-of-generation id |
| published config | `loom-fun/unsloth-gpt-oss-20b-loom`'s `llm_config.json`, in `corpus/headers/unsloth-gpt-oss-20b-loom/` |
