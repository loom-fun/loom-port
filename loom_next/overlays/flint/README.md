# flint overlay (arch `flint`)

What the generator needs for `flint` models, first written for `unsloth/flint-GGUF` (UD-Q5_K_XL, 40B MoE; full gates PASS,
agent loop 6/6). Built on the `lfm2moe` overlay's MoE.

| File | Adds |
|---|---|
| (generator) `gen_moe.py` | written for this port, now the generator's MoE: 256-expert top-6 router (bf16 router weights), shared experts, expert decode matvecs, grouped WMMA prefill GEMM. **The routing keeps the top-k weights in registers**: writing them to global memory and reading them back after a barrier made prefill nondeterministic (neighbouring tokens' workgroups share cache lines) |
| `generator.patch` | `inspect_gguf.py`: `flint` as a known architecture, NoPE layers from the GGUF's RoPE pattern, end-of-generation ids (from the GGUF, else the user/observation/developer turn openers) and the stop markers after an answer and after tool calls, the EOS terminal. `make_kernel_tests.py`: the stop-token restore. (Written for this port, now in the generator: attention sinks, a learned per-head logit added to the softmax denominator, in decode split-K, the listed fallback and flash2, with their kernel tests incl. flash2 with sinks on a span continuing stored KV.) |
| published config | the published package's `llm_config.json` ([loom-fun/ggml-org-Flint-loom](https://huggingface.co/loom-fun/ggml-org-Flint-loom), in `corpus/headers/ggml-org-Flint-loom/`) |
