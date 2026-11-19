# LFM2 MoE hybrid overlay (arch `lfm2moe`, also `lfm2` and `lfm3`)

Dense `lfm2` (LFM2, LFM2.5, LFM2-VL text) is the same layer stack without experts: every FFN is a dense one.

What the generator needs for LFM2/LFM3 models, first written for `LiquidAI/LFM2.5-24B-A2B-GGUF` (Q4_K_M). LFM2.5 mixes
**short-conv layers** (gated causal conv, kernel 3, recurrent state in the runtime's recurrent slots) with GQA attention
(head_dim 64) every few layers, and a **top-4-of-64 MoE** FFN.

| File | What it adds over the generator |
|---|---|
| `gen_sconv.py` | Short-conv layers (in-proj -> B*x gate -> causal conv over the conv state -> C* gate -> out-proj), reusing the recurrent-slot protocol of `gen_gdn.py` (read the fork position's slot, publish the final state; the slot sizing is in the generator's `build.py`) |
| `gen_moe_lfm.py` | Router + top-k (sigmoid scores, normalized; the whole wave picks the top-k: decode +3.9 %), per-expert decode matvecs (`MOE_R` rows per workgroup: 8 won), and a grouped 64x64 WMMA prefill GEMM over tokens bucketed by expert, output tiles fastest (`MOE_N_FASTEST`: prefill +24-30 %) |
| `generator.patch` | `gen_llm.py`: wiring (layer kinds from the GGUF: `shortconv_layers`, attention layers), `GEMM_MIN_TOKENS` (head_dim 64 is in the generator now). `inspect_gguf.py`, `make_kernel_tests.py`: config extraction for `lfm2moe`, kernel tests for the short-conv and MoE chains (13/13) |
