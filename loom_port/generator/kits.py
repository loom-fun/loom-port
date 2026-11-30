"""The architecture groups ("kits") the generator has its own code for: the generators gate it on KIT == "<kit>", with
KIT = of(cfg["arch"]). Every model of an architecture listed here takes that code; any other architecture takes none.

  flint      flint: NoPE layers from the GGUF's RoPE pattern, end-of-generation ids, the turn-opener stops
  gpt-oss    gpt-oss: the harmony chat format (chat/harmony.loom)
  glimmer    muse-glimmer: the atem chat format (chat/atem.loom)
  lfm2moe    lfm2, lfm2moe, lfm3: short-conv layers (gen_sconv.py), the LFM MoE (gen_moe_lfm.py)
  gemma4     gemma4: per-layer embeddings, shared KV, head_dim 512 global attention (chat/gemma4.loom)
  inkling2   inkling2, inkling2_loop: depth-attention residuals, looped core, short convs, relative-bias attention (gen_inkling2.py)

The catalog architectures (hand-written programs, not generated) are in ../catalogs/<arch>/ (catalog.py).
Standard library only.
"""
KIT_OF = {"flint": "flint", "gemma4": "gemma4", "muse-glimmer": "glimmer", "gpt-oss": "gpt-oss", "lfm2moe": "lfm2moe",
          "lfm2": "lfm2moe", "lfm3": "lfm2moe", "inkling2": "inkling2", "inkling2_loop": "inkling2"}

# What a kit's kernels decode beyond formats.DECODES and lack of it, by architecture (pick_gguf.py ranks files with it).
FORMATS = {
    "gemma4": {
        "decodes": ["BF16"],
        "lacks": ["IQ4_NL"],
        "hint": "the plain Q4_K_M at nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB:Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf uses only "
                "formats this example decodes",
        # the per-layer-embedding projection is BF16 in Q4_K_M files and the kit decodes it (gen_llm.py, gen_gemm.py);
        # unsloth's UD-Q4_K_XL stores the per-layer embeddings as IQ4_NL, which the kit's PLE kernel does not decode
    },
}


def of(arch):
    return KIT_OF.get(arch)
