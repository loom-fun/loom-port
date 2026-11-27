"""Reads a GGUF and writes the LLM_CONFIG json that gen_llm.py, build.py and
the benchmark scripts consume. The "chat" block is derived from the embedded
chat template by chat_probe.py and verified against it (the printed OK/FAIL
lines); a FAIL or a probe error means fill or fix it by hand. Architecture quirks (sliding layers, NoPE layers, output gate, post norms,
embedding scale) must be checked against llama.cpp's src/models/<arch>.cpp.

usage: python inspect_gguf.py MODEL.gguf OUT.json
"""
import json
import os
import sys

import jinja2

import catalog  # noqa: E402
import chat_probe  # noqa: E402
import formats  # noqa: E402
import gguf_file  # noqa: E402
import kits  # noqa: E402

# Architectures whose RoPE type and layout the generator was checked against (llama.cpp src/models/<arch>.cpp).
KNOWN_ARCHS = {"llama", "mistral", "granite", "qwen2", "qwen3", "qwen35", "qwen3next", "gemma3", "gemma4", "phi3", "qwen3moe",
               "qwen35moe", "gpt-oss", "spark2_5", "mellum", "laguna", "qwen2vl", "qwen3vl", "qwen3vlmoe", "muse-glimmer", "mistral3",
               "flint", "lfm2", "lfm2moe", "lfm3", "inkling2", "inkling2_loop", "glm4", "gemma2", "smollm3", "granitemoe", "nemotron_h", "nemotron_h_moe",
               "deepseek2"}

path, out = sys.argv[1], sys.argv[2]
r = gguf_file.read(path)
# A split GGUF (NAME-00001-of-0000N.gguf): metadata in the first part, tensors in every part
_parts = formats.split_parts(path)
_missing = [p for p in _parts if not os.path.exists(p)]
if _missing:
    sys.exit(f"split GGUF: missing parts next to {path}: {[os.path.basename(p) for p in _missing]}")
ALL_TENSORS = list(r.tensors) + [t for p in _parts[1:] for t in gguf_file.read(p).tensors]
field = r.get


arch = field("general.architecture")
KIT = kits.of(arch)
# An architecture with a catalog package (catalogs/qwen4exp) serves hand-written programs: the generator's kernel coverage
# warnings (architecture, head_dim, formats) don't apply to it.
CATALOG = catalog.find(arch) is not None
A = lambda k, d=None: field(f"{arch}.{k}", d)
tensors = {}
for t in ALL_TENSORS:
    tensors[t.name] = {"type": t.tensor_type.name.lower(), "shape": [int(x) for x in t.shape]}
H = A("embedding_length")
heads = A("attention.head_count")
# Query heads per layer (laguna: 48 on full-attention layers, 64 on sliding ones): cfg["heads"] is the widest (buffer
# sizes) and cfg["layer_heads"] lists each layer's (gen_llm.py generates the attention kernels per head count).
layer_heads = heads if isinstance(heads, list) and len(set(heads)) > 1 else None
heads = max(heads) if isinstance(heads, list) else heads
kv = A("attention.head_count_kv")
if kv is None:   # optional in GGUF: llama.cpp then uses one KV head per query head
    kv = heads
head_dim = A("attention.key_length") or H // heads
# GGUFs converted before llama.cpp knew Mistral Nemo (unsloth's 2407, July 2024) have no key_length although
# head_dim (128) is not H / heads (160), and a rope.dimension_count of 160; llama.cpp refuses them ("attn_q has wrong
# shape"). The Q and K projections' widths give the head_dim.
_q, _k = tensors.get("blk.0.attn_q.weight"), tensors.get("blk.0.attn_k.weight")
_HEAD_DIM_FROM_SHAPES = (not A("attention.key_length") and _q and _k and isinstance(kv, int) and _q["shape"][1] % heads == 0
                         and _q["shape"][1] != heads * head_dim and _k["shape"][1] == kv * (_q["shape"][1] // heads))
if _HEAD_DIM_FROM_SHAPES:
    print(f"head_dim {_q['shape'][1] // heads} from attn_q / attn_k (the GGUF has no attention.key_length; H / heads is {head_dim})")
    head_dim = _q["shape"][1] // heads
BLOCKS = A("block_count")
# Multi-token-prediction (NextN/MTP) blocks follow the trunk: blk.L.. carry nextn.* tensors.
# They are not trunk layers; cfg["mtp"] lists them for the speculative-decoding drafter.
_nextn = sorted({int(t.name.split(".")[1]) for t in ALL_TENSORS if ".nextn." in t.name})
L = BLOCKS - len(_nextn) if _nextn and _nextn[0] == BLOCKS - len(_nextn) else BLOCKS
# A quantizer can drop the NextN blocks and keep nextn_predict_layers in the metadata: block_count still counts them,
# but the last blocks have no tensors at all, so they aren't trunk layers either (and there is no MTP drafter).
_np = A("nextn_predict_layers") or 0
_blocks = {int(t.name.split(".")[1]) for t in ALL_TENSORS if t.name.startswith("blk.")}
if not _nextn and _np and not _blocks & set(range(BLOCKS - _np, BLOCKS)):
    L = BLOCKS - _np
    print(f"NextN: {_np} block(s) counted in block_count but absent from the file: a {L}-layer trunk, no MTP")
# inkling2 counts layer visits in block_count (the looped core unrolled). inkling2_loop (upstream inkling2-loop.cpp)
# counts the physical blocks and runs the core [loop.start, loop.end) loop.count times: L is unrolled here, so every
# per-layer list below is per visit as for inkling2.
if KIT == "inkling2" and arch == "inkling2_loop":
    from gen_inkling2 import loop_layer
    _loop = {"loops": A("loop.count", 1), "core_start": A("loop.start", 0), "core_end": A("loop.end", 0)}
    L = BLOCKS + (_loop["loops"] - 1) * (_loop["core_end"] - _loop["core_start"])
    if A("loop.varying", False):
        print("WARNING: unsupported inkling2_loop variant: a varying loop count (loop.varying); the kit unrolls a fixed "
              "number of passes (agent port)")
elif KIT == "inkling2":
    _loop = {"loops": A("num_loops", 1), "core_start": A("loop.core_start", 0), "core_end": A("loop.core_end", 0)}
vocab = tensors["token_embd.weight"]["shape"][1]
template = field("tokenizer.chat_template", "") or ""
if not chat_probe.reads_messages(template) and os.path.exists("base_chat_template.jinja"):
    # port's fallback (hf.base_chat_template): the GGUF's template is not a Jinja chat template, its base model's is
    with open("base_chat_template.jinja", encoding="utf-8") as _f:
        template = _f.read()
    print("chat note: the GGUF's chat template is not a Jinja chat template: base_chat_template.jinja (the base model's)")
eos = field("tokenizer.ggml.eos_token_id")
tokens = field("tokenizer.ggml.tokens") or []
eos_text = tokens[eos] if eos is not None and eos < len(tokens) else ""   # templates print it as eos_token
im_end = tokens.index("<|im_end|>") if "<|im_end|>" in tokens else None
endoftext = tokens.index("<|endoftext|>") if "<|endoftext|>" in tokens else None
# Llama 3: llama.cpp also ends generation at <|eom_id|> (ipython turns) and <|end_of_text|> (end-of-generation tokens)
llama3_eog = [tokens.index(t) for t in ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>") if t in tokens]

cfg = {
    "name": field("general.name", arch),
    "arch": arch,
    "gguf": path,
    "hidden": H, "layers": L, "heads": heads, "kv_heads": kv if isinstance(kv, int) else max(kv),
    "head_dim": head_dim, "ffn": A("feed_forward_length"), "vocab": vocab,
    "context_length": A("context_length"),
    "rms_eps": A("attention.layer_norm_rms_epsilon", 1e-6),
    "rope_theta": A("rope.freq_base", 10000.0),
    # neox: rotary pairs (d, d + head_dim/2) -- qwen2/qwen3/gemma/...; norm: (2d, 2d+1) -- llama
    # muse-glimmer: llama4-style interleaved rope
    # glm4: norm, or (M)RoPE's neox pairs when the GGUF has rope sections (GLM-4.xV)
    "rope_type": "norm" if arch in ("llama", "mistral", "mistral3", "granite", "granitemoe", "smollm3", "muse-glimmer", "deepseek2")
                 or (arch == "glm4" and not A("rope.dimension_sections")) else "neox",
    "qk_norm": any(k.endswith(".attn_q_norm.weight") for k in tensors),
    "attn_gate": "blk.0.attn_gate.weight" in tensors,
    "post_norms": "blk.0.post_attention_norm.weight" in tensors,
    "embed_norm": False,
    "embed_scale": None,
    # phi3: llama.cpp disables the sliding window the GGUF declares (n_swa = 0, every layer full attention)
    "sliding_window": 0 if arch == "phi3" else A("attention.sliding_window") or 0,
    "sliding_layers": [],
    "nope_layers": [],
    "tied_embeddings": "output.weight" not in tensors,
    "eos_id": eos,
    # head_select stops on any of these; keep <|endoftext|> for ChatML models.
    # (and the GGUF's end-of-turn token, e.g. <|eot|> of llama4-style templates)
    "extra_eos_ids": sorted({i for i in (im_end, endoftext, field("tokenizer.ggml.eot_token_id"), *llama3_eog) if i is not None and i != eos}),
    "bos_id": field("tokenizer.ggml.bos_token_id") if field("tokenizer.ggml.add_bos_token", False) else None,
    "chat": None,
    "tensors": tensors,
}
if layer_heads:
    cfg["layer_heads"] = layer_heads[:L]
    print(f"query heads per layer: {sorted(set(layer_heads))}")
if arch not in KNOWN_ARCHS and not CATALOG:
    print(f"WARNING: arch {arch!r} is unknown to the generator: rope_type '{cfg['rope_type']}' is a guess (neox pairs d/d+D/2, "
          "norm pairs 2d/2d+1; llama4-style models are norm). Check llama.cpp's src/models/<arch>.cpp (LLAMA_ROPE_TYPE_*) "
          "before trusting a golden FAIL or PASS")
for _g in sorted(g for g in {h // max(cfg["kv_heads"], 1) for h in (layer_heads or [heads])} if g & (g - 1)):
    print(f"NOTE: {_g} query heads per KV head (not a power of two): flash prefill stages K/V for the power of two "
          "below it and the extra waves skip staging (gen_flash2.py); check the long goldens")
# Sliding-window layers from the GGUF's per-layer pattern (gemma/flint/muse-glimmer style).
# {arch: (n, dense_first)}: the period llama.cpp's llama_hparams::set_swa_pattern(n, dense_first) hard-codes for the
# architecture when the GGUF has none; full attention on layers i % n == n - 1 (dense_first: i % n == 0).
SWA_PERIOD = {"gemma3": (6, False), "gemma2": (2, False), "gpt-oss": (2, False), "mellum": (4, False), "laguna": (4, True)}
pat = A("attention.sliding_window_pattern")
if KIT == "inkling2" and isinstance(pat, list) and len(pat) == BLOCKS < L:
    pat = [pat[loop_layer(_loop, il)] for il in range(L)]
if cfg["sliding_window"] and isinstance(pat, list) and len(pat) in (L, BLOCKS):
    pat = pat[:L]
    cfg["sliding_layers"] = [i for i, sl in enumerate(pat) if sl]
elif cfg["sliding_window"] and isinstance(pat, int) and pat > 1:
    # a period instead of a list (llama.cpp set_swa_pattern(n)): every n-th layer is full attention
    cfg["sliding_layers"] = [i for i in range(L) if i % pat < pat - 1]
elif cfg["sliding_window"] and arch in SWA_PERIOD:
    _n, _dense_first = SWA_PERIOD[arch]
    cfg["sliding_layers"] = [i for i in range(L) if (i % _n != 0 if _dense_first else i % _n < _n - 1)]
elif cfg["sliding_window"]:
    print(f"WARNING: sliding_window {cfg['sliding_window']} but no per-layer pattern in the GGUF: fill "
          "sliding_layers (and nope_layers) by hand from llama.cpp's src/models/<arch>.cpp or llama_trace.py")
# muse-glimmer (glimmer kit): a weightless RMS norm on the token embeddings, and the full-attention
# layers (every 4th, from the sliding pattern) use no rope.
# SmolLM3 (src/models/smollm3.cpp): every 4th layer (il + 1) % 4 == 0 rotates nothing.
if arch == "smollm3":
    cfg["nope_layers"] = [i for i in range(L) if (i + 1) % 4 == 0]
if arch == "muse-glimmer" and cfg["sliding_layers"]:
    cfg["embed_norm"] = True
    cfg["logit_scale"], cfg["logit_softcap"] = A("logit_scale"), A("final_logit_softcapping")
    cfg["nope_layers"] = [i for i in range(L) if i not in cfg["sliding_layers"]]
# Partial rotary embedding (e.g. qwen35: 64 of 256 dims).
rope_dims = A("rope.dimension_count")
if _HEAD_DIM_FROM_SHAPES and rope_dims == H // heads:
    rope_dims = head_dim
if rope_dims and rope_dims != head_dim:
    cfg["rope_dims"] = rope_dims
# Multimodal RoPE: the rotary pairs split into (time, height, width, -) position sections. llama.cpp's
# LLAMA_ROPE_TYPE_MROPE (qwen2vl) gives each section a contiguous run of pairs; IMROPE (qwen3vl, qwen35) interleaves them.
_sections, _order = A("rope.dimension_sections"), A("rope.section_order")
if _sections and _order is not None:
    print(f"NOTE: multimodal RoPE section order {_order!r} is not implemented: plain RoPE, which is exact for text (every "
          "section carries the same position) but not for image tokens")
elif _sections:
    cfg["mrope"] = {"sections": [int(s) for s in _sections[:4]], "interleaved": arch not in ("qwen2vl", "glm4")}
# Llama-3-style RoPE frequency factors (rope_freqs.weight, one per rotary pair: llama.cpp divides that pair's
# frequency by it; Llama 3.1/3.2: 1 for high frequencies, up to 32 for low ones). Gemma 4's 1e30 cut is its kit's.
if arch != "gemma4":
    freqs = next((t.data for t in r.tensors if t.name == "rope_freqs.weight"), None)
    if freqs is not None and any(float(f) != 1.0 for f in freqs):
        cfg["rope_freq_factors"] = [float(f) for f in freqs]
# Phi-3 LongRoPE (llama.cpp get_rope_factors): rope_factors_long when the sequence context exceeds the original one,
# else rope_factors_short (the package's context is the model's: long for the 128k models); without YaRN, cos / sin of
# the rotated dims times rope.scaling.attn_factor (gen_llm ROPE_ATTN).
_orig = A("rope.scaling.original_context_length")
_lr = {k: next((t.data for t in ALL_TENSORS if t.name == f"rope_factors_{k}.weight"), None) for k in ("long", "short")}
if _lr["long"] is not None and _lr["short"] is not None:
    _use = "long" if _orig and (cfg["context_length"] or 0) > _orig else "short"
    cfg["rope_freq_factors"] = [float(f) for f in _lr[_use]]
    print(f"LongRoPE: rope_factors_{_use} (context {cfg['context_length']}, original {_orig})")
if A("rope.scaling.attn_factor") and A("rope.scaling.type") != "yarn" and float(A("rope.scaling.attn_factor")) != 1.0:
    cfg["rope_attn_factor"] = float(A("rope.scaling.attn_factor"))
# YaRN RoPE scaling (gen_llm.py yarn_constants; llama.cpp applies it whenever the GGUF says yarn: ext_factor 1, and
# the attention factor that leaves mscale = 1 + 0.1 ln(factor) unless rope.scaling.yarn_log_multiplier is set).
if A("rope.scaling.type") == "yarn" and (A("rope.scaling.factor") or 1.0) > 1.0:
    import math
    _f, _lm = float(A("rope.scaling.factor")), float(A("rope.scaling.yarn_log_multiplier", 0.0) or 0.0)
    _ms = lambda m: 1.0 if _f <= 1.0 else 0.1 * m * math.log(_f) + 1.0
    # deepseek2 (llama.cpp TAG_DEEPSEEK2_YARN_LOG_MUL_FIX): the GGUF's multiplier is 0.1 mscale_all_dim, and mscale is
    # mscale_all_dim too unless that is 1 (DeepSeek-V2-Lite: the ratio is 1, so the rotation is unscaled)
    _num, _den = (_lm / 0.1 if _lm / 0.1 != 1.0 else 1.0, _lm / 0.1) if arch == "deepseek2" and _lm else (1.0, _lm)
    _af = (_ms(_num) / _ms(_den) if _lm else _ms(1.0)) / (1.0 + 0.1 * math.log(_f)) * float(A("rope.scaling.attn_factor", 1.0) or 1.0)
    cfg["rope_scaling"] = {"type": "yarn", "factor": _f, "orig_ctx": A("rope.scaling.original_context_length"),
                           "beta_fast": float(A("rope.scaling.yarn_beta_fast", 32.0) or 32.0),
                           "beta_slow": float(A("rope.scaling.yarn_beta_slow", 1.0) or 1.0), "attn_factor": _af}
    # architectures whose sliding layers rotate without it (llama.cpp src/models/<arch>.cpp get_rope_params: ext_factor 0
    # and attn_factor 1 there): gen_llm.py's g_qk_rope_store_swa
    if arch in ("mellum",) and cfg["sliding_layers"]:
        cfg["rope_scaling_swa"] = "none"
    print("rope scaling:", cfg["rope_scaling"], "(global layers only)" if cfg.get("rope_scaling_swa") else "")
# Multi-head latent attention (llama.cpp src/models/deepseek2.cpp, the path without the absorption optimization: an
# unsplit attn_kv_b) served as multi-head attention with heads padded to gen_mla.mla_head_dim (gen_mla.py). The scores
# are scaled by mscale^2 / sqrt(NOPE + R) (mscale: YaRN's attention factor times 1 + 0.1 mscale_all_dim ln(factor)); the
# attention kernels' 1/sqrt(head_dim) is corrected by q_scale.
if "blk.0.attn_kv_a_mqa.weight" in tensors:
    import math
    from gen_mla import mla_head_dim
    _r, _v = rope_dims or 0, A("attention.value_length") or head_dim
    _nope = head_dim - _r
    _D = mla_head_dim(_nope, _r, _v)
    if "blk.0.attn_kv_b.weight" not in tensors or "blk.0.attn_q_a.weight" in tensors:
        print("WARNING: unsupported MLA layout: " + ("split attn_k_b / attn_v_b (the absorbed form attends over the "
              f"{A('attention.kv_lora_rank')} + {_r} latent)" if "blk.0.attn_kv_b.weight" not in tensors else
              "a low-rank query (attn_q_a / attn_q_b)") + ": gen_mla.py takes attn_q and an unsplit attn_kv_b (agent port)")
    elif _D is None:
        print(f"WARNING: unsupported MLA geometry: no padded head width for k {_nope} + {_r}, v {_v} (agent port)")
    else:
        cfg["mla"] = {"kv_lora": A("attention.kv_lora_rank"), "rope": _r, "nope": _nope, "v": _v}
        cfg["head_dim"], cfg["kv_heads"] = _D, heads
        _y = cfg.get("rope_scaling")
        _m = (_y["attn_factor"] * (1.0 + 0.1 * math.log(_y["factor"]))
              * (1.0 + float(A("rope.scaling.yarn_log_multiplier", 0.0) or 0.0) * math.log(_y["factor"]))) if _y else 1.0
        cfg["q_scale"] = _m * _m * math.sqrt(_D / (_nope + _r))
        print(f"MLA: kv_lora {cfg['mla']['kv_lora']}, k {_nope} + {_r} (RoPE), v {_v}: {heads} heads of {_D} "
              f"(q_scale {cfg['q_scale']:.6g})")
# Linear RoPE scaling (llama.cpp rope_freq_scale = 1 / rope.scaling.factor: positions times it) is every pair's
# frequency divided by the factor: rope_freq_factors, which gen_llm applies on the global layers only. llama.cpp's
# sliding layers rotate unscaled (rope_freq_scale_train_swa 1) unless the arch scales them too; only gemma3 is modeled.
if (A("rope.scaling.type") or "none") == "linear" and float(A("rope.scaling.factor") or 1.0) != 1.0:
    _f = float(A("rope.scaling.factor"))
    if cfg.get("rope_freq_factors"):
        print(f"WARNING: linear RoPE scaling x{_f} with rope_freqs factors: not modeled (agent port)")
    elif cfg["sliding_layers"] and arch != "gemma3":
        print(f"WARNING: linear RoPE scaling x{_f} with sliding layers: gen_llm scales only the global layers (agent port)")
    else:
        cfg["rope_freq_factors"] = [_f] * ((rope_dims or head_dim) // 2)
        print(f"rope scaling: linear x{_f}" + (" (global layers only)" if cfg["sliding_layers"] else ""))
# The FFN's pre-norm stored as post_attention_norm (gpt-oss: attn_post_norm normalizes ffn_inp; no ffn_norm and no
# Gemma-style post_ffw_norm): it is the FFN norm, not a post-attention norm.
if ("blk.0.ffn_norm.weight" not in tensors and "blk.0.post_attention_norm.weight" in tensors
        and "blk.0.post_ffw_norm.weight" not in tensors and not A("ssm.inner_size")):
    cfg["post_norms"] = False
    cfg["ffn_norm_tensor"] = "post_attention_norm"
# Gemma 3n/4 geometry (gen_llm.py's KIT == "gemma4" keys), from this GGUF: a reference package of another size
# (find_reference.py apply fills keys inspect leaves out) has other KV-sharing, per-layer-embedding and rope values.
if arch == "gemma4":
    import math
    shared = A("attention.shared_kv_layers", 0) or 0
    freqs = next((t.data for t in ALL_TENSORS if t.name == "rope_freqs.weight"), None)
    ple_dim = A("embedding_length_per_layer_input", 0) or 0
    cfg.update({
        "head_dim_swa": A("attention.key_length_swa"), "rope_theta_swa": A("rope.freq_base_swa"),
        "rope_dims": rope_dims or head_dim, "rope_dims_swa": A("rope.dimension_count_swa"),
        # global layers: only the rotary pairs whose rope_freqs factor is finite rotate (the rest are 1e30)
        "rope_freq_cut": int((freqs < 1e29).sum()) if freqs is not None else None,
        "kv_shared_from": L - shared if shared else None,
        "post_norm_eps": cfg["rms_eps"], "ffn_act": "gelu", "v_norm": True, "attn_scale": 1.0,
        "final_softcap": A("final_logit_softcapping"),
        "ple": {"dim": ple_dim, "embd_scale": math.sqrt(ple_dim), "proj_scale": 1 / math.sqrt(H),
                "combine_scale": 1 / math.sqrt(2)} if ple_dim and "per_layer_token_embd.weight" in tensors else None,
        "layer_output_scale": "blk.0.layer_output_scale.weight" in tensors,
        # token embeddings are scaled by sqrt(hidden) (llama.cpp gemma4: inpL * sqrt(n_embd))
        "embed_scale": math.sqrt(H),
        # full-attention layers (the rest slide); KV planes only for layers that own their KV
        "global_layers": [i for i in range(L) if i not in cfg["sliding_layers"]],
        "kv_layers": L - shared,
        # generation ends at <eos>, at the turn close, and where a tool result would follow a call
        "extra_eos_ids": [tokens.index(s) for s in ("<eos>", "<turn|>", "<|tool_response>") if s in tokens],
    })
    # KV heads per layer kind (gemma4-example's attention): one count for the sliding layers (kv_heads) and one for the
    # global layers (kv_heads_global, only when it differs: 12B/26B/31B give them fewer). A KV-owning layer without
    # attn_v (the same models' global layers) uses V = K, the raw K projection (llama.cpp gemma4.cpp: Vcur = Kcur).
    _kvl = kv if isinstance(kv, list) else [kv] * L
    _kinds = [sorted({_kvl[i] for i in range(L) if (i in cfg["global_layers"]) == g}) for g in (False, True)]
    _v_is_k = [i for i in range(min(L, cfg["kv_shared_from"] or L)) if f"blk.{i}.attn_v.weight" not in tensors]
    if any(len(s) > 1 for s in _kinds):
        print(f"WARNING: unsupported layout: per-layer KV heads {_kvl} vary within a layer kind (sliding {_kinds[0]}, "
              f"global {_kinds[1]}): gemma4-example's attention takes one KV-head count per kind; extend gen_llm.py (agent port)")
    else:
        cfg["kv_heads"] = (_kinds[0] or _kinds[1])[0]
        if _kinds[1] and _kinds[1][0] != cfg["kv_heads"]:
            cfg["kv_heads_global"] = _kinds[1][0]
        if cfg.get("kv_heads_global") or _v_is_k:
            print(f"gemma4 attention: {cfg['kv_heads']} KV heads on sliding layers, {cfg.get('kv_heads_global', cfg['kv_heads'])}"
                  f" on global layers{f'; V = K (no attn_v) on layers {_v_is_k}' if _v_is_k else ''}")
# Sliding layers with their own RoPE at the same head_dim (spark2_5: freq_base_swa 1e4 + full rotary dims on the sliding
# layers, 5e6 + 64 of 256 dims on the global ones; llama.cpp defaults each to the global value when the key is absent).
if arch != "gemma4" and cfg["sliding_layers"] and (A("rope.freq_base_swa") or A("rope.dimension_count_swa")):
    cfg["rope_theta_swa"] = A("rope.freq_base_swa") or cfg["rope_theta"]
    cfg["rope_dims_swa"] = A("rope.dimension_count_swa") or rope_dims or head_dim
# FFN activations llama.cpp hard-codes per architecture (build_ffn's LLM_FFN_GELU: GEGLU, gelu-tanh; nemotron_h's
# LLM_FFN_RELU_SQR: up-only, relu(x)^2); default SwiGLU.
FFN_ACT = {"spark2_5": "gelu", "gemma3": "gelu", "gemma2": "gelu", "nemotron_h": "relu2", "nemotron_h_moe": "relu2"}
if arch in FFN_ACT:
    cfg["ffn_act"] = FFN_ACT[arch]
# Gemma 3 (llama.cpp src/models/gemma3.cpp; RMS norms, QK norm and the sandwich post-norms are the generator's): token
# embeddings times sqrt(hidden); sliding layers rotate with rope_freq_base_train_swa (10000 unless the GGUF has
# freq_base_swa), global ones with freq_base; an optional final logit softcap; generation also ends at <end_of_turn>.
# Gemma 2 (src/models/gemma2.cpp) is the same block with the post norms at the RMS epsilon, attention scores soft-capped
# (cap * tanh(s / cap), gen_llm ATTN_SOFTCAP), and the 27B's query scale 1/sqrt(hidden/heads).
if arch == "gemma2":
    import math
    cfg["embed_scale"] = math.sqrt(H)
    cfg["post_norm_eps"] = cfg["rms_eps"]
    if A("attn_logit_softcapping"):
        cfg["attn_softcap"] = float(A("attn_logit_softcapping"))
    if A("final_logit_softcapping"):
        cfg["logit_softcap"] = A("final_logit_softcapping")
    if BLOCKS == 46:
        cfg["q_scale"] = math.sqrt(head_dim / (H // heads))
    cfg["extra_eos_ids"] = sorted((set(cfg["extra_eos_ids"]) | {tokens.index("<end_of_turn>")} if "<end_of_turn>" in tokens
                                   else set(cfg["extra_eos_ids"])) - {eos})
if arch == "gemma3":
    import math
    cfg["embed_scale"] = math.sqrt(H)
    if cfg["sliding_layers"]:
        cfg["rope_theta_swa"] = A("rope.freq_base_swa") or 10000.0
    if A("final_logit_softcapping"):
        cfg["logit_softcap"] = A("final_logit_softcapping")
    cfg["extra_eos_ids"] = sorted((set(cfg["extra_eos_ids"]) | {tokens.index("<end_of_turn>")} if "<end_of_turn>" in tokens
                                   else set(cfg["extra_eos_ids"])) - {eos})
    # The 27B's query scale 1/sqrt(hidden/heads) instead of 1/sqrt(head_dim) (llama.cpp LLM_TYPE_27B: 62 blocks); the
    # 4B-27B global layers' linear RoPE scaling is the rule above.
    if BLOCKS == 62:
        cfg["q_scale"] = math.sqrt(head_dim / (H // heads))
    if (A("rope.scaling.type") or "none") not in ("none", "linear"):
        print(f"WARNING: unsupported gemma3 variant: RoPE scaling {A('rope.scaling.type')} (agent port)")
    elif BLOCKS == 62 or (A("rope.scaling.type") or "none") != "none":
        # Gemma 3 4B with both: kernel tests pass, but loom-benchmark's compare gate against llama.cpp still fails
        # (4 of 14 prompts diverge, log-prob gaps up to 3.7; 8 without the RoPE scaling).
        print(f"WARNING: unvalidated gemma3 variant: linear RoPE scaling x{A('rope.scaling.factor')}"
              f"{' and the 27B query scale' if BLOCKS == 62 else ''} are modeled, but the 4B does not match llama.cpp on "
              "hardware yet (agent port)")
# Granite (llama.cpp src/models/granite.cpp): every input row times embedding_scale, attention scores times
# attention.scale (gen_llm folds the ratio to 1/sqrt(head_dim) into the queries), each block's output times
# residual_scale before the residual add, and the logits divided by logit_scale (sampling only: argmax unaffected).
if arch in ("granite", "granitemoe"):
    import math
    if A("embedding_scale"):
        cfg["embed_scale"], cfg["embed_scale_features"] = float(A("embedding_scale")), True
    if A("attention.scale"):
        cfg["q_scale"] = float(A("attention.scale")) * math.sqrt(head_dim)
    if A("residual_scale"):
        cfg["residual_scale"] = float(A("residual_scale"))
    if A("logit_scale"):
        cfg["logit_scale"] = 1.0 / float(A("logit_scale"))
# Attention temperature (llama.cpp src/models/mistral3.cpp: queries after RoPE times log(floor(pos / n_ctx_orig_yarn) + 1)
# * temperature_scale + 1; gen_llm ATTN_TEMP).
if arch == "mistral3" and A("attention.temperature_scale"):
    cfg["attn_temp"] = {"scale": float(A("attention.temperature_scale")),
                        "floor": int(A("rope.scaling.original_context_length") or cfg["context_length"])}
# GLM-4 (llama.cpp src/models/glm4.cpp): sandwich norms (post_attention_norm, post_ffw_norm) at the RMS epsilon.
if arch == "glm4":
    cfg["post_norm_eps"] = cfg["rms_eps"]
# A dense FFN whose ffn_up holds [gate | up] (2 * ffn rows) and no ffn_gate (llama.cpp phi3, glm4: build_ffn with
# LLM_FFN_SWIGLU and no gate tensor splits the projection in halves): gen_llm.py GATE_UP.
_up0 = tensors.get("blk.0.ffn_up.weight")
if _up0 and "blk.0.ffn_gate.weight" not in tensors and not A("expert_count") and _up0["shape"][1] == 2 * (cfg["ffn"] or 0):
    cfg["ffn_gate_up"] = True
    print("fused [gate | up] FFN projection (g_swiglu_split)")
# Attention output gate activations llama.cpp hard-codes per architecture (default sigmoid): laguna's is softplus.
GATE_ACT = {"laguna": "softplus"}
if arch in GATE_ACT and cfg["attn_gate"]:
    cfg["attn_gate_act"] = GATE_ACT[arch]
# Mamba2 layers (llama.cpp build_mamba2_layer; nemotron_h: the layers with ssm_in), their state in the recurrent slots
# (gen_mamba2.py): heads = ssm.time_step_rank, groups of B / C = ssm.group_count, state = ssm.state_size.
_m2 = [i for i in range(L) if f"blk.{i}.ssm_in.weight" in tensors]
if _m2:
    cfg["mamba2_layers"] = _m2
    cfg["mamba2"] = {"conv_kernel": A("ssm.conv_kernel"), "state": A("ssm.state_size"), "groups": A("ssm.group_count"),
                     "inner": A("ssm.inner_size"), "heads": A("ssm.time_step_rank")}
    _g = cfg["mamba2"]
    _nin = 2 * _g["inner"] + 2 * _g["groups"] * _g["state"] + _g["heads"]
    if tensors[f"blk.{_m2[0]}.ssm_in.weight"]["shape"][1] != _nin or f"blk.{_m2[0]}.ssm_norm.weight" not in tensors:
        print(f"WARNING: unsupported layout: Mamba2 ssm_in is not [z | xBC | dt] ({_nin} rows) or has no ssm_norm (agent port)")
    if _g["state"] % 32 or (_g["inner"] // _g["heads"]) % 4 or _g["heads"] % _g["groups"] or (_g["inner"] // _g["groups"]) % 32:
        print(f"WARNING: unsupported Mamba2 geometry {_g}: gen_mamba2.py needs state % 32, head_dim % 4, heads % groups, "
              "group width % 32 (agent port)")
    print(f"Mamba2: {len(_m2)} layers;", _g)
# Blocks with one sublayer (nemotron_h: each block is a Mamba2, attention or FFN layer): a block without a token mixer
# or without an FFN, from the tensors it has. inkling2's block_count counts layer visits: the later visits reuse the
# physical layers' tensors.
_nb = 1 + max(int(n.split(".")[1]) for n in tensors if n.startswith("blk.")) if KIT == "inkling2" else L
_blk = {i: {k.split(".", 2)[2] for k in tensors if k.startswith(f"blk.{i}.")} for i in range(_nb)}
_no_mix = [i for i in range(_nb) if not any(n.startswith(("attn_q", "attn_qkv", "ssm_", "shortconv")) for n in _blk[i])]
_no_ffn = [i for i in range(_nb) if not any(n.startswith("ffn_") and n != f"{cfg.get('ffn_norm_tensor', 'ffn_norm')}.weight"
                                           for n in _blk[i])]
if _no_mix:
    cfg["no_mixer_layers"] = _no_mix
if _no_ffn:
    cfg["no_ffn_layers"] = _no_ffn
if _no_mix or _no_ffn:
    print(f"single-sublayer blocks: {len(_no_mix)} FFN-only, {len(_no_ffn)} without an FFN")
# Per-layer FFN widths with zeros (nemotron_h: 0 on the blocks without an FFN): the dense FFN layers' widths, or none
# when every FFN is MoE (the MoE block below sizes the FFN buffers).
if isinstance(cfg["ffn"], list) and 0 in cfg["ffn"]:
    _dw = sorted({w for i, w in enumerate(cfg["ffn"][:L]) if f"blk.{i}.ffn_up.weight" in tensors})
    cfg["ffn"] = None if not _dw else _dw[0] if len(_dw) == 1 else [w if f"blk.{i}.ffn_up.weight" in tensors else _dw[-1]
                                                                    for i, w in enumerate(cfg["ffn"][:L])]
# Hybrid models: gated delta-net (linear attention) layers carry recurrent state
# instead of KV (llama.cpp qwen35/qwen3next: layer i is recurrent unless (i+1) % interval == 0). Only with ssm tensors:
# dense granite 4.0 GGUFs carry ssm.* metadata of the HF config and no recurrent layers.
if A("ssm.inner_size") and any(".ssm_" in k for k in tensors) and not _m2:
    interval = A("full_attention_interval", 4)
    cfg["recurrent_layers"] = [i for i in range(L) if (i + 1) % interval != 0]
    cfg["gdn"] = {"conv_kernel": A("ssm.conv_kernel"), "k_heads": A("ssm.group_count"), "v_heads": A("ssm.time_step_rank"),
                  "head_k": A("ssm.state_size"), "inner": A("ssm.inner_size")}
    cfg["gdn"]["head_v"] = cfg["gdn"]["inner"] // cfg["gdn"]["v_heads"]
    # Fused input projections (llama.cpp qwen35 wqkv_z, ssm_beta_alpha_cat): attn_qkv_gate's rows are [qkv | z], and
    # ssm_beta_alpha's [beta | alpha] (gen_llm.py: one projection, then g_split_rows). qwen3next's ssm_ba holds, per key
    # head, [beta | alpha] of its HV/HK value heads (llama.cpp qwen3next.cpp mixed_ba): k_heads groups, split the same way.
    _g, _r0 = cfg["gdn"], cfg["recurrent_layers"][0]
    _conv = 2 * _g["k_heads"] * _g["head_k"] + _g["inner"]
    for _key, _name, _rows in (("qkv_gate_fused", "attn_qkv_gate", _conv + _g["inner"]),
                               ("beta_alpha_fused", "ssm_beta_alpha", 2 * _g["v_heads"]),
                               ("beta_alpha_fused", "ssm_ba", 2 * _g["v_heads"])):
        _t = tensors.get(f"blk.{_r0}.{_name}.weight")
        if _t is None:
            continue
        if _t["shape"][1] != _rows:
            print(f"WARNING: unsupported layout: {_name} has {_t['shape'][1]} rows, not {_rows} (agent port)")
        _g[_key] = True
        if _name == "ssm_ba":
            _g["beta_alpha_tensor"], _g["beta_alpha_groups"] = _name, _g["k_heads"]
        print(f"fused gated delta-net projection: {_name} ({_rows} rows, split after the projection"
              + (f", {_g['k_heads']} groups" if _name == "ssm_ba" else "") + ")")
    # qwen3next keeps the value heads grouped by key head (llama.cpp qwen3next.cpp repeat-interleaves q and k: value head h
    # reads key head h // (HV/HK)); qwen35's converter reorders them to tiled for ggml_repeat (gen_gdn.kh_line).
    if arch == "qwen3next":
        _g["v_order"] = "grouped"
    cfg["kv_layers"] = L - len(cfg["recurrent_layers"])
    # qwen35-style attention: attn_q packs [query | sigmoid gate] per head; the FFN norm is post_attention_norm.
    attn0 = next(i for i in range(L) if i not in cfg["recurrent_layers"])
    if tensors[f"blk.{attn0}.attn_q.weight"]["shape"][1] == 2 * heads * head_dim:
        cfg["attn_gate"] = "fused_q"
    if f"blk.{attn0}.ffn_norm.weight" not in tensors and f"blk.{attn0}.post_attention_norm.weight" in tensors:
        cfg["post_norms"] = False
        cfg["ffn_norm_tensor"] = "post_attention_norm"
    print(f"hybrid: {len(cfg['recurrent_layers'])} gated delta-net layers + {cfg['kv_layers']} attention layers;", cfg["gdn"])
# Token mixers that are not attention, and the attention layers (the KV planes)
_nonattn = set(cfg.get("recurrent_layers", [])) | set(_m2) | set(_no_mix)
if _m2 or _no_mix:
    cfg["kv_layers"] = L - len(_nonattn)
# nemotron_h (llama.cpp src/models/nemotron-h.cpp): attention without RoPE (rope.dimension_count is the HF config's
# leftover) at 1/sqrt(head_dim); per-layer head_count_kv is 0 off the attention layers.
if arch in ("nemotron_h", "nemotron_h_moe"):
    cfg["nope_layers"] = [i for i in range(L) if i not in _nonattn]
    cfg.pop("rope_dims", None)
    _kvs = sorted({kv[i] for i in cfg["nope_layers"]}) if isinstance(kv, list) else [kv]
    if len(_kvs) != 1:
        print(f"WARNING: unsupported layout: KV heads {_kvs} vary across the attention layers (agent port)")
    if A("moe_latent_size") or any(".ffn_latent_" in k for k in tensors):
        print("WARNING: unsupported nemotron_h variant: latent MoE (moe_latent_size, ffn_latent_up / ffn_latent_down) "
              "projects the experts' input and output; gen_moe.py has no latent projection (agent port)")
    if isinstance(A("expert_used_count"), list):
        print("WARNING: unsupported nemotron_h variant: per-layer expert_used_count (agent port)")
if _nextn and L != BLOCKS:
    cfg["mtp"] = {"layers": _nextn}
    print(f"MTP: {len(_nextn)} NextN block(s) {_nextn} after the {L}-layer trunk: speculative decoding (MTP) is available")
# Attention layers with one fused q | k | v projection (spark2_5: attn_qkv; hybrids' gated delta-net layers have their own
# attn_qkv, which this does not look at), and an attn_gate with one row per query head (sigmoid per head, spark2_5;
# LFM3, whose first attention layer comes after short-conv layers).
_attn0 = next((i for i in range(L) if i not in _nonattn
               and any(f"blk.{i}.attn_{p}.weight" in tensors for p in ("q", "qkv"))), None)
if _attn0 is not None and f"blk.{_attn0}.attn_qkv.weight" in tensors and f"blk.{_attn0}.attn_q.weight" not in tensors:
    if tensors[f"blk.{_attn0}.attn_qkv.weight"]["shape"][1] != (heads + 2 * cfg["kv_heads"]) * head_dim:
        print("WARNING: unsupported layout: attn_qkv is not [q | k | v] of heads + 2 kv_heads rows of head_dim (agent port)")
    cfg["attn_qkv"] = True
_gate0 = tensors.get(f"blk.{_attn0}.attn_gate.weight")
if _gate0 and cfg["attn_gate"] in (True, False) and _gate0["shape"][1] == (layer_heads or [heads] * L)[_attn0]:
    cfg["attn_gate"] = "per_head"
# Attention projection biases (qwen2: q/k/v, added right after the projection, llama.cpp build_qkv): g_qk_rope_store
# adds those in cfg["attn_bias"] (gen_llm.py QKV_BIAS), with the same set on every attention layer. A fused-qkv or
# output bias, or a mixed set, has no kernel: a port would serve garbage while its kernel tests pass, so stop.
_attn = [i for i in range(L) if i not in _nonattn] + (cfg.get("mtp") or {}).get("layers", [])
_qkv = {i: tuple(p for p in "qkv" if f"blk.{i}.attn_{p}.bias" in tensors) for i in _attn}
# An output-projection bias on every attention layer (gpt-oss) is added by g_bias_add (gen_llm.py OUT_BIAS).
_trunk_attn = [i for i in range(L) if i not in _nonattn]
if _trunk_attn and all(f"blk.{i}.attn_output.bias" in tensors for i in _trunk_attn):
    cfg["attn_out_bias"] = True
    print("attention output bias: added by g_bias_add")
_other = sorted({t.split(".", 2)[2] for t in tensors if t.startswith("blk.") and t.split(".", 2)[2] in ("attn_qkv.bias", "attn_output.bias")}
                - ({"attn_output.bias"} if cfg.get("attn_out_bias") and not (cfg.get("mtp") or {}).get("layers") else set()))
if _other or len(set(_qkv.values())) > 1 or (any(_qkv.values()) and cfg["attn_gate"] == "fused_q"):
    print(f"WARNING: unsupported layout: attention biases {_other or sorted(set(_qkv.values()))}"
          f"{' with a fused [q | gate] projection' if cfg['attn_gate'] == 'fused_q' else ''}: gen_llm.py adds one q/k/v "
          "bias set shared by every attention layer (g_qk_rope_store); extend it (agent port)")
elif _attn and _qkv[_attn[0]]:
    cfg["attn_bias"] = list(_qkv[_attn[0]])
    print(f"attention biases: {cfg['attn_bias']} (added by g_qk_rope_store)")
# Per-layer RoPE pattern (flint: false = NoPE on the full-attention layers).
if KIT == "flint":
    rpat = A("attention.rope_pattern", A("rope_pattern"))
    if isinstance(rpat, list) and len(rpat) == L:
        cfg["nope_layers"] = [i for i, r in enumerate(rpat) if not r]
# Attention sinks (one learned logit per query head, added to the softmax denominator).
cfg["attn_sinks"] = "blk.0.attn_sinks.weight" in tensors
# MoE FFN (gen_moe.py) after the leading dense layers: router (f32/bf16), top-k, optional selection bias, shared
# experts (Qwen: with a sigmoid gate, ffn_gate_inp_shexp). llama.cpp hard-codes some routing choices per architecture
# instead of writing them to the GGUF; MOE_DEFAULTS mirrors src/models/<arch>.cpp (build_moe_ffn's norm_w and gating).
MOE_DEFAULTS = {"qwen3moe": {"gating": 1, "norm_weights": True}, "qwen35moe": {"gating": 1, "norm_weights": True},
                "qwen3next": {"gating": 1, "norm_weights": True}, "qwen2moe": {"gating": 1, "norm_weights": False},
                "qwen3vlmoe": {"gating": 1, "norm_weights": True}, "granitemoe": {"gating": 1, "norm_weights": True},
                "gemma4": {"gating": 1, "norm_weights": True}, "mellum": {"gating": 1, "norm_weights": True},
                # gpt-oss: SOFTMAX_WEIGHT (top-k of the biased logits, softmax over the k), LLM_FFN_SWIGLU_OAI_MOE
                "gpt-oss": {"gating": 3, "norm_weights": False, "act": "swiglu_oai", "swiglu_alpha": 1.702, "swiglu_limit": 7.0},
                # nemotron_h_moe: sigmoid (+ exp_probs_b selection bias), up-only experts with LLM_FFN_RELU_SQR
                "nemotron_h_moe": {"gating": 2, "norm_weights": True, "act": "relu2"},
                # deepseek2 GGUFs without expert_gating_func: softmax (sigmoid for GLM-4.7 Lite), unnormalized weights
                "deepseek2": {"gating": 2 if BLOCKS in (47, 48) and vocab == 154880 else 1, "norm_weights": False},
                # inkling2: sigmoid router with selection bias, normalized weights, LLM_FFN_SITU (betas from the GGUF below)
                "inkling2": {"gating": 2, "norm_weights": True, "act": "situ"},
                "inkling2_loop": {"gating": 2, "norm_weights": True, "act": "situ"}}
if KIT == "inkling2":
    # llama.cpp src/models/inkling2.cpp: L layer visits (the looped core unrolled, above), each with its own KV and conv
    # state; the embedding and head are padded past the vocabulary; no RoPE (relative-position bias instead)
    _phys = 1 + max(int(n.split(".")[1]) for n in tensors if n.startswith("blk."))
    cfg["inkling2"] = {"physical_layers": _phys, **_loop, "gate_rank": A("loop.gate_rank", 0), "block": A("attn_res.block_size"),
                       "conv": A("shortconv.l_cache"), "nrel": A("attention.relative_length"), "extent": A("attention.relative_extent"),
                       "window": A("attention.sliding_window"), "qk_clip": A("attention.qk_clip"), "rel_clip": A("attention.relative_clip"),
                       "log_floor": A("attention.log_scale_floor"), "log_alpha": A("attention.log_scale_alpha"),
                       "swa_pattern": [bool(x) for x in pat]}
    cfg["vocab"] = A("vocab_size_unpadded") or cfg["vocab"]
    cfg["logit_softcap"] = A("final_logit_softcapping")
    cfg["kv_layers"] = L
    cfg["attn_gate"] = False   # the kit's own attention kernels apply attn_gate, attn_sink_proj and the clips
    cfg["qk_norm"] = False
    print(f"inkling2: {L} visits of {_phys} layers (core [{cfg['inkling2']['core_start']}, {cfg['inkling2']['core_end']}) "
          f"x {cfg['inkling2']['loops']}), vocab {cfg['vocab']} of {vocab} rows")
if KIT == "lfm2moe":
    # LFM2 / LFM2-MoE: short-conv layers (head_count_kv == 0) carry a conv history instead of KV;
    # MoE FFN (sigmoid router + expert bias, normalized top-k weights, gen_moe_lfm.py) after the leading dense layers;
    # the final norm is token_embd_norm.
    cfg["shortconv_layers"] = [i for i in range(L) if isinstance(kv, list) and kv[i] == 0]
    cfg["shortconv"] = {"l_cache": A("shortconv.l_cache", 3)}
    cfg["kv_layers"] = L - len(cfg["shortconv_layers"])
    if "token_embd_norm.weight" in tensors:
        cfg["output_norm_tensor"] = "token_embd_norm.weight"
    print(f"{arch}: {len(cfg['shortconv_layers'])} short-conv layers + {cfg['kv_layers']} attention layers")
    # LFM3 (llama.cpp src/models/lfm3.cpp) over LFM2: a kernel-7 short conv (shortconv.l_cache) and sandwich norms
    # (post_attention_norm, post_ffw_norm) at the model's rms eps; its per-head gate and sliding-layer rope base are the
    # generator's (attn_gate "per_head", rope_theta_swa).
    if arch == "lfm3" and cfg["post_norms"]:
        cfg["post_norm_eps"] = cfg["rms_eps"]
if A("expert_count") and KIT == "lfm2moe":
    cfg["moe"] = {"experts": A("expert_count"), "used": A("expert_used_count"), "ffn": A("expert_feed_forward_length"),
                  "leading_dense": A("leading_dense_block_count", 0), "gating": A("expert_gating_func", 1),
                  "norm_weights": bool(A("expert_weights_norm", arch in ("lfm2moe",))),
                  "probs_bias": any(k.endswith("exp_probs_b.bias") for k in tensors)}
    print("moe:", cfg["moe"])
if A("expert_count") and KIT != "lfm2moe":
    d = MOE_DEFAULTS.get(arch, {})
    # granitemoe has no expert_feed_forward_length: feed_forward_length is the expert width
    cfg["moe"] = {"experts": A("expert_count"), "used": A("expert_used_count"),
                  "ffn": A("expert_feed_forward_length") or A("feed_forward_length"),
                  "leading_dense": A("leading_dense_block_count", 0), "gating": A("expert_gating_func", d.get("gating", 1)),
                  "norm_weights": bool(A("expert_weights_norm", d.get("norm_weights", False))),
                  "scale": A("expert_weights_scale", 1.0) or 1.0,
                  "probs_bias": any(k.endswith("exp_probs_b.bias") for k in tensors)}
    cfg["moe"].update({k: v for k, v in d.items() if k in ("act", "swiglu_alpha", "swiglu_limit")})
    if cfg["moe"].get("act") == "situ":   # beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta)
        cfg["moe"].update(situ_beta=A("activation.situ_beta"), situ_linear_beta=A("activation.situ_linear_beta"))
    _ld = cfg["moe"]["leading_dense"]
    if f"blk.{_ld}.ffn_gate_inp.bias" in tensors:   # the router's own bias, added to its logits (gen_moe gating 3)
        cfg["moe"]["router_bias"] = True
    if all(f"blk.{_ld}.ffn_{p}_exps.bias" in tensors for p in ("gate", "up", "down")):   # per-expert output biases
        cfg["moe"]["expert_bias"] = True
    if (cfg["moe"].get("router_bias") and cfg["moe"]["gating"] != 3) or (any(f"blk.{_ld}.ffn_{p}_exps.bias" in tensors for p in ("gate", "up", "down"))
                                                                          and not cfg["moe"].get("expert_bias")):
        print("WARNING: unsupported MoE biases: a router bias is wired for gating 3 only, expert biases need all of gate/up/down")
    if cfg["moe"].get("act") == "relu2" and any(k.endswith(("ffn_gate_exps.weight", "ffn_gate_up_exps.weight")) for k in tensors):
        print("WARNING: unsupported layout: relu^2 experts are up-only, but the GGUF has expert gate weights (agent port)")
    if (A("expert_group_count") or 1) > 1 and (A("expert_group_used_count") or 0) < A("expert_group_count"):
        print(f"WARNING: unsupported MoE routing: expert groups ({A('expert_group_used_count')} of {A('expert_group_count')} used) "
              "restrict the top-k; gen_moe.py routes over every expert (agent port)")
    sh = next((v for k, v in tensors.items() if k.endswith("ffn_gate_shexp.weight")), None) or \
        next((v for k, v in tensors.items() if k.endswith("ffn_up_shexp.weight")), None)
    if sh:
        cfg["moe"]["shared_ffn"] = sh["shape"][1]
        if any(k.endswith("ffn_gate_inp_shexp.weight") for k in tensors):
            cfg["moe"]["shared_gate"] = True
    if any(k.endswith("ffn_gate_up_exps.weight") for k in tensors):
        # one tensor per layer: each expert's gate rows, then its up rows (llama.cpp build_moe_ffn gate_up_exps)
        cfg["moe"]["gate_up_fused"] = True
    if any(k.endswith("ffn_down_exps.scale") for k in tensors):   # per-expert output scale (build_moe_ffn down_exps_s)
        cfg["moe"]["down_scale"] = True
    if cfg["ffn"] is None:   # no dense FFN layer: the FFN buffers hold the shared experts (or one expert row)
        cfg["ffn"] = cfg["moe"].get("shared_ffn") or cfg["moe"]["ffn"]
    print("moe:", cfg["moe"])
    import gen_moe   # the expert kernels' formats (gen_moe.FMT)
    exps = lambda layers: {tensors[f"blk.{i}.ffn_{p}_exps.weight"]["type"] for i in layers for p in ("gate", "up", "gate_up", "down")
                           if f"blk.{i}.ffn_{p}_exps.weight" in tensors}
    bad = exps(range(cfg["moe"]["leading_dense"], L)) - set(gen_moe.FMT)
    if bad and not CATALOG:
        print("WARNING: no kernels for", sorted(bad), "- the MoE expert kernels (gen_moe.py) decode", sorted(gen_moe.FMT))
    if cfg.get("mtp") and exps(cfg["mtp"]["layers"]) - set(gen_moe.FMT):
        print(f"NOTE: the MTP block's experts are {sorted(exps(cfg['mtp']['layers']))}, which the MoE expert kernels don't decode: "
              "MTP drafting is left out (DFlash and n-gram drafting are still candidates)")
        del cfg["mtp"]
def generation_block(tpl):
    """Text the template emits for add_generation_prompt (what decides thinking mode)."""
    i = tpl.rfind("add_generation_prompt")
    return tpl[i:i + 300] if i >= 0 else ""


# muse-glimmer's ATEM channel format is beyond derive(): the hand-written block (chat/atem.json), verified like a derived one.
if KIT == "glimmer" and template:
    _bos = tokens[field("tokenizer.ggml.bos_token_id")] if field("tokenizer.ggml.bos_token_id") is not None else ""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat", "atem.json"), encoding="utf-8") as _f:
        cfg["chat"] = json.load(_f)
    _results = chat_probe.verify(template, cfg["chat"], _bos)
    for name, ok, detail in _results:
        print("chat", "OK  " if ok else "SKIP" if ok is None else "FAIL", name, "-", detail)
    if any(ok is False for _, ok, _ in _results):
        print("WARNING: chat/atem.json does not reproduce the template (FAIL above); fix it by hand")
elif template:
    try:
        bos_text = tokens[field("tokenizer.ggml.bos_token_id")] if field("tokenizer.ggml.bos_token_id") is not None else ""
        chat, notes = chat_probe.derive(template, bos_text, eos_text)
        # A template that renders reasoning in history reads as thinking "always", which can't tell a model that never
        # reasons (Qwen3-*-Instruct-2507) from one that always does (Flint, LFM2.5); the GGUF's finetune name can.
        if chat["thinking"] == "always" and (field("general.finetune") or "").lower() == "instruct":
            chat = chat_probe.thinking_never(chat)
            notes.append("finetune 'Instruct': thinking never (the template's generation prompt, no think_open)")
        for n in notes:
            print("chat note:", n)
        results = chat_probe.verify(template, chat, bos_text, eos_text)
        if chat["call_format"] != "none" and chat_probe.tools_only_failures(results):
            chat = chat_probe.without_tools(chat, notes, "tool conversations do not verify: " + ", ".join(
                name for name, ok, _ in results if ok is False))
            print("chat note:", notes[-1])
            results = chat_probe.verify(template, chat, bos_text, eos_text)
        for name, ok, detail in results:
            print("chat", "OK  " if ok else "SKIP" if ok is None else "FAIL", name, "-", detail)
        cfg["chat"] = chat
        if chat["call_format"] == "harmony":   # generation also ends at <|call|> (llama.cpp's harmony EOG ids)
            cfg["extra_eos_ids"] = sorted(set(cfg["extra_eos_ids"]) | {tokens.index(s) for s in ("<|call|>", "<|return|>")
                                                                       if s in tokens and tokens.index(s) != eos})
        if chat["call_format"] == "json" and "<|python_tag|>" in tokens:
            # Llama 3.1 opens a call with <|python_tag|> (the template never prints it). Kept in the decoded text
            # (nonspecial) so complete_text stores the turn as generated: the KV row then matches the canonical
            # history, and content ends before it (control_json.loom's output_next).
            chat["call_prefix_token"] = "<|python_tag|>"
            chat["nonspecial_tokens"] = sorted(set(chat.get("nonspecial_tokens", [])) | {"<|python_tag|>"})
        print(f"chat: thinking={chat['thinking']} (default {'on' if chat['thinking_default'] else 'off'}), "
              f"tool calls={chat['call_format']}; generation prompt {chat['generation_prompt']!r}")
        if chat.get("reasoning_instructions"):
            print(f"chat: reasoning efforts {'/'.join(chat['reasoning_instructions'])} (default {chat['reasoning_effort_default']}) "
                  "select the system block's reasoning instructions; none = thinking off")
        if any(ok is False for _, ok, _ in results):
            print("WARNING: the derived chat block does not reproduce the template (FAIL above); fix it by hand")
    except (chat_probe.ProbeError, ValueError, KeyError, TypeError, jinja2.TemplateError) as e:
        print("WARNING: chat template not derivable automatically:", e)
if KIT == "flint":
    # End-of-generation ids from the GGUF (<|end_of_text|>, <|user|>, <|observation|>, <|developer|>).
    eog = field("tokenizer.ggml.eog_token_ids")
    if isinstance(eog, list):
        cfg["extra_eos_ids"] = sorted(set(cfg["extra_eos_ids"]) | {int(i) for i in eog if int(i) != eos})
    # Flint's turns have no closing token: a reply ends where the next turn opens (a GGUF without eog_token_ids leaves
    # them out). After tool calls that is the tool-result opener, after an answer the user turn.
    cfg["extra_eos_ids"] = sorted(set(cfg["extra_eos_ids"]) | {tokens.index(t) for t in ("<|user|>", "<|observation|>", "<|developer|>")
                                                                 if t in tokens} - {eos})
    if cfg["chat"] is not None:
        cfg["chat"].update(stop_after_calls="<|observation|>", stop_after_answer="<|user|>")
    # A chat format without a message suffix needs a terminal marker: the EOS token text.
    if cfg["chat"] is not None and not cfg["chat"].get("terminal") and eos is not None:
        cfg["chat"]["terminal"] = tokens[eos]
fmts = sorted({v["type"] for k, v in tensors.items() if k.endswith(".weight") and len(v["shape"]) == 2})
print(f"{cfg['name']}: arch={arch} L={L} H={H} heads={heads}/{cfg['kv_heads']} d={head_dim} ffn={cfg['ffn']} vocab={vocab} formats={fmts}")
unsupported = [f for f in fmts if f not in formats.DECODES]   # what gen_llm.py decodes (formats.py)
if unsupported and not CATALOG:
    print("WARNING: no kernels for", unsupported, "- add dequant helpers")
# Gemma 4's global layers (head_dim 512) take gen_llm.py's gemma4 attention (gen_flash2s.py at head_dim 512).
if (head_dim % 32 or head_dim > 256) and not (arch == "gemma4" and head_dim == 512) and not CATALOG:
    print("WARNING: head_dim", head_dim, "is not a multiple of 32 at most 256: the attention kernels support only those")
if cfg["heads"] > 16 * cfg["kv_heads"] and not CATALOG:
    print("WARNING:", cfg["heads"], "query heads over", cfg["kv_heads"], "KV heads: the attention kernels support at most 16 per KV head")
if (H % 32 or H > 8192) and not CATALOG:
    print("WARNING: hidden", H, "is not a multiple of 32 at most 8192: the generator's row kernels support only those")
if cfg["chat"] is None:
    print("WARNING: no chat block; fill it by hand from tokenizer.chat_template (fields: see chat_probe.py)")
if CATALOG:
    print("NOTE: ported from a catalog package (catalog/): the generator's kernel coverage was not checked")
import model_config  # noqa: E402
model_config.check(cfg, out)
json.dump(cfg, open(out, "w"), indent=1)
print("wrote", out)
