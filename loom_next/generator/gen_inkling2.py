"""Inkling-2 (llama.cpp src/models/inkling2.cpp, unsloth fork b12588-mix-c0c3de8; GGUF arch inkling2_loop: upstream
inkling2-loop.cpp, 44c20b1c0): kernels and the layer program gen_llm.py splices between its prologue (embedding,
normalized by token_embd_norm) and its head.

The model has no RoPE: positions enter through a learned relative-position bias (attn_rel R, attn_rel_bias table,
d = query - key < extent) and log-scaled queries on the full-attention layers. Every layer visit:
  * reads its inputs as an attention over the depth (mix: softmax of rms(state) . query / sqrt(H) over the earlier
    block outputs and the current state; cfg inkling2.block, attn_res_query / ffn_res_query),
  * in passes 2.. of the looped core [core_start, core_end), takes messages from the previous pass (mix over its
    blocks with loop_res_query / loop_kv_res_query rows; inkling2_loop: the block's loop_msg_query rows q, k, v, ffn)
    through a gated controller (loop_*_down/gain/forget; inkling2_loop: loop_{q,k,v,ffn}_ctrl_*),
  * convolves K, V (with input-dependent taps on full-attention layers), the attention output and the FFN output
    causally over the last l_cache - 1 inputs, which live in the recurrent slots (gen_gdn.SLOT protocol),
  * attends with a per-head sink logit (attn_sink_proj), an output gate, and a sliding window on the SWA visits,
  * runs the MoE FFN (gen_llm.moe_routed: sigmoid router, SITU experts, per-expert gate_up / down scales).
The looped core is unrolled: visit il runs physical layer loop_layer(il) with its own KV plane and conv state.
"""
import math
import os

C_K, C_V = 0, None   # channel offsets of the conv state, set by geometry()


def geometry(cfg):
    g = cfg["inkling2"]
    H, KVH, D = cfg["hidden"], cfg["kv_heads"], cfg["head_dim"]
    K = g["conv"]
    kd = KVH * D
    C = 2 * kd + 2 * H
    layer_bytes = ((K - 1) * C * 4 + 255) // 256 * 256
    return dict(g, H=H, QH=cfg["heads"], KVH=KVH, D=D, K=K, KD=kd, C=C, CH_K=0, CH_V=kd, CH_O=2 * kd, CH_F=2 * kd + H,
                layer_bytes=layer_bytes, slot_bytes=layer_bytes * cfg["layers"], visits=cfg["layers"])


def loop_layer(g, il):
    n, cs, ce = g["loops"], g["core_start"], g["core_end"]
    core = ce - cs
    if n < 2 or il < cs:
        return il
    if il < cs + n * core:
        return cs + (il - cs) % core
    return il - (n - 1) * core


TOKEN_HEAD = """  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero_f = scalar.constant 0.0 : f32
"""


def _def(name, params, grid_y="%c1", wg=256):
    return f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant {wg} : index
  %cgy = index.constant {grid_y} : index
  kernel.launch.config workgroups(%tokens, %cgy, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, {params}) {{
""" if grid_y != "%c1" else f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant {wg} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, {params}) {{
"""


def _row_wg(G):
    """Workgroup size of the row kernels: the waves their lanes need (H = 2304: 72 lanes, 3 waves, not 8)."""
    return (G["H"] // 32 + 31) // 32 * 32


def _rows(G, eps):
    """Lane-per-32-values preamble of the row kernels (lane l < HG holds values 32l..32l+31), _def(..., wg=_row_wg(G))."""
    HG = G["H"] // 32
    return TOKEN_HEAD + f"""  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {_row_wg(G) - 1})] : index
  %groups = index.constant {HG} : index
  %glast = index.constant {HG - 1} : index
  %bl_c = index.min %lane, %glast : index
  %bl = index.assume %bl_c [range(%bl_c, 0, {HG - 1})] : index
  %active = index.cmp ult, %lane, %groups : index
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %count = scalar.constant {float(G['H'])!r} : f32
  %eps6 = scalar.constant 1.0e-06 : f32
  %eps = scalar.constant {eps!r} : f32
"""


def _load_row(G, buf, dst, ind="  "):
    HG = G["H"] // 32
    return (f"{ind}%{dst}_view = buffer.view %{buf}[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>\n"
            f"{ind}%{dst}_raw = vector.load %{dst}_view[%token, %bl, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>\n"
            f"{ind}%{dst} = scf.select %active, %{dst}_raw, %zero32 : vector<32xf32>\n")


def _rms(src, dst, eps="%eps6", ind="  "):
    """%dst = %src / sqrt(mean(src^2) + eps) (ggml_rms_norm over the H values of the row)."""
    return (f"{ind}%{dst}_sq = vector.mulf %{src}, %{src} : vector<32xf32>\n"
            f"{ind}%{dst}_ls = vector.reduce<addf> %{dst}_sq, %zero_f : vector<32xf32>, f32\n"
            f"{ind}%{dst}_sum = kernel.workgroup.reduce<addf> %{dst}_ls : f32\n"
            f"{ind}%{dst}_mean = scalar.divf %{dst}_sum, %count : f32\n"
            f"{ind}%{dst}_st = scalar.addf %{dst}_mean, {eps} : f32\n"
            f"{ind}%{dst}_inv = scalar.rsqrtf %{dst}_st : f32\n"
            f"{ind}%{dst}_invs = vector.splat %{dst}_inv : vector<32xf32>\n"
            f"{ind}%{dst} = vector.mulf %{src}, %{dst}_invs : vector<32xf32>\n")


def _store_row(G, val, buf, w=None):
    """Store %val (times the weight row %w when given) to row %token of %buf."""
    HG = G["H"] // 32
    t = f"  scf.if %active {{\n    %{buf}_sv = buffer.view %{buf}[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>\n"
    if w:
        t += (f"    %{w}_wv = buffer.view %{w}[%zero] : buffer -> view<{HG}x32xf32>\n"
              f"    %{w}_ww = vector.load %{w}_wv[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>\n"
              f"    %{buf}_wd = vector.mulf %{val}, %{w}_ww : vector<32xf32>\n")
        val = f"{buf}_wd"
    return t + f"    vector.store %{val}, %{buf}_sv[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>\n  }}\n"


Q8_CONSTS = """  %pq_c127 = scalar.constant 127.0 : f32
  %pq_ones8 = vector.splati 1 : vector<32xi8>
  %zero8i = vector.splati 0 : vector<8xi32>
  %zero_i = scalar.constant 0 : i32
"""


def _store_q8(G, val, buf, w=None):
    """The int8 copy of the row _store_row(G, val, ., w) stores, into %buf in g_quant_q8's layout and arithmetic
    (gen_pstep.quant_lines: the lane's 32 values are one quant group, so the codes are bit-identical): replaces a
    g_quant_q8 launch. The kernel defines Q8_CONSTS once."""
    from gen_pstep import quant_lines
    H, HG = G["H"], G["H"] // 32
    p = f"{buf}_q"
    t = ""
    if w:
        t += (f"  %{p}wv = buffer.view %{w}[%zero] : buffer -> view<{HG}x32xf32>\n"
              f"  %{p}ww = vector.load %{p}wv[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>\n"
              f"  %{p}v = vector.mulf %{val}, %{p}ww : vector<32xf32>\n")
        val = f"{p}v"
    return t + quant_lines(p, val) + f"""
  scf.if %active {{
    %{p}qv = buffer.view %{buf}[%zero] : buffer -> view<[%tokens]x{HG}x8xi32>
    %{p}mb = index.constant {H} : offset
    %{p}mo = index.scale %tokens, %{p}mb : index, offset -> offset
    %{p}mv = buffer.view %{buf}[%{p}mo] : buffer -> view<[%tokens]x{HG}x2xf32>
    %{p}qw = vector.bitcast %q{p} : vector<32xi8> to vector<8xi32>
    vector.store %{p}qw, %{p}qv[%token, %bl, %c0] : vector<8xi32>, view<[%tokens]x{HG}x8xi32>
    %{p}meta = vector.from_elements %da{p}, %xs{p} : vector<2xf32>
    vector.store %{p}meta, %{p}mv[%token, %bl, %c0] : vector<2xf32>, view<[%tokens]x{HG}x2xf32>
  }}
"""


# Row kernels in the vec4 layout (IK_ROWS4=1, default): 256 threads per token, thread t holding values 4i..4i+3 for
# i = t, t + 256, ... (coalesced 16-byte loads, every lane busy) instead of a lane per 32 values (72 of 256 lanes, each
# streaming 128 contiguous bytes). An int8 quant group is then 8 neighbouring lanes (xor shuffles 1, 2, 4).
ROWS4 = os.environ.get("IK_ROWS4", "1") == "1"
# Prefill GEMM operands from their producers (IK_F16_FUSE=1, default): the weighted mixes, the loop controller's apply
# and its [rms(a); rms(m)] input write the f16 row and row scale (g_row_scale_f16's arithmetic, so the same bytes) the
# next GEMM reads, instead of a g_row_scale_f16 launch re-reading the f32 row (248 of a prefill epoch's 392 launches).
F16_FUSE = os.environ.get("IK_F16_FUSE", "1") == "1"
# Prefill's narrow bf16 projections (attention sinks, dynamic conv) on g_ik_proj instead of the 4-token matvecs (IK_PROJ=1)
PROJ = os.environ.get("IK_PROJ", "1") == "1"
# Prefill's loop-controller up-projections inside the apply (g_ik_ctrl_up, then g_ik_norm_f16) instead of two bf16
# GEMMs writing gain / forget rows for g_ik_ctrl_f16 (IK_CTRL_UP=1; needs IK_F16_FUSE)
CTRL_UP = os.environ.get("IK_CTRL_UP", "1") == "1"


def _g4(G):
    """(slots S = H / 4, chunks NC, whether chunk c has all 256 threads)."""
    S = G["H"] // 4
    NC = (S + 255) // 256
    return S, NC, [S - 256 * c >= 256 for c in range(NC)]


def _rows4(G, eps):
    S, NC, full = _g4(G)
    t = TOKEN_HEAD + f"""  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 255)] : index
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %count = scalar.constant {float(G['H'])!r} : f32
  %eps6 = scalar.constant 1.0e-06 : f32
  %eps = scalar.constant {eps!r} : f32
  %cS = index.constant {S} : index
"""
    for c in range(NC):
        t += f"  %cio{c} = index.constant {256 * c} : index\n  %ci{c}_raw = index.add %tid, %cio{c} : index\n"
        if full[c]:
            t += f"  %ci{c} = index.assume %ci{c}_raw [range(%ci{c}_raw, 0, {S - 1})] : index\n"
        else:
            t += (f"  %has{c} = index.cmp ult, %ci{c}_raw, %cS : index\n  %ci{c}_cl = scf.select %has{c}, %ci{c}_raw, %c0 : index\n"
                  f"  %ci{c} = index.assume %ci{c}_cl [range(%ci{c}_cl, 0, {S - 1})] : index\n")
    return t


def _guard4(G, c, body, ind="  "):
    """body (lines without results) only on the threads chunk c covers."""
    if _g4(G)[2][c]:
        return body
    return f"{ind}scf.if %has{c} {{\n" + "".join("  " + ln + "\n" for ln in body.rstrip("\n").split("\n")) + f"{ind}}}\n"


def _load4(G, buf, dst, rows="[%tokens]x", idx="%token, ", off="%zero"):
    """%{dst}_{c}: chunk c of a row of buf (zeros past the row's end)."""
    S, NC, full = _g4(G)
    t = f"  %{dst}_view = buffer.view %{buf}[{off}] : buffer -> view<{rows}{S}x4xf32>\n"
    for c in range(NC):
        ld = f"vector.load %{dst}_view[{idx}%ci{c}, %c0] : view<{rows}{S}x4xf32> -> vector<4xf32>"
        t += (f"  %{dst}_{c} = {ld}\n" if full[c] else
              f"  %{dst}_{c} = scf.if %has{c} -> (vector<4xf32>) {{\n    %{dst}_l{c} = {ld}\n    scf.yield %{dst}_l{c} : vector<4xf32>\n"
              f"  }} else {{\n    scf.yield %zero4 : vector<4xf32>\n  }}\n")
    return t


def _rms4(G, src, dst, eps="%eps6"):
    """%{dst}_c = %{src}_c / sqrt(mean(src^2) + eps) over the row."""
    NC = _g4(G)[1]
    t, acc = "", "%zero_f"
    for c in range(NC):
        t += (f"  %{dst}_sq{c} = vector.mulf %{src}_{c}, %{src}_{c} : vector<4xf32>\n"
              f"  %{dst}_ls{c} = vector.reduce<addf> %{dst}_sq{c}, {acc} : vector<4xf32>, f32\n")
        acc = f"%{dst}_ls{c}"
    t += (f"  %{dst}_sum = kernel.workgroup.reduce<addf> {acc} : f32\n  %{dst}_mean = scalar.divf %{dst}_sum, %count : f32\n"
          f"  %{dst}_st = scalar.addf %{dst}_mean, {eps} : f32\n  %{dst}_inv = scalar.rsqrtf %{dst}_st : f32\n"
          f"  %{dst}_invs = vector.splat %{dst}_inv : vector<4xf32>\n")
    return t + "".join(f"  %{dst}_{c} = vector.mulf %{src}_{c}, %{dst}_invs : vector<4xf32>\n" for c in range(NC))


def _weighted4(G, val, w, dst):
    """%{dst}_c = %{val}_c * w (an [H] f32 weight row)."""
    return _load4(G, w, f"{dst}w", rows="", idx="") + "".join(
        f"  %{dst}_{c} = vector.mulf %{val}_{c}, %{dst}w_{c} : vector<4xf32>\n" for c in range(_g4(G)[1]))


def _store4(G, val, buf):
    S, NC, _ = _g4(G)
    t = f"  %{buf}_sv = buffer.view %{buf}[%zero] : buffer -> view<[%tokens]x{S}x4xf32>\n"
    return t + "".join(_guard4(G, c, f"  vector.store %{val}_{c}, %{buf}_sv[%token, %ci{c}, %c0] : vector<4xf32>, view<[%tokens]x{S}x4xf32>\n")
                       for c in range(NC))


Q4_CONSTS = """  %q_c127 = scalar.constant 127.0 : f32
  %q_x1 = scalar.constant 1 : i32
  %q_x2 = scalar.constant 2 : i32
  %q_x4 = scalar.constant 4 : i32
  %q_w32 = scalar.constant 32 : i32
  %q_c8 = index.constant 8 : index
  %q_sub = index.rem %tid, %q_c8 : index
  %q_first = index.cmp eq, %q_sub, %c0 : index
"""


def _store_q84(G, val, buf):
    """The int8 copy of row %{val} into %buf in g_quant_q8's layout and arithmetic (amax / 127, per-element divide and
    round, F16-rounded scale, code sum: the codes are bit-identical); a group is 8 lanes. The kernel defines Q4_CONSTS."""
    S, NC, _ = _g4(G)
    HG, p = S // 8, f"{buf}_"
    t = (f"  %{p}qv = buffer.view %{buf}[%zero] : buffer -> view<[%tokens]x{HG}x8xi32>\n  %{p}mb = index.constant {G['H']} : offset\n"
         f"  %{p}mo = index.scale %tokens, %{p}mb : index, offset -> offset\n"
         f"  %{p}mv = buffer.view %{buf}[%{p}mo] : buffer -> view<[%tokens]x{HG}x2xf32>\n")
    for c in range(NC):
        q = f"%{p}{c}"
        t += f"  {q}a = vector.absf %{val}_{c} : vector<4xf32>\n  {q}m0 = vector.reduce<maxnumf> {q}a, %zero_f : vector<4xf32>, f32\n"
        for k, x in enumerate(("%q_x1", "%q_x2", "%q_x4")):
            t += (f"  {q}o{k}, {q}ou{k} = kernel.subgroup.shuffle<xor> {q}m{k}, {x}, %q_w32 : f32, i32, i32\n"
                  f"  {q}m{k + 1} = scalar.maxnumf {q}m{k}, {q}o{k} : f32\n")
        t += (f"  {q}d = scalar.divf {q}m3, %q_c127 : f32\n  {q}nz = scalar.cmpf one, {q}m3, %zero_f : f32\n"
              f"  {q}dv = vector.splat {q}d : vector<4xf32>\n  {q}sc = vector.divf %{val}_{c}, {q}dv : vector<4xf32>\n"
              f"  {q}rd = vector.roundf {q}sc : vector<4xf32>\n  {q}nzv = vector.splat {q}nz : vector<4xi1>\n"
              f"  {q}rs = vector.select {q}nzv, {q}rd, %zero4 : vector<4xf32>\n"
              f"  {q}s0 = vector.reduce<addf> {q}rs, %zero_f : vector<4xf32>, f32\n")
        for k, x in enumerate(("%q_x1", "%q_x2", "%q_x4")):
            t += (f"  {q}so{k}, {q}sou{k} = kernel.subgroup.shuffle<xor> {q}s{k}, {x}, %q_w32 : f32, i32, i32\n"
                  f"  {q}s{k + 1} = scalar.addf {q}s{k}, {q}so{k} : f32\n")
        t += (f"  {q}i8 = vector.fptosi {q}rs : vector<4xf32> to vector<4xi8>\n  {q}wv = vector.bitcast {q}i8 : vector<4xi8> to vector<1xi32>\n"
              f"  {q}w = vector.extract {q}wv[%c0] : vector<1xi32> -> i32\n  {q}dh = scalar.fptrunc {q}d : f32 to f16\n"
              f"  {q}da = scalar.extf {q}dh : f16 to f32\n  {q}meta = vector.from_elements {q}da, {q}s3 : vector<2xf32>\n"
              f"  {q}g_v = index.div %ci{c}, %q_c8 : index\n  {q}g = index.assume {q}g_v [range({q}g_v, 0, {HG - 1})] : index\n")
        t += _guard4(G, c, f"  view.store {q}w, %{p}qv[%token, {q}g, %q_sub] : i32, view<[%tokens]x{HG}x8xi32>\n"
                           f"  scf.if %q_first {{\n    vector.store {q}meta, %{p}mv[%token, {q}g, %c0] : vector<2xf32>, view<[%tokens]x{HG}x2xf32>\n  }}\n")
    return t


def _f16_scale(p, maximum):
    """g_row_scale_f16's power-of-two scale of a row whose max |x| is `maximum`: %{p}scale, %{p}inverse."""
    return (f"  %{p}bits = scalar.bitcast {maximum} : f32 to i32\n  %{p}c23 = scalar.constant 23 : i32\n  %{p}c255 = scalar.constant 255 : i32\n"
            f"  %{p}sh = scalar.shrui %{p}bits, %{p}c23 : i32\n  %{p}bi = scalar.andi %{p}sh, %{p}c255 : i32\n"
            f"  %{p}c127 = scalar.constant 127 : i32\n  %{p}c13 = scalar.constant 13 : i32\n  %{p}c0i = scalar.constant 0 : i32\n"
            f"  %{p}c100 = scalar.constant 100 : i32\n  %{p}ub = scalar.subi %{p}bi, %{p}c127 : i32\n  %{p}re = scalar.subi %{p}ub, %{p}c13 : i32\n"
            f"  %{p}po = scalar.maxsi %{p}re, %{p}c0i : i32\n  %{p}e = scalar.minsi %{p}po, %{p}c100 : i32\n"
            f"  %{p}se = scalar.subi %{p}c127, %{p}e : i32\n  %{p}ie = scalar.addi %{p}c127, %{p}e : i32\n"
            f"  %{p}sb = scalar.shli %{p}se, %{p}c23 : i32\n  %{p}ib = scalar.shli %{p}ie, %{p}c23 : i32\n"
            f"  %{p}scale = scalar.bitcast %{p}sb : i32 to f32\n  %{p}inverse = scalar.bitcast %{p}ib : i32 to f32\n")


def _store_scales(p, sbuf, first):
    """Row %token's (scale, inverse) into %sbuf ([tokens] x 2 f32) from the thread where `first` holds."""
    return (f"  scf.if {first} {{\n    %{p}smeta = vector.from_elements %{p}scale, %{p}inverse : vector<2xf32>\n"
            f"    %{p}sv = buffer.view %{sbuf}[%zero] : buffer -> view<[%tokens]x2xf32>\n"
            f"    vector.store %{p}smeta, %{p}sv[%token, %c0] : vector<2xf32>, view<[%tokens]x2xf32>\n  }}\n")


def _store_f164(G, vals, buf16, sbuf):
    """g_row_scale_f16 of a row held in the vec4 layout (vals: the %{v}_c chunk names, one per part of the row, each
    H wide), into %buf16 ([tokens] x parts x H f16) and %sbuf: the GEMM operand without a row-scale launch."""
    S, NC, _ = _g4(G)
    P, p = len(vals), f"{buf16}_"
    t, acc = "", "%zero_f"
    for k, v in enumerate(vals):
        for c in range(NC):
            t += (f"  %{p}a{k}_{c} = vector.absf %{v}_{c} : vector<4xf32>\n"
                  f"  %{p}m{k}_{c} = vector.reduce<maxnumf> %{p}a{k}_{c}, {acc} : vector<4xf32>, f32\n")
            acc = f"%{p}m{k}_{c}"
    t += f"  %{p}max = kernel.workgroup.reduce<maxnumf> {acc} : f32\n" + _f16_scale(p, f"%{p}max")
    t += (f"  %{p}sc4 = vector.splat %{p}scale : vector<4xf32>\n"
          f"  %{p}hv = buffer.view %{buf16}[%zero] : buffer -> view<[%tokens]x{P}x{S}x4xf16>\n")
    for k, v in enumerate(vals):
        for c in range(NC):
            t += (f"  %{p}s{k}_{c} = vector.mulf %{v}_{c}, %{p}sc4 : vector<4xf32>\n"
                  f"  %{p}h{k}_{c} = vector.fptrunc %{p}s{k}_{c} : vector<4xf32> to vector<4xf16>\n")
            t += _guard4(G, c, f"  vector.store %{p}h{k}_{c}, %{p}hv[%token, {k}, %ci{c}, %c0] : vector<4xf16>, view<[%tokens]x{P}x{S}x4xf16>\n")
    t += f"  %{p}first = index.cmp eq, %tid, %c0 : index\n"
    return t + _store_scales(p, sbuf, f"%{p}first")


def _store_f16(G, val, buf16, sbuf, w=None):
    """g_row_scale_f16 of the row _store_row(G, val, ., w) stores (lane-per-32 layout), into %buf16 and %sbuf."""
    HG, p = G["H"] // 32, f"{buf16}_"
    t = ""
    if w:
        t += (f"  %{p}wv = buffer.view %{w}[%zero] : buffer -> view<{HG}x32xf32>\n"
              f"  %{p}ww = vector.load %{p}wv[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>\n"
              f"  %{p}v = vector.mulf %{val}, %{p}ww : vector<32xf32>\n")
        val = f"{p}v"
    t += (f"  %{p}vs = scf.select %active, %{val}, %zero32 : vector<32xf32>\n  %{p}a = vector.absf %{p}vs : vector<32xf32>\n"
          f"  %{p}m = vector.reduce<maxnumf> %{p}a, %zero_f : vector<32xf32>, f32\n"
          f"  %{p}max = kernel.workgroup.reduce<maxnumf> %{p}m : f32\n" + _f16_scale(p, f"%{p}max"))
    t += (f"  %{p}sc = vector.splat %{p}scale : vector<32xf32>\n  %{p}s = vector.mulf %{p}vs, %{p}sc : vector<32xf32>\n"
          f"  %{p}h = vector.fptrunc %{p}s : vector<32xf32> to vector<32xf16>\n"
          f"  scf.if %active {{\n    %{p}hv = buffer.view %{buf16}[%zero] : buffer -> view<[%tokens]x{HG}x32xf16>\n"
          f"    vector.store %{p}h, %{p}hv[%token, %bl, %c0] : vector<32xf16>, view<[%tokens]x{HG}x32xf16>\n  }}\n"
          f"  %{p}first = index.cmp eq, %lane, %c0 : index\n")
    return t + _store_scales(p, sbuf, f"%{p}first")


def mix_kernel4(G, eps, N, Q, weighted, q8=False, split=0, f16=False):
    """mix_kernel in the vec4 layout (ROWS4). split: queries 0..split-1 from %query, the rest from %query2 (both at row
    qrow): two mixes of the same states in one launch (the loop bank's res and kv-res queries)."""
    H, S, NC = G["H"], _g4(G)[0], _g4(G)[1]
    name = mix_name(N, Q, weighted, q8, split, f16)
    params = ("%qrow_arg: index, " + ", ".join(f"%s{n}: buffer" for n in range(N)) + ", %query: buffer, " + ("%query2: buffer, " if split else "")
              + ", ".join(f"%o{j}: buffer" for j in range(Q)) + "".join(f", %w{j}: buffer" for j in range(Q) if weighted)
              + "".join(f", %oq{j}: buffer" for j in range(Q) if q8)
              + "".join(f", %oh{j}: buffer, %scales_o{j}: buffer" for j in range(Q) if f16))
    t = [f"// {name}: depth attention over {N} states with {Q} queries" + (" (then RMSNorm * w)" if weighted else "") + "\n",
         _def(name, params) + _rows4(G, eps) + (Q4_CONSTS if q8 else "") + f"""  %qrow = index.assume %qrow_arg [range(%qrow_arg, 0, 63)] : index
  %qbytes = index.constant {H * 4} : offset
  %qoff = index.scale %qrow, %qbytes : index, offset -> offset
  %qscale = scalar.constant {1.0 / math.sqrt(H)!r} : f32
"""]
    for n in range(N):
        t.append(_load4(G, f"s{n}", f"x{n}") + _rms4(G, f"x{n}", f"S{n}"))
    for j in range(Q):
        qb, qj, qn = ("query2", j - split, Q - split) if split and j >= split else ("query", j, split or Q)
        t.append(_load4(G, qb, f"q{j}", rows=f"{qn}x", idx=f"{qj}, ", off="%qoff"))
        for n in range(N):
            acc = "%zero_f"
            for c in range(NC):
                t.append(f"  %d{n}_{j}_{c} = vector.dotf<reassoc|contract> %S{n}_{c}, %q{j}_{c}, {acc} : vector<4xf32>, vector<4xf32>, f32\n")
                acc = f"%d{n}_{j}_{c}"
            t.append(f"  %e{n}_{j} = kernel.workgroup.reduce<addf> {acc} : f32\n  %c{n}_{j} = scalar.mulf %e{n}_{j}, %qscale : f32\n")
        prev = f"%c0_{j}"
        for n in range(1, N):
            t.append(f"  %mx{n}_{j} = scalar.maxnumf {prev}, %c{n}_{j} : f32\n")
            prev = f"%mx{n}_{j}"
        for n in range(N):
            t.append(f"  %sh{n}_{j} = scalar.subf %c{n}_{j}, {prev} : f32\n  %ex{n}_{j} = scalar.expf<afn> %sh{n}_{j} : f32\n")
        tot = f"%ex0_{j}"
        for n in range(1, N):
            t.append(f"  %tt{n}_{j} = scalar.addf {tot}, %ex{n}_{j} : f32\n")
            tot = f"%tt{n}_{j}"
        for n in range(N):
            t.append(f"  %p{n}_{j} = scalar.divf %ex{n}_{j}, {tot} : f32\n  %pv{n}_{j} = vector.splat %p{n}_{j} : vector<4xf32>\n")
            for c in range(NC):
                prev_c = "%zero4" if n == 0 else f"%a{n - 1}_{j}_{c}"
                t.append(f"  %a{n}_{j}_{c} = vector.fmaf %pv{n}_{j}, %S{n}_{c}, {prev_c} : vector<4xf32>\n")
        out = f"a{N - 1}_{j}"
        if weighted:
            t.append(_rms4(G, out, f"y{j}", "%eps") + _weighted4(G, f"y{j}", f"w{j}", f"yw{j}"))
            out = f"yw{j}"
        t.append(_store4(G, out, f"o{j}"))
        if q8:
            t.append(_store_q84(G, out, f"oq{j}"))
        if f16:
            t.append(_store_f164(G, [out], f"oh{j}", f"scales_o{j}"))
    t.append("  kernel.return\n}\n")
    return "".join(t)


def mix_name(N, Q, weighted, q8=False, split=0, f16=False):
    return (f"g_ik_mix_n{N}_q{Q}" + (f"_s{split}" if split else "") + ("_w" if weighted else "") + ("_q8" if q8 else "")
            + ("_f16" if f16 else ""))


def mix_kernel(G, eps, N, Q, weighted, q8=False, f16=False):
    """out_j[t] = sum_n softmax_n(rms(s_n[t]) . query_j / sqrt(H)) rms(s_n[t]) (llama.cpp inkling2 mix(): the states
    are the earlier blocks and the current state, each RMS-normalized with eps 1e-6); weighted: out_j times
    rmsnorm(out_j) * w_j instead (the input norm that follows the mix). Query rows qrow.. of the query tensor.
    q8 (weighted): also the int8 copy of each out_j into %oq_j (_store_q8). f16 (weighted, prefill): also each out_j's
    GEMM operand, g_row_scale_f16's f16 row and scale, into %oh_j / %scales_o_j."""
    H, HG = G["H"], G["H"] // 32
    assert weighted or not (q8 or f16)
    if ROWS4:
        return mix_kernel4(G, eps, N, Q, weighted, q8, f16=f16)
    name = mix_name(N, Q, weighted, q8, f16=f16)
    params = ("%qrow_arg: index, " + ", ".join(f"%s{n}: buffer" for n in range(N)) + ", %query: buffer, "
              + ", ".join(f"%o{j}: buffer" for j in range(Q)) + "".join(f", %w{j}: buffer" for j in range(Q) if weighted)
              + "".join(f", %oq{j}: buffer" for j in range(Q) if q8)
              + "".join(f", %oh{j}: buffer, %scales_o{j}: buffer" for j in range(Q) if f16))
    t = [f"// {name}: depth attention over {N} states with {Q} queries" + (" (then RMSNorm * w)" if weighted else "") + "\n",
         _def(name, params, wg=_row_wg(G)) + _rows(G, eps) + (Q8_CONSTS if q8 else "") + f"""  %qrow = index.assume %qrow_arg [range(%qrow_arg, 0, 63)] : index
  %qbytes = index.constant {H * 4} : offset
  %qoff = index.scale %qrow, %qbytes : index, offset -> offset
  %q_view = buffer.view %query[%qoff] : buffer -> view<{Q}x{HG}x32xf32>
  %qscale = scalar.constant {1.0 / math.sqrt(H)!r} : f32
"""]
    for n in range(N):
        t.append(_load_row(G, f"s{n}", f"x{n}") + _rms(f"x{n}", f"S{n}"))
    for j in range(Q):
        t.append(f"  %q{j}_raw = vector.load %q_view[{j}, %bl, %c0] : view<{Q}x{HG}x32xf32> -> vector<32xf32>\n"
                 f"  %q{j} = scf.select %active, %q{j}_raw, %zero32 : vector<32xf32>\n")
        for n in range(N):
            t.append(f"  %d{n}_{j} = vector.dotf<reassoc|contract> %S{n}, %q{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32\n"
                     f"  %e{n}_{j} = kernel.workgroup.reduce<addf> %d{n}_{j} : f32\n"
                     f"  %c{n}_{j} = scalar.mulf %e{n}_{j}, %qscale : f32\n")
        prev = f"%c0_{j}"
        for n in range(1, N):
            t.append(f"  %mx{n}_{j} = scalar.maxnumf {prev}, %c{n}_{j} : f32\n")
            prev = f"%mx{n}_{j}"
        for n in range(N):
            t.append(f"  %sh{n}_{j} = scalar.subf %c{n}_{j}, {prev} : f32\n  %ex{n}_{j} = scalar.expf<afn> %sh{n}_{j} : f32\n")
        tot = f"%ex0_{j}"
        for n in range(1, N):
            t.append(f"  %tt{n}_{j} = scalar.addf {tot}, %ex{n}_{j} : f32\n")
            tot = f"%tt{n}_{j}"
        acc = "%zero32"
        for n in range(N):
            t.append(f"  %p{n}_{j} = scalar.divf %ex{n}_{j}, {tot} : f32\n  %pv{n}_{j} = vector.splat %p{n}_{j} : vector<32xf32>\n"
                     f"  %a{n}_{j} = vector.fmaf %pv{n}_{j}, %S{n}, {acc} : vector<32xf32>\n")
            acc = f"%a{n}_{j}"
        out = f"a{N - 1}_{j}"
        if weighted:
            t.append(_rms(out, f"y{j}", "%eps"))
            out = f"y{j}"
        t.append(_store_row(G, out, f"o{j}", f"w{j}" if weighted else None))
        if q8:
            t.append(_store_q8(G, out, f"oq{j}", f"w{j}"))
        if f16:
            t.append(_store_f16(G, out, f"oh{j}", f"scales_o{j}", f"w{j}"))
    t.append("  kernel.return\n}\n")
    return "".join(t)


def norm_kernel(G, eps, q8=False, f16=False):
    """out = rmsnorm(x) * w; q8: and its int8 copy into %outq (_store_q8); f16 (prefill): and its GEMM operand,
    g_row_scale_f16's f16 row and scale, into %out16 / %scales."""
    name = "g_ik_norm" + ("_q8" if q8 else "") + ("_f16" if f16 else "")
    if ROWS4:
        return (f"// {name}: out = rmsnorm(x) * w\n"
                + _def(name, "%x: buffer, %out: buffer, %w: buffer" + (", %outq: buffer" if q8 else "") + (", %out16: buffer, %scales: buffer" if f16 else ""))
                + _rows4(G, eps) + (Q4_CONSTS if q8 else "") + _load4(G, "x", "xv") + _rms4(G, "xv", "y", "%eps")
                + _weighted4(G, "y", "w", "yw") + _store4(G, "yw", "out") + (_store_q84(G, "yw", "outq") if q8 else "")
                + (_store_f164(G, ["yw"], "out16", "scales") if f16 else "") + "  kernel.return\n}\n")
    assert not f16, "g_ik_norm_f16: vec4 row layout (IK_ROWS4=1)"
    return (f"// {name}: out = rmsnorm(x) * w\n" + _def(name, "%x: buffer, %out: buffer, %w: buffer" + (", %outq: buffer" if q8 else ""), wg=_row_wg(G))
            + _rows(G, eps) + (Q8_CONSTS if q8 else "") + _load_row(G, "x", "xv") + _rms("xv", "y", "%eps") + _store_row(G, "y", "out", "w")
            + (_store_q8(G, "y", "outq", "w") if q8 else "") + "  kernel.return\n}\n")


def cat_kernel(G, eps, f16=False):
    """cat[t] = [rms(a[t]); rms(m[t])] (the loop controller's input, eps 1e-6). f16 (g_ik_cat_f16, vec4 layout): the
    GEMM operand only, g_row_scale_f16's f16 row of cat and its scale, into %cat16 / %scales (no f32 cat)."""
    HG = G["H"] // 32
    if f16:
        assert ROWS4, "g_ik_cat_f16: vec4 row layout (IK_ROWS4=1)"
        return ("// g_ik_cat_f16: cat = [rms(a); rms(m)] as the GEMM's f16 rows and row scales\n"
                + _def("g_ik_cat_f16", "%a: buffer, %m: buffer, %cat16: buffer, %scales: buffer") + _rows4(G, eps)
                + _load4(G, "a", "av") + _rms4(G, "av", "an") + _load4(G, "m", "mv") + _rms4(G, "mv", "mn")
                + _store_f164(G, ["an", "mn"], "cat16", "scales") + "  kernel.return\n}\n")
    if ROWS4:
        S, NC, _ = _g4(G)
        return ("// g_ik_cat: cat = [rms(a); rms(m)]\n" + _def("g_ik_cat", "%a: buffer, %m: buffer, %cat: buffer") + _rows4(G, eps)
                + _load4(G, "a", "av") + _rms4(G, "av", "an") + _load4(G, "m", "mv") + _rms4(G, "mv", "mn")
                + f"  %cat_v = buffer.view %cat[%zero] : buffer -> view<[%tokens]x2x{S}x4xf32>\n"
                + "".join(_guard4(G, c, f"  vector.store %an_{c}, %cat_v[%token, 0, %ci{c}, %c0] : vector<4xf32>, view<[%tokens]x2x{S}x4xf32>\n"
                                        f"  vector.store %mn_{c}, %cat_v[%token, 1, %ci{c}, %c0] : vector<4xf32>, view<[%tokens]x2x{S}x4xf32>\n")
                          for c in range(NC)) + "  kernel.return\n}\n")
    return ("// g_ik_cat: cat = [rms(a); rms(m)]\n" + _def("g_ik_cat", "%a: buffer, %m: buffer, %cat: buffer", wg=_row_wg(G)) + _rows(G, eps)
            + _load_row(G, "a", "av") + _rms("av", "an") + _load_row(G, "m", "mv") + _rms("mv", "mn") + f"""  scf.if %active {{
    %cat_v = buffer.view %cat[%zero] : buffer -> view<[%tokens]x2x{HG}x32xf32>
    vector.store %an, %cat_v[%token, 0, %bl, %c0] : vector<32xf32>, view<[%tokens]x2x{HG}x32xf32>
    vector.store %mn, %cat_v[%token, 1, %bl, %c0] : vector<32xf32>, view<[%tokens]x2x{HG}x32xf32>
  }}
  kernel.return
}}
""")


CTRL_APPLY = """  %one32 = vector.splatf 1.0 : vector<32xf32>
  %tg = vector.tanhf<afn> %gv : vector<32xf32>
  %tf = vector.tanhf<afn> %fv : vector<32xf32>
  %keep = vector.subf %one32, %tf : vector<32xf32>
  %ka = vector.mulf %keep, %av : vector<32xf32>
  %gm = vector.mulf %tg, %mv : vector<32xf32>
  %cv = vector.addf %ka, %gm : vector<32xf32>
"""


def ctrl_kernel(G, eps, q8=False, f16=False):
    """out = rmsnorm((1 - tanh(f)) * a + tanh(g) * m) * w: the loop controller's output (llama.cpp control()) and the
    input norm that follows it. q8: also its int8 copy into %outq (_store_q8); f16 (prefill): also its GEMM operand,
    g_row_scale_f16's f16 row and scale, into %out16 / %scales."""
    name = "g_ik_ctrl" + ("_q8" if q8 else "") + ("_f16" if f16 else "")
    params = "%a: buffer, %m: buffer, %gn: buffer, %fg: buffer, %w: buffer, %out: buffer" + (", %outq: buffer" if q8 else "") + (
        ", %out16: buffer, %scales: buffer" if f16 else "")
    if ROWS4:
        NC = _g4(G)[1]
        apply = "  %one4 = vector.splatf 1.0 : vector<4xf32>\n" + "".join(
            f"  %tg_{c} = vector.tanhf<afn> %gv_{c} : vector<4xf32>\n  %tf_{c} = vector.tanhf<afn> %fv_{c} : vector<4xf32>\n"
            f"  %keep_{c} = vector.subf %one4, %tf_{c} : vector<4xf32>\n  %ka_{c} = vector.mulf %keep_{c}, %av_{c} : vector<4xf32>\n"
            f"  %gm_{c} = vector.mulf %tg_{c}, %mv_{c} : vector<4xf32>\n  %cv_{c} = vector.addf %ka_{c}, %gm_{c} : vector<4xf32>\n"
            for c in range(NC))
        return (f"// {name}: out = rmsnorm((1 - tanh f) a + tanh(g) m) * w\n" + _def(name, params) + _rows4(G, eps) + (Q4_CONSTS if q8 else "")
                + _load4(G, "a", "av") + _load4(G, "m", "mv") + _load4(G, "gn", "gv") + _load4(G, "fg", "fv") + apply
                + _rms4(G, "cv", "y", "%eps") + _weighted4(G, "y", "w", "yw") + _store4(G, "yw", "out")
                + (_store_q84(G, "yw", "outq") if q8 else "") + (_store_f164(G, ["yw"], "out16", "scales") if f16 else "")
                + "  kernel.return\n}\n")
    return (f"// {name}: out = rmsnorm((1 - tanh f) a + tanh(g) m) * w\n"
            + _def(name, "%a: buffer, %m: buffer, %gn: buffer, %fg: buffer, %w: buffer, %out: buffer" + (", %outq: buffer" if q8 else "")
                   + (", %out16: buffer, %scales: buffer" if f16 else ""), wg=_row_wg(G))
            + _rows(G, eps) + (Q8_CONSTS if q8 else "")
            + _load_row(G, "a", "av") + _load_row(G, "m", "mv") + _load_row(G, "gn", "gv") + _load_row(G, "fg", "fv") + CTRL_APPLY
            + _rms("cv", "y", "%eps") + _store_row(G, "y", "out", "w") + (_store_q8(G, "y", "outq", "w") if q8 else "")
            + (_store_f16(G, "y", "out16", "scales", "w") if f16 else "") + "  kernel.return\n}\n")


def ctrl_lr_kernel(G):
    """g_ik_ctrl_lr: c = (1 - tanh(hd Wf^T)) a + tanh(hd Wg^T) m, the controller before its norm, with the two low-rank
    up-projections (gain, forget: [H, rank] bf16 rows, the bf16-exact copies of gen_llm.BF16_EXACT) computed in place
    from the down-projection hd[t, rank]: one thread per channel, H / 64 workgroups of 64 per token (one workgroup per
    token streamed too few bytes per cycle: 12.9 us vs 3.9 us). g_ik_norm then applies the norm."""
    H, R = G["H"], G["gate_rank"]
    RG = R // 32
    assert H % 64 == 0 and R % 32 == 0
    t = [f"""// g_ik_ctrl_lr: c = (1 - tanh(hd Wf^T)) a + tanh(hd Wg^T) m, one thread per channel
kernel.def export("g_ik_ctrl_lr") @g_ik_ctrl_lr(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %cb = index.constant {H // 64} : index
  kernel.launch.config workgroups(%tokens, %cb, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%tokens_arg: index, %a: buffer, %m: buffer, %hd: buffer, %wg: buffer, %wf: buffer, %out: buffer) {{
{TOKEN_HEAD}  %blk = kernel.workgroup.id<y> : index
  %tid = kernel.workitem.id<x> : index
  %c64 = index.constant 64 : index
  %cb0 = index.mul %blk, %c64 : index
  %ch_raw = index.add %cb0, %tid : index
  %ch = index.assume %ch_raw [range(%ch_raw, 0, {H - 1})] : index
  %one_f = scalar.constant 1.0 : f32
  %hd_view = buffer.view %hd[%zero] : buffer -> view<[%tokens]x{RG}x32xf32>
  %wg_view = buffer.view %wg[%zero] : buffer -> view<{H}x{RG}x32xbf16>
  %wf_view = buffer.view %wf[%zero] : buffer -> view<{H}x{RG}x32xbf16>
  %a_view = buffer.view %a[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %m_view = buffer.view %m[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %o_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{H}xf32>
"""]
    acc = {0: "%zero_f", 1: "%zero_f"}
    for k in range(RG):
        t.append(f"  %hd{k} = vector.load %hd_view[%token, {k}, %c0] : view<[%tokens]x{RG}x32xf32> -> vector<32xf32>\n")
        for j, wv in enumerate(("wg_view", "wf_view")):
            t.append(f"""  %b{j}_{k} = vector.load %{wv}[%ch, {k}, %c0] : view<{H}x{RG}x32xbf16> -> vector<32xbf16>
  %x{j}_{k} = vector.extf %b{j}_{k} : vector<32xbf16> to vector<32xf32>
  %d{j}_{k} = vector.dotf<reassoc|contract> %x{j}_{k}, %hd{k}, {acc[j]} : vector<32xf32>, vector<32xf32>, f32
""")
            acc[j] = f"%d{j}_{k}"
    t.append(f"""  %tg = scalar.tanhf<afn> {acc[0]} : f32
  %tf = scalar.tanhf<afn> {acc[1]} : f32
  %keep = scalar.subf %one_f, %tf : f32
  %av = view.load %a_view[%token, %ch] : view<[%tokens]x{H}xf32> -> f32
  %mv = view.load %m_view[%token, %ch] : view<[%tokens]x{H}xf32> -> f32
  %ka = scalar.mulf %keep, %av : f32
  %gm = scalar.mulf %tg, %mv : f32
  %cv = scalar.addf %ka, %gm : f32
  view.store %cv, %o_view[%token, %ch] : f32, view<[%tokens]x{H}xf32>
  kernel.return
}}
""")
    return "".join(t)


def ctrl_up_kernel(G):
    """g_ik_ctrl_up: g_ik_ctrl_lr for prefill epochs, c = (1 - tanh(hd Wf^T)) a + tanh(hd Wg^T) m with both low-rank
    up-projections as WMMA tiles of 64 tokens x 64 channels (4 waves of 32 x 32): hd (as f16) and the two [64, rank]
    weight slices staged through LDS 64 columns at a time, the apply on the accumulators. The up GEMMs wrote gain and
    forget [t, H] rows that the apply read back (19 + 72 ms of a 2.4k-token prefill with the norm, this + g_ik_norm_f16
    ~45 ms)."""
    H, R = G["H"], G["gate_rank"]
    assert H % 64 == 0 and R % 64 == 0
    RS = R // 64
    t = [f"""// g_ik_ctrl_up: c = (1 - tanh(hd Wf^T)) a + tanh(hd Wg^T) m, 64 tokens x 64 channels per workgroup (WMMA)
kernel.def export("g_ik_ctrl_up") @g_ik_ctrl_up(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %cb = index.constant {H // 64} : index
  %t63 = index.add %tokens, %c63 : index
  %tt = index.div %t63, %c64 : index
  kernel.launch.config workgroups(%cb, %tt, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %a: buffer, %m: buffer, %hd: buffer, %wg: buffer, %wf: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %blk = kernel.workgroup.id<x> : index
  %tt_id = kernel.workgroup.id<y> : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 127)] : index
  %sg_raw = kernel.subgroup.id : index
  %sg = index.assume %sg_raw [range(%sg_raw, 0, 3)] : index
  %lane_raw = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index
  %c0 = index.constant 0 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %zero = index.constant 0 : offset
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %zero32h = vector.splatf 0.0 : vector<32xf16>
  %one8 = vector.splatf 1.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %t_base = index.mul %tt_id, %c64 : index
  %c_base = index.mul %blk, %c64 : index
  %sr = index.div %tid, %c2 : index
  %sh = index.rem %tid, %c2 : index
  %sc = index.mul %sh, %c32 : index
  %zt_raw = index.add %t_base, %sr : index
  %zt_ok = index.cmp ult, %zt_raw, %tokens : index
  %zt_cl = scf.select %zt_ok, %zt_raw, %c0 : index
  %zt = index.assume %zt_cl [lt(%zt_cl, %tokens)] : index
{_tile_live("%zt_ok", "%zt", "%zt_in")}  scf.if %tile_live {{
  %wc_raw = index.add %c_base, %sr : index
  %wc = index.assume %wc_raw [range(%wc_raw, 0, {H - 1})] : index
  %lds_sz = index.constant 9216 : offset
  %z_lds = buffer.alloca<workgroup> align(16) %lds_sz : buffer
  %wg_lds = buffer.alloca<workgroup> align(16) %lds_sz : buffer
  %wf_lds = buffer.alloca<workgroup> align(16) %lds_sz : buffer
  %zl_v = buffer.view %z_lds[%zero] : buffer -> view<64x72xf16>
  %gl_v = buffer.view %wg_lds[%zero] : buffer -> view<64x72xf16>
  %fl_v = buffer.view %wf_lds[%zero] : buffer -> view<64x72xf16>
  %zv = buffer.view %hd[%zero] : buffer -> view<[%tokens]x{RS}x2x32xf32>
  %wgv = buffer.view %wg[%zero] : buffer -> view<{H}x{RS}x2x32xbf16>
  %wfv = buffer.view %wf[%zero] : buffer -> view<{H}x{RS}x2x32xbf16>
  %wr = index.div %sg, %c2 : index
  %wcg = index.rem %sg, %c2 : index
  %wrow0 = index.mul %wr, %c32 : index
  %wrow1 = index.add %wrow0, %c16 : index
  %wcol0 = index.mul %wcg, %c32 : index
  %lcol = index.rem %lane, %c16 : index
  %lhalf = index.div %lane, %c16 : index
  %rc0 = index.add %wcol0, %lcol : index
  %rc1 = index.add %rc0, %c16 : index
"""]
    acc = {k: "%init" for k in ("g00", "g01", "g10", "g11", "f00", "f01", "f10", "f11")}
    for r in range(RS):
        if r:
            t.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
        t.append(f"""  %zh32_{r} = scf.if %zt_in -> (vector<32xf16>) {{
    %zf_{r} = vector.load %zv[%zt, {r}, %sh, %c0] : view<[%tokens]x{RS}x2x32xf32> -> vector<32xf32>
    %zh_{r} = vector.fptrunc %zf_{r} : vector<32xf32> to vector<32xf16>
    scf.yield %zh_{r} : vector<32xf16>
  }} else {{
    scf.yield %zero32h : vector<32xf16>
  }}
  vector.store %zh32_{r}, %zl_v[%sr, %sc] : vector<32xf16>, view<64x72xf16>
""")
        for x, v, l in (("g", "wgv", "gl_v"), ("f", "wfv", "fl_v")):
            t.append(f"""  %w{x}b_{r} = vector.load %{v}[%wc, {r}, %sh, %c0] : view<{H}x{RS}x2x32xbf16> -> vector<32xbf16>
  %w{x}f_{r} = vector.extf %w{x}b_{r} : vector<32xbf16> to vector<32xf32>
  %w{x}h_{r} = vector.fptrunc %w{x}f_{r} : vector<32xf32> to vector<32xf16>
  vector.store %w{x}h_{r}, %{l}[%sr, %sc] : vector<32xf16>, view<64x72xf16>
""")
        t.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
        for s in range(4):
            k, col = f"{r}_{s}", ("%c0", "%c16", "%c32", f"%k48_{r}")[s]
            if s == 3:
                t.append(f"  %k48_{r} = index.constant 48 : index\n")
            t.append(f"""  %l0_{k} = vector.fragment.load<lhs> %zl_v[%wrow0, {col}] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>
  %l1_{k} = vector.fragment.load<lhs> %zl_v[%wrow1, {col}] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>
""")
            for x, l in (("g", "gl_v"), ("f", "fl_v")):
                t.append(f"""  %{x}0v_{k} = vector.load %{l}[%rc0, {col}] : view<64x72xf16> -> vector<16xf16>
  %{x}0f_{k} = vector.fragment<rhs> %{x}0v_{k} shape [%c16, %c16] : vector<16xf16>
  %{x}1v_{k} = vector.load %{l}[%rc1, {col}] : view<64x72xf16> -> vector<16xf16>
  %{x}1f_{k} = vector.fragment<rhs> %{x}1v_{k} shape [%c16, %c16] : vector<16xf16>
""")
                for i in "01":
                    for j in "01":
                        nm = f"%m{x}{i}{j}_{k}"
                        t.append(f"  {nm} = vector.mma %l{i}_{k}, %{x}{j}f_{k}, {acc[x + i + j]} : vector<16xf16>, vector<16xf16>, vector<8xf32>\n")
                        acc[x + i + j] = nm
    t.append(f"""  %av = buffer.view %a[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %mv = buffer.view %m[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %ov = buffer.view %out[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %ch0_raw = index.add %c_base, %rc0 : index
  %ch0 = index.assume %ch0_raw [range(%ch0_raw, 0, {H - 1})] : index
  %ch1_raw = index.add %c_base, %rc1 : index
  %ch1 = index.assume %ch1_raw [range(%ch1_raw, 0, {H - 1})] : index
  %rt0 = index.add %t_base, %wrow0 : index
  %rt1 = index.add %t_base, %wrow1 : index
""")
    for i in "01":
        for j in "01":
            t.append(f"  %tg{i}{j} = vector.tanhf<afn> {acc['g' + i + j]} : vector<8xf32>\n"
                     f"  %tf{i}{j} = vector.tanhf<afn> {acc['f' + i + j]} : vector<8xf32>\n"
                     f"  %kp{i}{j} = vector.subf %one8, %tf{i}{j} : vector<8xf32>\n")
    for i in "01":   # accumulator element e of row block i: token rt_i + lane / 16 + 2e, channel ch_j
        for e in range(8):
            k = f"{i}_{e}"
            t.append(f"""  %eo{k} = index.constant {2 * e} : index
  %ta{k} = index.add %rt{i}, %lhalf : index
  %tr{k} = index.add %ta{k}, %eo{k} : index
  %tin{k} = index.cmp ult, %tr{k}, %tokens : index
  scf.if %tin{k} {{
    %tk{k} = index.assume %tr{k} [lt(%tr{k}, %tokens)] : index
    %ec{k} = index.constant {e} : index
""")
            for j in "01":
                q = f"{j}_{k}"
                t.append(f"""    %xa{q} = view.load %av[%tk{k}, %ch{j}] : view<[%tokens]x{H}xf32> -> f32
    %xm{q} = view.load %mv[%tk{k}, %ch{j}] : view<[%tokens]x{H}xf32> -> f32
    %g{q} = vector.extract %tg{i}{j}[%ec{k}] : vector<8xf32> -> f32
    %p{q} = vector.extract %kp{i}{j}[%ec{k}] : vector<8xf32> -> f32
    %pa{q} = scalar.mulf %p{q}, %xa{q} : f32
    %y{q} = scalar.fmaf %g{q}, %xm{q}, %pa{q} : f32
    view.store %y{q}, %ov[%tk{k}, %ch{j}] : f32, view<[%tokens]x{H}xf32>
""")
            t.append("  }\n")
    t.append("  }\n  kernel.return\n}\n")
    return "".join(t)


def _tile_live(ok, tok, live):
    """A 64-token tile kernel's padding skip (gen_llm.live_row_skip for tiles): `live` = row `tok` (in range: `ok`) is
    live (%info word 2 != 0), %tile_live = any row of the workgroup's tile is."""
    return f"""  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %lv_word = view.load %iv[{tok}, 2] : view<[%tokens]x4xi32> -> i32
  %lv_dead = scalar.constant 0 : i32
  %lv_one = scalar.constant 1 : i32
  %lv_row = scalar.cmpi ne, %lv_word, %lv_dead : i32
  {live} = scalar.andi {ok}, %lv_row : i1
  %lv_i32 = scf.select {live}, %lv_one, %lv_dead : i32
  %lv_any = kernel.workgroup.reduce<addi> %lv_i32 : i32
  %tile_live = scalar.cmpi ne, %lv_any, %lv_dead : i32
"""


def proj_name(K, N):
    return f"g_ik_proj_bf16_k{K}_n{N}"


def proj_kernel(K, N):
    """y[t] = W x[t] for a narrow bf16 W ([N <= 32, K], the attention sink and dynamic-conv projections) over a prefill
    epoch, from x's GEMM operand (x16 rows and their [scale, inverse]): a WMMA tile of 64 tokens x 32 outputs per
    workgroup (4 waves of 16 tokens), x16 and W (as f16) staged through LDS 64 columns at a time, y = acc * inverse.
    The 4-token matvec re-read every activation block once per row group (0.46 ms per 24-row projection of 2.4k
    tokens), a wave per f32 token row re-read W once per token (0.29 ms)."""
    assert K % 64 == 0 and N <= 32
    KS, name = K // 64, proj_name(K, N)
    t = [f"""// {name}: y = W x, 64 tokens x 32 outputs per workgroup (WMMA)
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %t63 = index.add %tokens, %c63 : index
  %tiles = index.div %t63, %c64 : index
  kernel.launch.config workgroups(%tiles, %c1, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %x16: buffer, %scales: buffer, %w: buffer, %y: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tile = kernel.workgroup.id<x> : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, 127)] : index
  %sg_raw = kernel.subgroup.id : index
  %sg = index.assume %sg_raw [range(%sg_raw, 0, 3)] : index
  %lane_raw = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_raw [range(%lane_raw, 0, 31)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c48 = index.constant 48 : index
  %c64 = index.constant 64 : index
  %cks = index.constant {KS} : index
  %cN = index.constant {N} : index
  %zero = index.constant 0 : offset
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %zero16h = vector.splatf 0.0 : vector<16xf16>
  %zero32h = vector.splatf 0.0 : vector<32xf16>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %tok_base = index.mul %tile, %c64 : index
  %xr = index.div %tid, %c2 : index
  %xh = index.rem %tid, %c2 : index
  %xc = index.mul %xh, %c32 : index
  %xt_raw = index.add %tok_base, %xr : index
  %x_in = index.cmp ult, %xt_raw, %tokens : index
  %xt_cl = scf.select %x_in, %xt_raw, %c0 : index
  %xt = index.assume %xt_cl [lt(%xt_cl, %tokens)] : index
{_tile_live("%x_in", "%xt", "%x_ok")}  scf.if %tile_live {{
  %xv = buffer.view %x16[%zero] : buffer -> view<[%tokens]x{KS}x2x32xf16>
  %sv = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>
  %wv = buffer.view %w[%zero] : buffer -> view<{N}x{KS}x4x16xbf16>
  %ov = buffer.view %y[%zero] : buffer -> view<[%tokens]x{N}xf32>
  %xl_sz = index.constant 9216 : offset
  %wl_sz = index.constant 4608 : offset
  %x_lds = buffer.alloca<workgroup> align(16) %xl_sz : buffer
  %w_lds = buffer.alloca<workgroup> align(16) %wl_sz : buffer
  %xl_v = buffer.view %x_lds[%zero] : buffer -> view<64x72xf16>
  %wl_v = buffer.view %w_lds[%zero] : buffer -> view<32x72xf16>
  %wr = index.div %tid, %c4 : index
  %wq = index.rem %tid, %c4 : index
  %wc = index.mul %wq, %c16 : index
  %wr_ok = index.cmp ult, %wr, %cN : index
  %wr_cl = scf.select %wr_ok, %wr, %c0 : index
  %wr_b = index.assume %wr_cl [lt(%wr_cl, {N})] : index
  %wrow = index.mul %sg, %c16 : index
  %lcol = index.rem %lane, %c16 : index
  %lhalf = index.div %lane, %c16 : index
  %lcol16 = index.add %lcol, %c16 : index
  %a0, %a1 = scf.for %ks = [%c0 to %cks step %c1](%acc0 = %init : vector<8xf32>, %acc1 = %init : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>) {{
    %kb = index.assume %ks [range(%ks, 0, {KS - 1})] : index
    %xh32 = scf.if %x_ok -> (vector<32xf16>) {{
      %xr32 = vector.load %xv[%xt, %kb, %xh, %c0] : view<[%tokens]x{KS}x2x32xf16> -> vector<32xf16>
      scf.yield %xr32 : vector<32xf16>
    }} else {{
      scf.yield %zero32h : vector<32xf16>
    }}
    vector.store %xh32, %xl_v[%xr, %xc] : vector<32xf16>, view<64x72xf16>
    %wh16 = scf.if %wr_ok -> (vector<16xf16>) {{
      %wb16 = vector.load %wv[%wr_b, %kb, %wq, %c0] : view<{N}x{KS}x4x16xbf16> -> vector<16xbf16>
      %wf16 = vector.extf %wb16 : vector<16xbf16> to vector<16xf32>
      %wh = vector.fptrunc %wf16 : vector<16xf32> to vector<16xf16>
      scf.yield %wh : vector<16xf16>
    }} else {{
      scf.yield %zero16h : vector<16xf16>
    }}
    vector.store %wh16, %wl_v[%wr, %wc] : vector<16xf16>, view<32x72xf16>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
"""]
    a0, a1 = "%acc0", "%acc1"
    for s, col in enumerate(("%c0", "%c16", "%c32", "%c48")):
        t.append(f"""    %lx_{s} = vector.fragment.load<lhs> %xl_v[%wrow, {col}] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>
    %w0v_{s} = vector.load %wl_v[%lcol, {col}] : view<32x72xf16> -> vector<16xf16>
    %w0f_{s} = vector.fragment<rhs> %w0v_{s} shape [%c16, %c16] : vector<16xf16>
    %w1v_{s} = vector.load %wl_v[%lcol16, {col}] : view<32x72xf16> -> vector<16xf16>
    %w1f_{s} = vector.fragment<rhs> %w1v_{s} shape [%c16, %c16] : vector<16xf16>
    %m0_{s} = vector.mma %lx_{s}, %w0f_{s}, {a0} : vector<16xf16>, vector<16xf16>, vector<8xf32>
    %m1_{s} = vector.mma %lx_{s}, %w1f_{s}, {a1} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
        a0, a1 = f"%m0_{s}", f"%m1_{s}"
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {a0}, {a1} : vector<8xf32>, vector<8xf32>
  }}
  %rt = index.add %tok_base, %wrow : index
  %rl = index.add %rt, %lhalf : index
  %c0_ok = index.cmp ult, %lcol, %cN : index
  %c1_ok = index.cmp ult, %lcol16, %cN : index
  %c0_cl = scf.select %c0_ok, %lcol, %c0 : index
  %c1_cl = scf.select %c1_ok, %lcol16, %c0 : index
  %c0_b = index.assume %c0_cl [lt(%c0_cl, {N})] : index
  %c1_b = index.assume %c1_cl [lt(%c1_cl, {N})] : index
""")
    for e in range(8):   # accumulator element e: token row 2e + lane / 16, output column lane % 16 (+ 16)
        t.append(f"""  %eo{e} = index.constant {2 * e} : index
  %tr{e} = index.add %rl, %eo{e} : index
  %tin{e} = index.cmp ult, %tr{e}, %tokens : index
  scf.if %tin{e} {{
    %tk{e} = index.assume %tr{e} [lt(%tr{e}, %tokens)] : index
    %inv{e} = view.load %sv[%tk{e}, %c1] : view<[%tokens]x2xf32> -> f32
    %ec{e} = index.constant {e} : index
    %v0_{e} = vector.extract %a0[%ec{e}] : vector<8xf32> -> f32
    %v1_{e} = vector.extract %a1[%ec{e}] : vector<8xf32> -> f32
    %s0_{e} = scalar.mulf %v0_{e}, %inv{e} : f32
    %s1_{e} = scalar.mulf %v1_{e}, %inv{e} : f32
    scf.if %c0_ok {{
      view.store %s0_{e}, %ov[%tk{e}, %c0_b] : f32, view<[%tokens]x{N}xf32>
    }}
    scf.if %c1_ok {{
      view.store %s1_{e}, %ov[%tk{e}, %c1_b] : f32, view<[%tokens]x{N}xf32>
    }}
  }}
""")
    t.append("  }\n  kernel.return\n}\n")
    return "".join(t)


def _ln(x, p):
    """%{p}ln = ln(x) for a normal positive f32 x: exponent * ln 2 + 2 atanh((m - 1)/(m + 1)), m in [1, 2)."""
    coef = [2.0 / (2 * k + 1) for k in range(7)]
    t = f"""  %{p}b = scalar.bitcast {x} : f32 to i32
  %{p}c23 = scalar.constant 23 : i32
  %{p}c127 = scalar.constant 127 : i32
  %{p}mm = scalar.constant 8388607 : i32
  %{p}one_bits = scalar.constant 1065353216 : i32
  %{p}eb = scalar.shrui %{p}b, %{p}c23 : i32
  %{p}ei = scalar.subi %{p}eb, %{p}c127 : i32
  %{p}ef = scalar.sitofp %{p}ei : i32 to f32
  %{p}mb = scalar.andi %{p}b, %{p}mm : i32
  %{p}m1 = scalar.ori %{p}mb, %{p}one_bits : i32
  %{p}m = scalar.bitcast %{p}m1 : i32 to f32
  %{p}one = scalar.constant 1.0 : f32
  %{p}num = scalar.subf %{p}m, %{p}one : f32
  %{p}den = scalar.addf %{p}m, %{p}one : f32
  %{p}s = scalar.divf %{p}num, %{p}den : f32
  %{p}s2 = scalar.mulf %{p}s, %{p}s : f32
  %{p}k6 = scalar.constant {coef[6]!r} : f32
"""
    prev = f"%{p}k6"
    for k in range(5, -1, -1):
        t += f"  %{p}k{k} = scalar.constant {coef[k]!r} : f32\n  %{p}h{k} = scalar.fmaf {prev}, %{p}s2, %{p}k{k} : f32\n"
        prev = f"%{p}h{k}"
    t += f"""  %{p}poly = scalar.mulf {prev}, %{p}s : f32
  %{p}ln2 = scalar.constant 0.6931471805599453 : f32
  %{p}ln = scalar.fmaf %{p}ef, %{p}ln2, %{p}poly : f32
"""
    return t


def qr_kernel(G, tau):
    """Clip the queries (per channel attn_q_clip, then L2 norm <= qk_clip per head) and the relative-position
    projections R (attn_rel_clip, <= relative_clip); full-attention layers (tau) multiply both by
    1 + alpha ln(max(1, (pos + 1) / floor)). In place."""
    QH, D, NR = G["QH"], G["D"], G["nrel"]
    DL = D // 32
    name = "g_ik_qr" + ("_tau" if tau else "")
    t = [f"// {name}: query / relative-projection clip" + (" and log-position scale" if tau else "") + "\n",
         _def(name, "%info: buffer, %q: buffer, %r: buffer, %qclip: buffer, %rclip: buffer") + TOKEN_HEAD + f"""  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %c8 = index.constant 8 : index
  %cqh = index.constant {QH} : index
  %one_f = scalar.constant 1.0 : f32
  %tiny = scalar.constant 1.0e-06 : f32
  %qthr = scalar.constant {float(G['qk_clip'])!r} : f32
  %rthr = scalar.constant {float(G['rel_clip'])!r} : f32
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %qc_view = buffer.view %qclip[%zero] : buffer -> view<{QH}x{D}xf32>
  %r_view = buffer.view %r[%zero] : buffer -> view<[%tokens]x{QH}x{NR}xf32>
  %rc_view = buffer.view %rclip[%zero] : buffer -> view<{QH}x{NR}xf32>
  %rlast = index.constant {NR - 1} : index
  %cnr = index.constant {NR} : index
  %ri_c = index.min %lane, %rlast : index
  %ri = index.assume %ri_c [range(%ri_c, 0, {NR - 1})] : index
  %r_on = index.cmp ult, %lane, %cnr : index
"""]
    if tau:
        t.append(f"""  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %pos32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
  %c0_i32 = scalar.constant 0 : i32
  %pos_low = scalar.maxsi %pos32, %c0_i32 : i32
  %pos_f = scalar.sitofp %pos_low : i32 to f32
  %pos1 = scalar.addf %pos_f, %one_f : f32
  %inv_floor = scalar.constant {1.0 / G['log_floor']!r} : f32
  %ratio = scalar.mulf %pos1, %inv_floor : f32
  %ratio1 = scalar.maxnumf %ratio, %one_f : f32
""" + _ln("%ratio1", "lg_") + f"""  %alpha = scalar.constant {float(G['log_alpha'])!r} : f32
  %tau = scalar.fmaf %lg_ln, %alpha, %one_f : f32
""")
    t.append("  scf.for %head = [%wave to %cqh step %c8] {\n"
             f"    %h = index.assume %head [range(%head, 0, {QH - 1})] : index\n")
    for j in range(DL):
        t.append(f"""    %dc{j} = index.constant {32 * j} : index
    %d{j} = index.add %lane, %dc{j} : index
    %qv{j} = view.load %q_view[%token, %h, %d{j}] : view<[%tokens]x{QH}x{D}xf32> -> f32
    %qw{j} = view.load %qc_view[%h, %d{j}] : view<{QH}x{D}xf32> -> f32
    %qx{j} = scalar.mulf %qv{j}, %qw{j} : f32
""")
    t.append("    %qs0 = scalar.mulf %qx0, %qx0 : f32\n" + "".join(f"    %qs{j} = scalar.fmaf %qx{j}, %qx{j}, %qs{j - 1} : f32\n" for j in range(1, DL)))
    t.append(f"""    %qss = kernel.subgroup.reduce<addf> %qs{DL - 1} : f32
    %qn0 = scalar.sqrtf %qss : f32
    %qn = scalar.addf %qn0, %tiny : f32
    %qf0 = scalar.divf %qthr, %qn : f32
    %qf1 = scalar.minnumf %qf0, %one_f : f32
    %qf = scalar.maxnumf %qf1, %zero_f : f32
""")
    for j in range(DL):
        t.append(f"    %qy{j} = scalar.mulf %qx{j}, %qf : f32\n")
        if tau:
            t.append(f"    %qz{j} = scalar.mulf %qy{j}, %tau : f32\n")
        t.append(f"    view.store %q{'z' if tau else 'y'}{j}, %q_view[%token, %h, %d{j}] : f32, view<[%tokens]x{QH}x{D}xf32>\n")
    t.append(f"""    %rv = view.load %r_view[%token, %h, %ri] : view<[%tokens]x{QH}x{NR}xf32> -> f32
    %rw = view.load %rc_view[%h, %ri] : view<{QH}x{NR}xf32> -> f32
    %rx0 = scalar.mulf %rv, %rw : f32
    %rx = scf.select %r_on, %rx0, %zero_f : f32
    %rsq = scalar.mulf %rx, %rx : f32
    %rss = kernel.subgroup.reduce<addf> %rsq : f32
    %rn0 = scalar.sqrtf %rss : f32
    %rn = scalar.addf %rn0, %tiny : f32
    %rf0 = scalar.divf %rthr, %rn : f32
    %rf1 = scalar.minnumf %rf0, %one_f : f32
    %rf = scalar.maxnumf %rf1, %zero_f : f32
    %ry = scalar.mulf %rx, %rf : f32
""" + ("    %rz = scalar.mulf %ry, %tau : f32\n" if tau else "") + f"""    scf.if %r_on {{
      view.store %r{'z' if tau else 'y'}, %r_view[%token, %h, %ri] : f32, view<[%tokens]x{QH}x{NR}xf32>
    }}
  }}
  kernel.return
}}
""")
    return "".join(t)


def _taps(G, src_view, width, ch, choff, p, ind):
    """%{p}x{b} (b = 0..K-1) = the conv input b steps before the token at channel %ch (of a `width`-channel raw
    projection): the span's own rows, else the reader slot's history row (K-1-b)+rel at state channel choff + ch,
    zeros at position 0. choff: a constant or an index SSA name."""
    K, C = G["K"], G["C"]
    t = f"{ind}%{p}x0 = view.load {src_view}[%token, {ch}] : view<[%tokens]x{width}xf32> -> f32\n"
    if isinstance(choff, str):
        t += f"{ind}%{p}hc_raw = index.add {ch}, {choff} : index\n"
    else:
        t += f"{ind}%{p}hc_off = index.constant {choff} : index\n{ind}%{p}hc_raw = index.add {ch}, %{p}hc_off : index\n"
    t += f"{ind}%{p}hc = index.assume %{p}hc_raw [range(%{p}hc_raw, 0, {C - 1})] : index\n"
    for b in range(1, K):
        t += f"""{ind}%{p}hr{b} = index.cmp uge, %rel, %cb{b} : index
{ind}%{p}ht{b} = index.cmp uge, %token, %cb{b} : index
{ind}%{p}hs{b} = scalar.andi %{p}hr{b}, %{p}ht{b} : i1
{ind}%{p}x{b} = scf.if %{p}hs{b} -> (f32) {{
{ind}  %{p}src{b} = index.sub %token, %cb{b} : index
{ind}  %{p}bs{b} = index.assume %{p}src{b} [lt(%{p}src{b}, %tokens)] : index
{ind}  %{p}own{b} = view.load {src_view}[%{p}bs{b}, {ch}] : view<[%tokens]x{width}xf32> -> f32
{ind}  scf.yield %{p}own{b} : f32
{ind}}} else {{
{ind}  %{p}old{b} = scf.if %fresh -> (f32) {{
{ind}    scf.yield %zero_f : f32
{ind}  }} else {{
{ind}    %{p}hk{b}a = index.add %rel, %ck{K - 1 - b} : index
{ind}    %{p}hk{b} = index.assume %{p}hk{b}a [range(%{p}hk{b}a, 0, {K - 2})] : index
{ind}    %{p}hv{b} = view.load %hist[%{p}hk{b}, %{p}hc] : view<{K - 1}x{C}xf32> -> f32
{ind}    scf.yield %{p}hv{b} : f32
{ind}  }}
{ind}  scf.yield %{p}old{b} : f32
{ind}}}
"""
    return t


def _conv(G, wview, width, ch, p, ind, dyn=None):
    """%{p}y = (x0 + sum_j w[ch, j] x_{K-1-j} [+ sum_lag tap_lag x_lag]) / sqrt((dyn ? 2 : 1) K + 1) from %{p}x*."""
    K = G["K"]
    t = ""
    prev = None
    for j in range(K):
        t += f"{ind}%{p}w{j} = view.load {wview}[{ch}, {j}] : view<{width}x{K}xf32> -> f32\n"
        t += (f"{ind}%{p}a{j} = scalar.mulf %{p}w{j}, %{p}x{K - 1 - j} : f32\n" if prev is None else
              f"{ind}%{p}a{j} = scalar.fmaf %{p}w{j}, %{p}x{K - 1 - j}, {prev} : f32\n")
        prev = f"%{p}a{j}"
    if dyn:
        for lag in range(K):
            t += f"{ind}%{p}dt{lag} = view.load {dyn[0]}[%token, {dyn[1]}, {lag}] : {dyn[2]} -> f32\n"
            t += f"{ind}%{p}dd{lag} = scalar.fmaf %{p}dt{lag}, %{p}x{lag}, {prev} : f32\n"
            prev = f"%{p}dd{lag}"
    t += (f"{ind}%{p}sum = scalar.addf %{p}x0, {prev} : f32\n"
          f"{ind}%{p}isq = scalar.constant {1.0 / math.sqrt((2 if dyn else 1) * K + 1)!r} : f32\n"
          f"{ind}%{p}y = scalar.mulf %{p}sum, %{p}isq : f32\n")
    return t


def _slot_head(G):
    """Span, slot and relative position of %token (needs %live, %info_view, %spans, %layer)."""
    K = G["K"]
    return f"""    %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %sp_active, %sp_length, %start32, %sp_row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant {G['layer_bytes']} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %sp_row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %hist = buffer.view %arena[%reader] : buffer -> view<{K - 1}x{G['C']}xf32>
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
""" + "".join(f"    %cb{b} = index.constant {b} : index\n" for b in range(1, K)) + "".join(
        f"    %ck{k} = index.constant {k} : index\n" for k in range(K - 1))


def kv_kernel(G, eps, dyn, pos_bytes):
    """K and V of one visit: the causal conv (+ input-dependent taps on full-attention layers: dk/dv, one tap per KV
    head and lag), then K clipped to L2 norm <= qk_clip per head and V RMS-normalized per head, stored as F16 into
    the visit's KV planes at the token's (row, position)."""
    KVH, D, KD, K = G["KVH"], G["D"], G["KD"], G["K"]
    DL = D // 32
    name = "g_ik_kv" + ("_dyn" if dyn else "")
    params = ("%spans_arg: index, %layer_arg: index, %context_arg: index, %pool_arg: index, %metadata: buffer, %info: buffer, "
              "%origins: buffer, %arena: buffer, %kraw: buffer, %vraw: buffer, %kconv: buffer, %vconv: buffer"
              + (", %dk: buffer, %dv: buffer" if dyn else ""))
    t = [f"// {name}: K/V short conv" + (" with input-dependent taps" if dyn else "") + ", K clip, V norm, F16 KV store\n",
         _def(name, params) + TOKEN_HEAD + f"""  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {G['visits'] - 1})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {KVH - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %c2 = index.constant 2 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c0_i32 = scalar.constant 0 : i32
  %one_f = scalar.constant 1.0 : f32
  %tiny = scalar.constant 1.0e-06 : f32
  %kthr = scalar.constant {float(G['qk_clip'])!r} : f32
  %eps = scalar.constant {eps!r} : f32
  %dims = scalar.constant {float(D)!r} : f32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {{
""" + _slot_head(G) + f"""    %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
    %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_bound : i32 to index
    %pos_low = scalar.maxsi %pos32, %c0_i32 : i32
    %pos_bound = scalar.assume %pos_low [range(%pos_low, 0, 262143)] : i32
    %position = index.cast %pos_bound : i32 to index
    %padded = index.add %context, %c15 : index
    %blocks = index.div %padded, %c16 : index
    %k_plane = index.mul %layer, %c2 : index
    %k_offset = func.call @g_kv_offset(%origins, %row, %position, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %position_bytes_v = index.constant {pos_bytes} : offset
    %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
    %v_offset = index.add %k_offset, %plane_stride : offset
    %k_cache = buffer.view %arena[%k_offset] : buffer -> view<{KVH}x{D}xf16>
    %v_cache = buffer.view %arena[%v_offset] : buffer -> view<{KVH}x{D}xf16>
    %kr_view = buffer.view %kraw[%zero] : buffer -> view<[%tokens]x{KD}xf32>
    %vr_view = buffer.view %vraw[%zero] : buffer -> view<[%tokens]x{KD}xf32>
    %kc_view = buffer.view %kconv[%zero] : buffer -> view<{KD}x{K}xf32>
    %vc_view = buffer.view %vconv[%zero] : buffer -> view<{KD}x{K}xf32>
    %chead = index.constant {D} : index
    %head_base = index.mul %wave, %chead : index
"""]
    if dyn:
        t.append(f"""    %dk_view = buffer.view %dk[%zero] : buffer -> view<[%tokens]x{KVH}x{K}xf32>
    %dv_view = buffer.view %dv[%zero] : buffer -> view<[%tokens]x{KVH}x{K}xf32>
""")
    for u, (raw, wv, choff) in enumerate((("%kr_view", "%kc_view", G["CH_K"]), ("%vr_view", "%vc_view", G["CH_V"]))):
        pre = "k" if u == 0 else "v"
        for j in range(DL):
            p = f"{pre}{j}_"
            t.append(f"""    %{p}dc = index.constant {32 * j} : index
    %{p}dl = index.add %lane, %{p}dc : index
    %{p}d = index.assume %{p}dl [range(%{p}dl, 0, {D - 1})] : index
    %{p}chr = index.add %head_base, %{p}d : index
    %{p}ch = index.assume %{p}chr [range(%{p}chr, 0, {KD - 1})] : index
""")
            t.append(_taps(G, raw, KD, f"%{p}ch", choff, p, "    "))
            dview = (f"%d{pre}_view", "%wave", f"view<[%tokens]x{KVH}x{K}xf32>") if dyn else None
            t.append(_conv(G, wv, KD, f"%{p}ch", p, "    ", dview))
        ys = [f"%{pre}{j}_y" for j in range(DL)]
        t.append(f"    %{pre}s0 = scalar.mulf {ys[0]}, {ys[0]} : f32\n" + "".join(
            f"    %{pre}s{j} = scalar.fmaf {ys[j]}, {ys[j]}, %{pre}s{j - 1} : f32\n" for j in range(1, DL)))
        t.append(f"    %{pre}ss = kernel.subgroup.reduce<addf> %{pre}s{DL - 1} : f32\n")
        if u == 0:
            t.append("""    %kn0 = scalar.sqrtf %kss : f32
    %kn = scalar.addf %kn0, %tiny : f32
    %kf0 = scalar.divf %kthr, %kn : f32
    %kf1 = scalar.minnumf %kf0, %one_f : f32
    %kfac = scalar.maxnumf %kf1, %zero_f : f32
""")
        else:
            t.append("""    %vmean = scalar.divf %vss, %dims : f32
    %vst = scalar.addf %vmean, %eps : f32
    %vfac = scalar.rsqrtf %vst : f32
""")
        cache = "%k_cache" if u == 0 else "%v_cache"
        for j in range(DL):
            t.append(f"""    %{pre}o{j} = scalar.mulf {ys[j]}, %{pre}fac : f32
    %{pre}h{j} = scalar.fptrunc %{pre}o{j} : f32 to f16
    view.store %{pre}h{j}, {cache}[%wave, %{pre}{j}_d] : f16, view<{KVH}x{D}xf16>
""")
    t.append("  }\n  kernel.return\n}\n")
    return "".join(t)


def attn_kernel(G, swa, pos_bytes, allred_setup, allreduce, rest=False, q8=False):
    """One workgroup per (token, query head); wave w scores keys in 8-key blocks w, w+8, ... of [lo, position]:
    s = q . k / sqrt(D) + sum_r rel_bias[d, r] R[head, r] (d = position - key < extent; SWA: keys with d >= window
    masked), online softmax per wave, then the waves combine with the head's sink logit t:
    o = sum exp(s) v / (exp(t) + sum exp(s)), times sigmoid(gate).
    rest: only the tokens outside uniform tiles (the rest of g_ik_attn_t's step).
    q8: also the int8 copy of o into %outq (g_quant_q8's layout and arithmetic; a quant group is one wave's 32 dims)."""
    QH, KVH, D, NR, EXT = G["QH"], G["KVH"], G["D"], G["nrel"], G["extent"]
    G_ = QH // KVH
    U = 8
    assert not (q8 and rest) and D % 32 == 0
    name = "g_ik_attn" + ("_swa" if swa else "") + ("_rest" if rest else "") + ("_q8" if q8 else "")
    params = ("%layer_arg: index, %context_arg: index, %pool_arg: index, %q: buffer, %r: buffer, %sink: buffer, %gate: buffer, "
              "%relb: buffer, %info: buffer, %origins: buffer, %arena: buffer, %out: buffer" + (", %outq: buffer" if q8 else ""))
    t = [f"// {name}: relative-bias attention with sinks and output gate" + (" (sliding window)" if swa else "") + "\n",
         _def(name, params, QH) + TOKEN_HEAD + f"""  %layer = index.assume %layer_arg [range(%layer_arg, 0, {G['visits'] - 1})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %c0_i32 = scalar.constant 0 : i32
  %neg_big = scalar.constant -1.0e+30 : f32
  %zero4 = vector.splat %zero_f : vector<4xf32>
{allred_setup}  %cg = index.constant {G_} : index
  %kvh_v = index.div %head, %cg : index
  %kvh = index.assume %kvh_v [range(%kvh_v, 0, {KVH - 1})] : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
  %pos32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
""" + (f"""  %live_t = scalar.cmpi ne, %live32, %c0_i32 : i32
  %c_tq = index.constant {TQ} : index
  %own_tile = index.div %token, %c_tq : index
""" + _tile_uniform("%own_tile") + """  %true_c = scalar.constant true : i1
  %tiled = scalar.xori %tile_uniform, %true_c : i1
  %live = scalar.andi %live_t, %tiled : i1
""" if rest else "  %live = scalar.cmpi ne, %live32, %c0_i32 : i32\n") + f"""  %mf, %lf, %af = scf.if %live -> (f32, f32, vector<4xf32>) {{
    %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_bound : i32 to index
    %pos_low = scalar.maxsi %pos32, %c0_i32 : i32
    %pos_bound = scalar.assume %pos_low [range(%pos_low, 0, 262143)] : i32
    %position = index.cast %pos_bound : i32 to index
    %padded = index.add %context, %c15 : index
    %blocks = index.div %padded, %c16 : index
    %k_plane = index.mul %layer, %c2 : index
    %position_bytes_v = index.constant {pos_bytes} : offset
    %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
    %hi = index.add %position, %c1 : index
"""]
    if swa:
        t.append(f"""    %cwin = index.constant {G['window'] - 1} : index
    %lo_m = index.max %position, %cwin : index
    %lo = index.sub %lo_m, %cwin : index
""")
    else:
        t.append("    %lo = index.constant 0 : index\n")
    t.append(f"""    %lo_q = index.div %lo, %c8 : index
    %lo_al = index.mul %lo_q, %c8 : index
    %wofs = index.mul %wave, %c8 : index
    %start = index.add %lo_al, %wofs : index
    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
    %q_raw = vector.load %q_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x4xf32> -> vector<4xf32>
    %scale = scalar.constant {1.0 / math.sqrt(D)!r} : f32
    %scale_v = vector.splat %scale : vector<4xf32>
    %q4 = vector.mulf %q_raw, %scale_v : vector<4xf32>
    %r_view = buffer.view %r[%zero] : buffer -> view<[%tokens]x{QH}x{NR}xf32>
    %rlast = index.constant {NR - 1} : index
    %cnr = index.constant {NR} : index
    %ri_c = index.min %lane, %rlast : index
    %ri = index.assume %ri_c [range(%ri_c, 0, {NR - 1})] : index
    %r_on = index.cmp ult, %lane, %cnr : index
    %r_ld = view.load %r_view[%token, %head, %ri] : view<[%tokens]x{QH}x{NR}xf32> -> f32
    %r_l = scf.select %r_on, %r_ld, %zero_f : f32
    %rb_view = buffer.view %relb[%zero] : buffer -> view<{EXT}x{NR}xf32>
    %cext = index.constant {EXT} : index
    %clast_d = index.constant {EXT - 1} : index
    %res_m, %res_l, %res_a = scf.for %j = [%start to %hi step %c64](%m = %neg_big : f32, %l = %zero_f : f32, %acc = %zero4 : vector<4xf32>) -> (f32, f32, vector<4xf32>) {{
      %kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
""")
    for i in range(U):
        t.append(f"""      %ci{i} = index.constant {i} : index
      %key{i} = index.add %j, %ci{i} : index
      %okl{i} = index.cmp uge, %key{i}, %lo : index
      %okh{i} = index.cmp ult, %key{i}, %hi : index
      %ok{i} = scalar.andi %okl{i}, %okh{i} : i1
      %kd{i} = index.constant {i * pos_bytes} : offset
      %ko{i} = index.add %kb_off, %kd{i} : offset
      %kc{i} = buffer.view %arena[%ko{i}] : buffer -> view<{KVH}x32x4xf16>
      %kh{i} = vector.load %kc{i}[%kvh, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %vo{i} = index.add %ko{i}, %plane_stride : offset
      %vc{i} = buffer.view %arena[%vo{i}] : buffer -> view<{KVH}x32x4xf16>
      %vh{i} = vector.load %vc{i}[%kvh, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %k{i} = vector.extf %kh{i} : vector<4xf16> to vector<4xf32>
      %vr{i} = vector.extf %vh{i} : vector<4xf16> to vector<4xf32>
      %v{i} = scf.select %ok{i}, %vr{i}, %zero4 : vector<4xf32>
      %prod{i} = vector.mulf %q4, %k{i} : vector<4xf32>
      %qk{i} = vector.reduce<addf> %prod{i}, %zero_f : vector<4xf32>, f32
      %kmin{i} = index.min %key{i}, %position : index
      %dist{i} = index.sub %position, %kmin{i} : index
      %near{i} = index.cmp ult, %dist{i}, %cext : index
      %dcl{i} = index.min %dist{i}, %clast_d : index
      %db{i} = index.assume %dcl{i} [range(%dcl{i}, 0, {EXT - 1})] : index
      %rbv{i} = view.load %rb_view[%db{i}, %ri] : view<{EXT}x{NR}xf32> -> f32
      %bt{i} = scalar.mulf %rbv{i}, %r_l : f32
      %bs{i} = scf.select %near{i}, %bt{i}, %zero_f : f32
      %part{i} = scalar.addf %qk{i}, %bs{i} : f32
""")
    t.append(allreduce([f"%part{i}" for i in range(U)], "ar_", [f"%sr{i}" for i in range(U)]))
    for i in range(U):
        t.append(f"      %s{i} = scf.select %ok{i}, %sr{i}, %neg_big : f32\n")
    prev = "%m"
    for i in range(U):
        t.append(f"      %mx{i} = scalar.maxnumf {prev}, %s{i} : f32\n")
        prev = f"%mx{i}"
    t.append(f"""      %m_shift = scalar.subf %m, {prev} : f32
      %alpha = scalar.expf<afn> %m_shift : f32
      %l_scaled = scalar.mulf %l, %alpha : f32
      %alpha_v = vector.splat %alpha : vector<4xf32>
      %acc_s = vector.mulf %acc, %alpha_v : vector<4xf32>
""")
    pl, pa = "%l_scaled", "%acc_s"
    for i in range(U):
        t.append(f"""      %e{i} = scalar.subf %s{i}, {prev} : f32
      %p{i} = scalar.expf<afn> %e{i} : f32
      %la{i} = scalar.addf {pl}, %p{i} : f32
      %pv{i} = vector.splat %p{i} : vector<4xf32>
      %aa{i} = vector.fmaf %pv{i}, %v{i}, {pa} : vector<4xf32>
""")
        pl, pa = f"%la{i}", f"%aa{i}"
    t.append(f"""      scf.yield {prev}, {pl}, {pa} : f32, f32, vector<4xf32>
    }}
    scf.yield %res_m, %res_l, %res_a : f32, f32, vector<4xf32>
  }} else {{
    scf.yield %neg_big, %zero_f, %zero4 : f32, f32, vector<4xf32>
  }}
  %ml_bytes = index.constant 64 : offset
  %ml_buf = buffer.alloca<workgroup> align(16) %ml_bytes : buffer
  %acc_bytes = index.constant {8 * D * 4} : offset
  %acc_buf = buffer.alloca<workgroup> align(16) %acc_bytes : buffer
  %ml_v = buffer.view %ml_buf[%zero] : buffer -> view<8x2xf32>
  %acc_w = buffer.view %acc_buf[%zero] : buffer -> view<8x32x4xf32>
  %acc_r = buffer.view %acc_buf[%zero] : buffer -> view<8x{D}xf32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    view.store %mf, %ml_v[%wave, 0] : f32, view<8x2xf32>
    view.store %lf, %ml_v[%wave, 1] : f32, view<8x2xf32>
  }}
  vector.store %af, %acc_w[%wave, %lane, %c0] : vector<4xf32>, view<8x32x4xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %cd = index.constant {D} : index
{"  %d_in = index.cmp ult, %workitem, %cd : index" + chr(10) + "  %d_on = scalar.andi %d_in, %tiled : i1" if rest else "  %d_on = index.cmp ult, %workitem, %cd : index"}
  scf.if %d_on {{
    %dd = index.assume %workitem [range(%workitem, 0, {D - 1})] : index
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
    %o_val = scf.if %live -> (f32) {{
      %sink_view = buffer.view %sink[%zero] : buffer -> view<[%tokens]x{QH}xf32>
      %tsink = view.load %sink_view[%token, %head] : view<[%tokens]x{QH}xf32> -> f32
""")
    prev = "%tsink"
    for w in range(8):
        t.append(f"""      %mw{w} = view.load %ml_v[{w}, 0] : view<8x2xf32> -> f32
      %lw{w} = view.load %ml_v[{w}, 1] : view<8x2xf32> -> f32
      %aw{w} = view.load %acc_r[{w}, %dd] : view<8x{D}xf32> -> f32
      %mm{w} = scalar.maxnumf {prev}, %mw{w} : f32
""")
        prev = f"%mm{w}"
    t.append(f"""      %ts = scalar.subf %tsink, {prev} : f32
      %te = scalar.expf<afn> %ts : f32
""")
    pl, po = "%te", "%zero_f"
    for w in range(8):
        t.append(f"""      %ws{w} = scalar.subf %mw{w}, {prev} : f32
      %we{w} = scalar.expf<afn> %ws{w} : f32
      %ll{w} = scalar.fmaf %lw{w}, %we{w}, {pl} : f32
      %oo{w} = scalar.fmaf %aw{w}, %we{w}, {po} : f32
""")
        pl, po = f"%ll{w}", f"%oo{w}"
    t.append(f"""      %att = scalar.divf {po}, {pl} : f32
      %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
      %gl = view.load %gate_view[%token, %head, %dd] : view<[%tokens]x{QH}x{D}xf32> -> f32
      %gs = scalar.logisticf<afn> %gl : f32
      %gated = scalar.mulf %att, %gs : f32
      scf.yield %gated : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %o_val, %out_view[%token, %head, %dd] : f32, view<[%tokens]x{QH}x{D}xf32>
""")
    if q8:
        NG = QH * D // 32
        t.append(f"""    %qa = scalar.absf %o_val : f32
    %qamax = kernel.subgroup.reduce<maxnumf> %qa : f32
    %qc127 = scalar.constant 127.0 : f32
    %qd = scalar.divf %qamax, %qc127 : f32
    %qnz = scalar.cmpf one, %qamax, %zero_f : f32
    %qsc = scalar.divf %o_val, %qd : f32
    %qrd = scalar.roundf %qsc : f32
    %qrs = scf.select %qnz, %qrd, %zero_f : f32
    %qsum = kernel.subgroup.reduce<addf> %qrs : f32
    %qi = scalar.fptosi %qrs : f32 to i8
    %qdg = index.constant {D // 32} : index
    %qhg = index.mul %head, %qdg : index
    %qg_v = index.add %qhg, %wave : index
    %qg = index.assume %qg_v [range(%qg_v, 0, {NG - 1})] : index
    %qov = buffer.view %outq[%zero] : buffer -> view<[%tokens]x{NG}x32xi8>
    view.store %qi, %qov[%token, %qg, %lane] : i8, view<[%tokens]x{NG}x32xi8>
    scf.if %first {{
      %qmb = index.constant {QH * D} : offset
      %qmo = index.scale %tokens, %qmb : index, offset -> offset
      %qmv = buffer.view %outq[%qmo] : buffer -> view<[%tokens]x{NG}x2xf32>
      %qdh = scalar.fptrunc %qd : f32 to f16
      %qda = scalar.extf %qdh : f16 to f32
      view.store %qda, %qmv[%token, %qg, %c0] : f32, view<[%tokens]x{NG}x2xf32>
      view.store %qsum, %qmv[%token, %qg, %c1] : f32, view<[%tokens]x{NG}x2xf32>
    }}
""")
    t.append("""  }
  kernel.return
}
""")
    return "".join(t)


TQ = 32   # query tokens per tile of the tiled attention


def _tile_uniform(tile):
    """%tile_uniform: the tokens [TQ tile, TQ tile + TQ) present in the step are live, of one row and at consecutive
    positions (a prefill run), so g_ik_attn_t computes them. Needs %info_view, %tokens, %workitem (all 256 threads)."""
    return f"""  %ut_c32 = index.constant {TQ} : index
  %ut_t0 = index.mul {tile}, %ut_c32 : index
  %ut_t0b = index.assume %ut_t0 [lt(%ut_t0, %tokens)] : index
  %ut_rem = index.sub %tokens, %ut_t0b : index
  %ut_n = index.min %ut_rem, %ut_c32 : index
  %ut_row0 = view.load %info_view[%ut_t0b, 0] : view<[%tokens]x4xi32> -> i32
  %ut_pos0 = view.load %info_view[%ut_t0b, 1] : view<[%tokens]x4xi32> -> i32
  %ut_pos0c = scalar.maxsi %ut_pos0, %c0_i32 : i32
  %ut_pos0i = index.cast %ut_pos0c : i32 to index
  %ut_in = index.cmp ult, %workitem, %ut_n : index
  %ut_bad = scf.if %ut_in -> (i32) {{
    %ut_ti = index.add %ut_t0b, %workitem : index
    %ut_tb = index.assume %ut_ti [lt(%ut_ti, %tokens)] : index
    %ut_row = view.load %info_view[%ut_tb, 0] : view<[%tokens]x4xi32> -> i32
    %ut_pos = view.load %info_view[%ut_tb, 1] : view<[%tokens]x4xi32> -> i32
    %ut_live = view.load %info_view[%ut_tb, 2] : view<[%tokens]x4xi32> -> i32
    %ut_posc = scalar.maxsi %ut_pos, %c0_i32 : i32
    %ut_posi = index.cast %ut_posc : i32 to index
    %ut_want = index.add %ut_pos0i, %workitem : index
    %ut_ok_p = index.cmp eq, %ut_posi, %ut_want : index
    %ut_ok_r = scalar.cmpi eq, %ut_row, %ut_row0 : i32
    %ut_ok_l = scalar.cmpi ne, %ut_live, %c0_i32 : i32
    %ut_ok_n = scalar.cmpi sge, %ut_pos, %c0_i32 : i32
    %ut_ok_a = scalar.andi %ut_ok_p, %ut_ok_r : i1
    %ut_ok_b = scalar.andi %ut_ok_l, %ut_ok_n : i1
    %ut_ok = scalar.andi %ut_ok_a, %ut_ok_b : i1
    %ut_one = scalar.constant 1 : i32
    %ut_v = scf.select %ut_ok, %c0_i32, %ut_one : i32
    scf.yield %ut_v : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %ut_nbad = kernel.workgroup.reduce<addi> %ut_bad : i32
  %tile_uniform = scalar.cmpi eq, %ut_nbad, %c0_i32 : i32
"""


def attn_tiled_kernel(G, swa, pos_bytes):
    """Prefill attention of a uniform tile (_tile_uniform) of TQ tokens for one query head: the tile's keys go
    through LDS in blocks of 32 (K and V, F16), shared by its TQ queries; 8 lanes per query, 16 dims each. Same
    scores as g_ik_attn (q . k / sqrt(D) + the relative bias, window on SWA visits), one online softmax per query,
    then the sink and the output gate."""
    QH, KVH, D, NR, EXT = G["QH"], G["KVH"], G["D"], G["nrel"], G["extent"]
    assert D == 128 and NR == 16, (D, NR)
    G_ = QH // KVH
    KB = 32
    name = "g_ik_attn_t" + ("_swa" if swa else "")
    t = [f"// {name}: relative-bias attention of a prefill tile ({TQ} tokens x 1 head, keys through LDS)"
         + (" (sliding window)" if swa else "") + "\n" + f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %ctq = index.constant {TQ - 1} : index
  %cdiv = index.constant {TQ} : index
  %padded = index.add %tokens, %ctq : index
  %tiles = index.div %padded, %cdiv : index
  %cgy = index.constant {QH} : index
  kernel.launch.config workgroups(%tiles, %cgy, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %layer_arg: index, %context_arg: index, %pool_arg: index, %q: buffer, %r: buffer, %sink: buffer, %gate: buffer, %relb: buffer, %info: buffer, %origins: buffer, %arena: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {G['visits'] - 1})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %ckb = index.constant {KB} : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -1.0e+30 : f32
  %exchange1 = scalar.constant 1 : i32
  %exchange2 = scalar.constant 2 : i32
  %exchange4 = scalar.constant 4 : i32
  %width = scalar.constant 32 : i32
  %tile_id = kernel.workgroup.id<x> : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
""" + _tile_uniform("%tile_id") + f"""  scf.if %tile_uniform {{
  %cg = index.constant {G_} : index
  %kvh_v = index.div %head, %cg : index
  %kvh = index.assume %kvh_v [range(%kvh_v, 0, {KVH - 1})] : index
  %qi_v = index.div %workitem, %c8 : index
  %qi = index.assume %qi_v [range(%qi_v, 0, {TQ - 1})] : index
  %sub_v = index.rem %workitem, %c8 : index
  %sub = index.assume %sub_v [range(%sub_v, 0, 7)] : index
  %q_on = index.cmp ult, %qi, %ut_n : index
  %qt_raw = index.add %ut_t0b, %qi : index
  %qt_sel = scf.select %q_on, %qt_raw, %ut_t0b : index
  %qtok = index.assume %qt_sel [lt(%qt_sel, %tokens)] : index
  %row_bound = scalar.assume %ut_row0 [range(%ut_row0, 0, 2147483646)] : i32
  %row = index.cast %row_bound : i32 to index
  %pos0 = index.assume %ut_pos0i [range(%ut_pos0i, 0, 262143)] : index
  %qpos_raw = index.add %pos0, %qi : index
  %last = index.sub %ut_n, %c1 : index
  %pos_hi = index.add %pos0, %last : index
  %qpos_c = index.min %qpos_raw, %pos_hi : index
  %position = index.assume %qpos_c [range(%qpos_c, 0, 262143)] : index
  %blocks_p = index.add %context, %c15 : index
  %blocks = index.div %blocks_p, %c16 : index
  %k_plane = index.mul %layer, %c2 : index
  %position_bytes_v = index.constant {pos_bytes} : offset
  %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
"""]
    if swa:
        t.append(f"""  %cwin = index.constant {G['window'] - 1} : index
  %lo_m = index.max %position, %cwin : index
  %lo = index.sub %lo_m, %cwin : index
  %lo0_m = index.max %pos0, %cwin : index
  %lo0 = index.sub %lo0_m, %cwin : index
""")
    else:
        t.append("  %lo = index.constant 0 : index\n  %lo0 = index.constant 0 : index\n")
    t.append(f"""  %kb_q = index.div %lo0, %ckb : index
  %kstart = index.mul %kb_q, %ckb : index
  %khi = index.add %pos_hi, %c1 : index
  %cd16 = index.constant 16 : index
  %dbase = index.mul %sub, %cd16 : index
  %dbase8 = index.add %dbase, %c8 : index
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %scale = scalar.constant {1.0 / math.sqrt(D)!r} : f32
  %scale_v = vector.splat %scale : vector<8xf32>
  %qa_raw = vector.load %q_view[%qtok, %head, %dbase] : view<[%tokens]x{QH}x{D}xf32> -> vector<8xf32>
  %qb_raw = vector.load %q_view[%qtok, %head, %dbase8] : view<[%tokens]x{QH}x{D}xf32> -> vector<8xf32>
  %qa = vector.mulf %qa_raw, %scale_v : vector<8xf32>
  %qb = vector.mulf %qb_raw, %scale_v : vector<8xf32>
  %r_view = buffer.view %r[%zero] : buffer -> view<[%tokens]x{QH}x{NR}xf32>
  %ri0 = index.mul %sub, %c2 : index
  %ri0b = index.assume %ri0 [range(%ri0, 0, {NR - 2})] : index
  %ri1_v = index.add %ri0b, %c1 : index
  %ri1 = index.assume %ri1_v [range(%ri1_v, 1, {NR - 1})] : index
  %r0 = view.load %r_view[%qtok, %head, %ri0b] : view<[%tokens]x{QH}x{NR}xf32> -> f32
  %r1 = view.load %r_view[%qtok, %head, %ri1] : view<[%tokens]x{QH}x{NR}xf32> -> f32
  %rb_view = buffer.view %relb[%zero] : buffer -> view<{EXT}x{NR}xf32>
  %cext = index.constant {EXT} : index
  %clast_d = index.constant {EXT - 1} : index
  %kt_bytes = index.constant {KB * D * 2} : offset
  %k_tile = buffer.alloca<workgroup> align(16) %kt_bytes : buffer
  %v_tile = buffer.alloca<workgroup> align(16) %kt_bytes : buffer
  %k_lds = buffer.view %k_tile[%zero] : buffer -> view<{KB}x{D}xf16>
  %v_lds = buffer.view %v_tile[%zero] : buffer -> view<{KB}x{D}xf16>
  %ld_key_v = index.div %workitem, %c8 : index
  %ld_key = index.assume %ld_key_v [range(%ld_key_v, 0, {KB - 1})] : index
  %zero8h = vector.splat %zero_f : vector<8xf32>
  %zero8 = vector.splat %zero_f : vector<8xf32>
  %zero8_h = vector.fptrunc %zero8h : vector<8xf32> to vector<8xf16>
  %res_m, %res_l, %res_a, %res_b = scf.for %kb = [%kstart to %khi step %ckb](%m = %neg_big : f32, %l = %zero_f : f32, %acc_a = %zero8 : vector<8xf32>, %acc_b = %zero8 : vector<8xf32>) -> (f32, f32, vector<8xf32>, vector<8xf32>) {{
    %ld_pos = index.add %kb, %ld_key : index
    %ld_ok = index.cmp ult, %ld_pos, %khi : index
    %lk_a, %lk_b, %lv_a, %lv_b = scf.if %ld_ok -> (vector<8xf16>, vector<8xf16>, vector<8xf16>, vector<8xf16>) {{
      %ld_off = func.call @g_kv_offset(%origins, %row, %ld_pos, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %kc = buffer.view %arena[%ld_off] : buffer -> view<{KVH}x{D}xf16>
      %vo = index.add %ld_off, %plane_stride : offset
      %vc = buffer.view %arena[%vo] : buffer -> view<{KVH}x{D}xf16>
      %ka = vector.load %kc[%kvh, %dbase] : view<{KVH}x{D}xf16> -> vector<8xf16>
      %kb8 = vector.load %kc[%kvh, %dbase8] : view<{KVH}x{D}xf16> -> vector<8xf16>
      %va = vector.load %vc[%kvh, %dbase] : view<{KVH}x{D}xf16> -> vector<8xf16>
      %vb = vector.load %vc[%kvh, %dbase8] : view<{KVH}x{D}xf16> -> vector<8xf16>
      scf.yield %ka, %kb8, %va, %vb : vector<8xf16>, vector<8xf16>, vector<8xf16>, vector<8xf16>
    }} else {{
      scf.yield %zero8_h, %zero8_h, %zero8_h, %zero8_h : vector<8xf16>, vector<8xf16>, vector<8xf16>, vector<8xf16>
    }}
    vector.store %lk_a, %k_lds[%ld_key, %dbase] : vector<8xf16>, view<{KB}x{D}xf16>
    vector.store %lk_b, %k_lds[%ld_key, %dbase8] : vector<8xf16>, view<{KB}x{D}xf16>
    vector.store %lv_a, %v_lds[%ld_key, %dbase] : vector<8xf16>, view<{KB}x{D}xf16>
    vector.store %lv_b, %v_lds[%ld_key, %dbase8] : vector<8xf16>, view<{KB}x{D}xf16>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
""")
    for i in range(KB):
        t.append(f"""    %ci{i} = index.constant {i} : index
    %key{i} = index.add %kb, %ci{i} : index
    %okl{i} = index.cmp uge, %key{i}, %lo : index
    %okh{i} = index.cmp ule, %key{i}, %position : index
    %ok{i} = scalar.andi %okl{i}, %okh{i} : i1
    %kha{i} = vector.load %k_lds[%ci{i}, %dbase] : view<{KB}x{D}xf16> -> vector<8xf16>
    %khb{i} = vector.load %k_lds[%ci{i}, %dbase8] : view<{KB}x{D}xf16> -> vector<8xf16>
    %kfa{i} = vector.extf %kha{i} : vector<8xf16> to vector<8xf32>
    %kfb{i} = vector.extf %khb{i} : vector<8xf16> to vector<8xf32>
    %pa{i} = vector.mulf %qa, %kfa{i} : vector<8xf32>
    %pb{i} = vector.fmaf %qb, %kfb{i}, %pa{i} : vector<8xf32>
    %dot{i} = vector.reduce<addf> %pb{i}, %zero_f : vector<8xf32>, f32
    %kmin{i} = index.min %key{i}, %position : index
    %dist{i} = index.sub %position, %kmin{i} : index
    %near{i} = index.cmp ult, %dist{i}, %cext : index
    %bias{i} = scf.if %near{i} -> (f32) {{
      %db{i} = index.assume %dist{i} [range(%dist{i}, 0, {EXT - 1})] : index
      %rba{i} = view.load %rb_view[%db{i}, %ri0b] : view<{EXT}x{NR}xf32> -> f32
      %rbb{i} = view.load %rb_view[%db{i}, %ri1] : view<{EXT}x{NR}xf32> -> f32
      %bta{i} = scalar.mulf %rba{i}, %r0 : f32
      %btb{i} = scalar.fmaf %rbb{i}, %r1, %bta{i} : f32
      scf.yield %btb{i} : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    %part{i} = scalar.addf %dot{i}, %bias{i} : f32
    %x1_{i}, %x1u_{i} = kernel.subgroup.shuffle<xor> %part{i}, %exchange1, %width : f32, i32, i32
    %y1_{i} = scalar.addf %part{i}, %x1_{i} : f32
    %x2_{i}, %x2u_{i} = kernel.subgroup.shuffle<xor> %y1_{i}, %exchange2, %width : f32, i32, i32
    %y2_{i} = scalar.addf %y1_{i}, %x2_{i} : f32
    %x4_{i}, %x4u_{i} = kernel.subgroup.shuffle<xor> %y2_{i}, %exchange4, %width : f32, i32, i32
    %y4_{i} = scalar.addf %y2_{i}, %x4_{i} : f32
    %s{i} = scf.select %ok{i}, %y4_{i}, %neg_big : f32
""")
    prev = "%m"
    for i in range(KB):
        t.append(f"    %mx{i} = scalar.maxnumf {prev}, %s{i} : f32\n")
        prev = f"%mx{i}"
    t.append(f"""    %m_shift = scalar.subf %m, {prev} : f32
    %alpha = scalar.expf<afn> %m_shift : f32
    %l_scaled = scalar.mulf %l, %alpha : f32
    %alpha_v = vector.splat %alpha : vector<8xf32>
    %acc_as = vector.mulf %acc_a, %alpha_v : vector<8xf32>
    %acc_bs = vector.mulf %acc_b, %alpha_v : vector<8xf32>
""")
    pl, pa, pb = "%l_scaled", "%acc_as", "%acc_bs"
    for i in range(KB):
        t.append(f"""    %e{i} = scalar.subf %s{i}, {prev} : f32
    %pe{i} = scalar.expf<afn> %e{i} : f32
    %p{i} = scf.select %ok{i}, %pe{i}, %zero_f : f32
    %la{i} = scalar.addf {pl}, %p{i} : f32
    %vha{i} = vector.load %v_lds[%ci{i}, %dbase] : view<{KB}x{D}xf16> -> vector<8xf16>
    %vhb{i} = vector.load %v_lds[%ci{i}, %dbase8] : view<{KB}x{D}xf16> -> vector<8xf16>
    %vfa{i} = vector.extf %vha{i} : vector<8xf16> to vector<8xf32>
    %vfb{i} = vector.extf %vhb{i} : vector<8xf16> to vector<8xf32>
    %pv{i} = vector.splat %p{i} : vector<8xf32>
    %aa{i} = vector.fmaf %pv{i}, %vfa{i}, {pa} : vector<8xf32>
    %ab{i} = vector.fmaf %pv{i}, %vfb{i}, {pb} : vector<8xf32>
""")
        pl, pa, pb = f"%la{i}", f"%aa{i}", f"%ab{i}"
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {prev}, {pl}, {pa}, {pb} : f32, f32, vector<8xf32>, vector<8xf32>
  }}
  scf.if %q_on {{
    %sink_view = buffer.view %sink[%zero] : buffer -> view<[%tokens]x{QH}xf32>
    %tsink = view.load %sink_view[%qtok, %head] : view<[%tokens]x{QH}xf32> -> f32
    %mf = scalar.maxnumf %res_m, %tsink : f32
    %ms = scalar.subf %res_m, %mf : f32
    %ma = scalar.expf<afn> %ms : f32
    %ts = scalar.subf %tsink, %mf : f32
    %te = scalar.expf<afn> %ts : f32
    %lt = scalar.fmaf %res_l, %ma, %te : f32
    %inv = scalar.divf %ma, %lt : f32
    %inv_v = vector.splat %inv : vector<8xf32>
    %oa = vector.mulf %res_a, %inv_v : vector<8xf32>
    %ob = vector.mulf %res_b, %inv_v : vector<8xf32>
    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
    %ga = vector.load %gate_view[%qtok, %head, %dbase] : view<[%tokens]x{QH}x{D}xf32> -> vector<8xf32>
    %gb = vector.load %gate_view[%qtok, %head, %dbase8] : view<[%tokens]x{QH}x{D}xf32> -> vector<8xf32>
    %gsa = vector.logisticf<afn> %ga : vector<8xf32>
    %gsb = vector.logisticf<afn> %gb : vector<8xf32>
    %fa = vector.mulf %oa, %gsa : vector<8xf32>
    %fb = vector.mulf %ob, %gsb : vector<8xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
    vector.store %fa, %out_view[%qtok, %head, %dbase] : vector<8xf32>, view<[%tokens]x{QH}x{D}xf32>
    vector.store %fb, %out_view[%qtok, %head, %dbase8] : vector<8xf32>, view<[%tokens]x{QH}x{D}xf32>
  }}
  }}
  kernel.return
}}
""")
    return "".join(t)


def pconv_kernel(G, res):
    """The static causal conv of the attention / FFN output (attn_post_conv, ffn_post_conv) at state channel offset
    choff, plus the residual (res) when given: out = res + (x + sum_j w_j x_{K-1-j}) / sqrt(K + 1)."""
    H, K = G["H"], G["K"]
    name = "g_ik_pconv" + ("_r" if res else "")
    params = ("%spans_arg: index, %layer_arg: index, %choff_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, "
              "%arena: buffer, %raw: buffer, %weight: buffer" + (", %res: buffer" if res else "") + ", %out: buffer")
    per = (H + 255) // 256
    t = [f"// {name}: post conv" + (" + residual" if res else "") + "\n",
         _def(name, params, per) + TOKEN_HEAD + f"""  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {G['visits'] - 1})] : index
  %choff = index.assume %choff_arg [range(%choff_arg, 0, {G['C'] - H})] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk = index.assume %cblk_id [range(%cblk_id, 0, {per - 1})] : index
  %true = scalar.constant true : i1
  %c0_i32 = scalar.constant 0 : i32
  %c256 = index.constant 256 : index
  %cH = index.constant {H} : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %raw_view = buffer.view %raw[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{H}x{K}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{H}xf32>
""" + (f"  %res_view = buffer.view %res[%zero] : buffer -> view<[%tokens]x{H}xf32>\n" if res else "") + """  scf.if %live {
""" + _slot_head(G) + f"""    scf.if %true {{
      %cbase = index.mul %cblk, %c256 : index
      %c_raw = index.add %cbase, %thread : index
      %in_c = index.cmp ult, %c_raw, %cH : index
      scf.if %in_c {{
        %ch = index.assume %c_raw [range(%c_raw, 0, {H - 1})] : index
"""]
    t.append(_taps(G, "%raw_view", H, "%ch", "%choff", "p", "        ") + _conv(G, "%w_view", H, "%ch", "p", "        "))
    if res:
        t.append(f"""        %rv = view.load %res_view[%token, %ch] : view<[%tokens]x{H}xf32> -> f32
        %ov = scalar.addf %rv, %py : f32
""")
    else:
        t.append("        %ov = scalar.addf %py, %zero_f : f32\n")
    t.append(f"""        view.store %ov, %out_view[%token, %ch] : f32, view<[%tokens]x{H}xf32>
      }}
    }}
  }}
  kernel.return
}}
""")
    return "".join(t)


def commit_kernel(G, mode="plain"):
    """Publish the last K-1 raw conv inputs of each span (K, V, attention output, FFN output: state channels
    [0, C)) to the visit's writer slot; a span shorter than K-1 keeps the tail of the old history.
    Speculative decoding (draft/gen_draft.py): "guard" (@llm_advance) skips the spans that do not publish (flag bit 4);
    "cap" (g_ik_commit_cap, @llm_verify) writes those spans' raw inputs to %cap ([visit][token][C] f32) instead; "rep"
    (g_ik_commit_rep, after acceptance) publishes every visit's history from %cap over the replay packet in one launch
    (grid z = visit), so the verification needs no per-buffer save / restore launches."""
    K, C, KD, H, NV = G["K"], G["C"], G["KD"], G["H"], G["visits"]
    CB = (C + 255) // 256
    srcs = [("%k_view", G["CH_K"], KD), ("%v_view", G["CH_V"], KD), ("%o_view", G["CH_O"], H), ("%f_view", G["CH_F"], H)]

    def load(k, n, ind):
        view, off, width = srcs[n]
        return (f"{ind}%sc{k}_{n}a = index.constant {off} : index\n{ind}%sc{k}_{n}b = index.sub %ch, %sc{k}_{n}a : index\n"
                f"{ind}%sc{k}_{n} = index.assume %sc{k}_{n}b [range(%sc{k}_{n}b, 0, {width - 1})] : index\n"
                f"{ind}%sl{k}_{n} = view.load {view}[%bsrc{k}, %sc{k}_{n}] : view<[%tokens]x{width}xf32> -> f32\n")

    def pick(k, n, ind):
        """(text, value) of the raw input at channel %ch: source n if %ch is below source n + 1's offset, else further."""
        if mode == "rep":   # every channel from the capture (replay record `span` is speculative span `span` of the verification)
            return (f"{ind}%cr{k}r = index.sub %bsrc{k}, %first : index\n{ind}%cr{k}a = index.madd %layer, %cap_s, %span : index\n"
                    f"{ind}%cr{k}b = index.madd %cr{k}a, %cw, %cr{k}r : index\n"
                    f"{ind}%cr{k} = index.assume %cr{k}b [range(%cr{k}b, 0, 2147483646), lt(%cr{k}b, %capn)] : index\n"
                    f"{ind}%cv{k} = view.load %cap_view[%cr{k}, %ch] : view<[%capn]x{C}xf32> -> f32\n"), f"%cv{k}"
        if n == len(srcs) - 1:
            return load(k, n, ind), f"%sl{k}_{n}"
        inner, inner_v = pick(k, n + 1, ind + "  ")
        return (f"{ind}%lt{k}_{n}c = index.constant {srcs[n + 1][1]} : index\n{ind}%lt{k}_{n} = index.cmp ult, %ch, %lt{k}_{n}c : index\n"
                f"{ind}%pk{k}_{n} = scf.if %lt{k}_{n} -> (f32) {{\n" + load(k, n, ind + "  ") + f"{ind}  scf.yield %sl{k}_{n} : f32\n"
                f"{ind}}} else {{\n" + inner + f"{ind}  scf.yield {inner_v} : f32\n{ind}}}\n"), f"%pk{k}_{n}"

    reads, writes = [], []
    for k in range(K - 1):
        body, val = pick(k, 0, "        ")
        reads.append(f"""      %need{k} = index.constant {K - 1 - k} : index
      %has{k} = index.cmp uge, %length, %need{k} : index
      %val{k} = scf.if %has{k} -> (f32) {{
        %off{k}a = index.add %first, %length : index
        %src{k} = index.sub %off{k}a, %need{k} : index
        %bsrc{k} = index.assume %src{k} [lt(%src{k}, %tokens)] : index
{body}        scf.yield {val} : f32
      }} else {{
        %o{k} = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk{k}a = index.constant {k} : index
          %hk{k}b = index.add %hk{k}a, %length : index
          %hk{k} = index.assume %hk{k}b [range(%hk{k}b, 0, {K - 2})] : index
          %hv{k} = view.load %old_view[%hk{k}, %ch] : view<{K - 1}x{C}xf32> -> f32
          scf.yield %hv{k} : f32
        }}
        scf.yield %o{k} : f32
      }}
""")
        writes.append(f"      view.store %val{k}, %new_view[{k}, %ch] : f32, view<{K - 1}x{C}xf32>\n")
    publish = f"""    %layer_stride = index.constant {G['layer_bytes']} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %old_view = buffer.view %arena[%reader] : buffer -> view<{K - 1}x{C}xf32>
    %new_view = buffer.view %arena[%writer] : buffer -> view<{K - 1}x{C}xf32>
{"".join(reads)}{"".join(writes)}"""
    raw_views = f"""    %k_view = buffer.view %kraw[%zero] : buffer -> view<[%tokens]x{KD}xf32>
    %v_view = buffer.view %vraw[%zero] : buffer -> view<[%tokens]x{KD}xf32>
    %o_view = buffer.view %oraw[%zero] : buffer -> view<[%tokens]x{H}xf32>
    %f_view = buffer.view %fraw[%zero] : buffer -> view<[%tokens]x{H}xf32>
"""
    cap_view = f"""    %cw = index.constant {CAP_W} : index
    %cap_sc = index.constant {CAP_SPANS} : index
    %cap_s = index.min %spans, %cap_sc : index
    %cap_sw = index.mul %cap_s, %cw : index
    %capn = index.mul %cap_sw, %cvisits : index
    %cap_view = buffer.view %cap[%zero] : buffer -> view<[%capn]x{C}xf32>
"""
    name = {"plain": "g_ik_commit", "guard": "g_ik_commit", "cap": "g_ik_commit_cap", "rep": "g_ik_commit_rep"}[mode]
    if mode == "rep":
        head = f"""kernel.def export("{name}") @{name}(%spans: index, %visits: index) {{
  %c256 = index.constant 256 : index
  %c1 = index.constant 1 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%spans, %cblocks, %visits) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %cap: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer_id = kernel.workgroup.id<z> : index
  %layer_last = index.constant {NV - 1} : index
  %layer_c = index.min %layer_id, %layer_last : index
  %layer = index.assume %layer_c [range(%layer_c, 0, {NV - 1})] : index
  %cvisits = index.constant {NV} : index
"""
    else:
        head = f"""kernel.def export("{name}") @{name}(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%spans, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %kraw: buffer, %vraw: buffer, %oraw: buffer, %fraw: buffer{", %cap: buffer" if mode == "cap" else ""}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NV - 1})] : index
  %cvisits = index.constant {NV} : index
"""
    if mode == "rep":   # replay record `span` is speculative rank `span`: the capture holds the first CAP_SPANS
        body = (cap_view + "    %rep_in = index.cmp ult, %span, %cap_s : index\n    scf.if %rep_in {\n"
                + publish.replace("\n    ", "\n      ").replace("    %layer_stride", "      %layer_stride", 1) + "    }\n")
    elif mode == "plain":
        body = raw_views + publish
    else:
        # the speculative span's raw inputs at every token, for g_ik_commit_rep (cap); nothing otherwise (guard)
        cpick, cval = pick("c", 0, "        ")
        capture = (f"""    }} else {{
{cap_view}      %c16o = index.constant 16 : offset
      %c4_i32 = scalar.constant 4 : i32
      %c0_i32 = scalar.constant 0 : i32
      %rpackets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
      %rank = scf.for %rs = [%c0i to %span step %c1i](%racc = %c0i : index) -> (index) {{
        %rsb = index.assume %rs [lt(%rs, %spans)] : index
        %rflags = view.load %rpackets[%rsb, 6] : view<[%spans]x9xi32> -> i32
        %rbit = scalar.andi %rflags, %c4_i32 : i32
        %rspec = scalar.cmpi ne, %rbit, %c0_i32 : i32
        %rinc = scf.select %rspec, %c1i, %c0i : index
        %rnext = index.add %racc, %rinc : index
        scf.yield %rnext : index
      }}
      %cap_in = index.cmp ult, %rank, %cap_s : index
      %cap_w = index.min %length, %cw : index
      %cap_len = scf.select %cap_in, %cap_w, %c0i : index
      scf.for %cj = [%c0i to %cap_len step %c1i] {{
        %ctok = index.add %first, %cj : index
        %bsrcc = index.assume %ctok [lt(%ctok, %tokens)] : index
{cpick}        %crow_a = index.madd %layer, %cap_s, %rank : index
        %crow_b = index.madd %crow_a, %cw, %cj : index
        %crow = index.assume %crow_b [range(%crow_b, 0, 2147483646), lt(%crow_b, %capn)] : index
        view.store {cval}, %cap_view[%crow, %ch] : f32, view<[%capn]x{C}xf32>
      }}
""" if mode == "cap" else "")
        body = (raw_views + "    %publish = func.call @g_gdn_publish(%metadata, %spans, %span) : (buffer, index, index) -> (i1)\n"
                "    %c0i = index.constant 0 : index\n    %c1i = index.constant 1 : index\n    scf.if %publish {\n"
                + publish.replace("\n    ", "\n      ").replace("    %layer_stride", "      %layer_stride", 1) + capture + "    }\n")
    return f"""// {name}: the visit's conv history (last {K - 1} raw inputs of K, V, attention and FFN outputs) to the writer slot{" (replay of the accepted speculative inputs)" if mode == "rep" else ""}
{head}  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %cC = index.constant {C} : index
  %c256 = index.constant 256 : index
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %thread, %cblk_off : index
  %in_c = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %active, %in_c : i1
  scf.if %go {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {C - 1})] : index
{body}  }}
  kernel.return
}}
"""


CAP_W = 8   # g_ik_commit_cap rows per speculative span (the verification width's range, config @llm.width <= 8)
CAP_SPANS = 32   # speculative spans per verification the capture holds (one per drafting row; build.py refuses more rows):
                 # sized min(spans, CAP_SPANS) * CAP_W rows, as gen_gdn's fold banks. loom-serve prepares @llm_verify for
                 # every packing shape, (4096, 4096) included, where spans * CAP_W rows were 39 GiB of fixed-backing workspace


def spec_on():
    return bool(os.environ.get("LLM_DRAFT")) and os.environ.get("LLM_DRAFT") != "null"


def dflash_taps():
    """DFlash drafter feature taps as visit indices: tap t is the input of visit t (HF hidden_states[t]); t = visits is the
    output mix + output_norm (%h), what llama.cpp's Inkling2 graph gives the drafter for its last target layer."""
    import json
    d = json.loads(os.environ.get("LLM_DRAFT") or "null")
    if not d or d.get("kind") != "dflash":
        return []
    import gen_dflash
    return list(gen_dflash.config(d["gguf"])["target_layers"])


def verify_hook(G):
    """@llm_verify (gen_draft.verify_program, MODEL_PARTS["verify_hooks"]): the commits capture the speculative spans' raw inputs,
    and one g_ik_commit_rep launch publishes the accepted ones."""
    def body(text):
        n = text.count("  kernel.launch @g_ik_commit[%spans](")
        assert n == G["visits"], n
        text = text.replace("  kernel.launch @g_ik_commit[%spans](", "  kernel.launch @g_ik_commit_cap[%spans](")
        text = text.replace(", %ik_oraw, %y) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)",
                            ", %ik_oraw, %y, %ik_cap) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)")
        assert text.count("@g_ik_commit_cap[") == text.count("%ik_oraw, %y, %ik_cap)") == n
        anchor = "  kernel.launch @g_token_info[%t]"
        alloc = (f"  %ik_cap_bytes = index.constant {CAP_W * G['visits'] * G['C'] * 4} : offset\n"
                 f"  %ik_cap_sc = index.constant {CAP_SPANS} : index\n"
                 "  %ik_cap_s = index.min %spans, %ik_cap_sc : index\n"
                 "  %ik_cap_size = index.scale %ik_cap_s, %ik_cap_bytes : index, offset -> offset\n"
                 "  %ik_cap = buffer.alloca<global> align(256) %ik_cap_size : buffer\n")
        return text.replace(anchor, alloc + anchor, 1)
    tail = ("  // ---- inkling2 conv histories over the accepted speculative inputs, published\n"
            f"  %ik_rep_visits = index.constant {G['visits']} : index\n"
            "  kernel.launch @g_ik_commit_rep[%spans, %ik_rep_visits](%t, %spans, %replay, %origins, %arena, %ik_cap) : "
            "[index, index](index, index, buffer, buffer, buffer, buffer)\n")
    return {"name": "inkling2", "body": body, "tail": tail}


USED = set()   # (kind, args) of the kernels program() launched

# GGUF f32 tensors that hold bf16 values (llama.cpp's converter upcasts the bf16 router and loop-controller matrices;
# checked on unsloth/Inkling-2-Mini-GGUF UD-Q4_K_XL: every element's low 16 bits are zero): gen_llm.BF16_EXACT
BF16_EXACT = (r"blk\.\d+\.ffn_gate_inp\.weight$", r"blk\.\d+\.loop_(attn|k|v|mlp)_(down|gain|forget)\.weight$",
              r"blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$")


def flash2_env(cfg):
    """gen_flash2's options for the prefill tiles: the relative bias, per-token sinks, the output gate, and the gfx12 deep
    kernel's output layout in its entry block (FLASH2_ENTRY_LAYOUT)."""
    G = geometry(cfg)
    return dict(FLASH2_RELB=f"{G['nrel']}:{G['extent']}", FLASH2_TOKEN_SINKS="1", FLASH2_GATE="1", FLASH2_ENTRY_LAYOUT="1")


def kernels(g):
    """The kernels program() launched, plus the recurrent-slot helpers (gen_gdn.SLOT) unless another kit emits them."""
    from gen_gdn import SLOT
    G = geometry(g["CFG"])
    eps, pos_bytes = g["EPS"], g["POS_BYTES"]
    a, b = SLOT.index("// Whether span `span` publishes"), SLOT.index("// Span `span` of the epoch")
    T = [SLOT if spec_on() else SLOT[:a] + SLOT[b:]]
    for kind, args in sorted(USED, key=repr):
        if kind == "mix":
            T.append(mix_kernel(G, eps, *args))
        elif kind == "mix2":
            N, Q, split = args
            T.append(mix_kernel4(G, eps, N, Q, False, False, split))
        elif kind == "norm":
            T.append(norm_kernel(G, eps, *args))
        elif kind == "cat":
            T.append(cat_kernel(G, eps, *args))
        elif kind == "ctrl":
            T.append(ctrl_kernel(G, eps, *args))
        elif kind == "ctrl_lr":
            T.append(ctrl_lr_kernel(G))
        elif kind == "ctrl_up":
            T.append(ctrl_up_kernel(G))
        elif kind == "proj":
            T.append(proj_kernel(*args))
        elif kind == "qr":
            T.append(qr_kernel(G, *args))
        elif kind == "kv":
            T.append(kv_kernel(G, eps, args[0], pos_bytes))
        elif kind == "attn" and args[1] == "listed":   # decode, and the prefill tokens outside flash2's tiles
            text = attn_kernel(G, args[0], pos_bytes, g["ALLRED_SETUP"], g["allreduce"])
            grid = (f"  %c1 = index.constant 1 : index\n  %c256 = index.constant 256 : index\n  %cgy = index.constant {G['QH']} : index\n"
                    "  kernel.launch.config workgroups(%count, %cgy, %c1) workgroup_size(%c256, %c1, %c1) : index")
            T.append(text + "\n" + g["listed"](text, "g_ik_attn" + ("_swa" if args[0] else ""), grid))
        elif kind == "attn_q8":
            T.append(attn_kernel(G, args[0], pos_bytes, g["ALLRED_SETUP"], g["allreduce"], q8=True))
        elif kind == "attn":
            T.append(attn_kernel(G, args[0], pos_bytes, g["ALLRED_SETUP"], g["allreduce"], rest=args[1]))
        elif kind == "attn_t":
            T.append(attn_tiled_kernel(G, args[0], pos_bytes))
        elif kind == "pconv":
            T.append(pconv_kernel(G, *args))
        elif kind == "commit":
            T.extend([commit_kernel(G, "guard"), commit_kernel(G, "cap"), commit_kernel(G, "rep")] if spec_on() else [commit_kernel(G)])
    return "\n".join(T)


def program(g):
    """The 48 visits of the layer stack and the output mix (into %h, which gen_llm's head reads). Expects the
    prologue's %x / %ik_s0 (embedding and its token_embd_norm), %h / %h16 / %s_h, %o / %o16 / %s_o, %q, %y and the MoE
    scratch; allocates its own buffers."""
    cfg = g["CFG"]
    G = geometry(cfg)
    H, QH, KVH, D, NR = G["H"], G["QH"], G["KVH"], G["D"], G["nrel"]
    TENS, lin, lin_mv, fmt_of, tbytes, NVAL = g["TENS"], g["lin"], g["lin_mv"], g["fmt_of"], g["tensor_bytes"], g["NVAL"]
    lin_multi = g["lin_multi"]
    # the inkling2_loop GGUF layout: one loop_msg_query (rows q, k, v, ffn) per core block, loop_{q,k,v,ffn}_ctrl_*
    LOOP = any(n.endswith(".loop_msg_query.weight") for n in TENS)
    NVAL.update({"%ik_n384": QH * NR, "%ik_nqh": QH, "%ik_ndyn": KVH * G["K"], "%ik_nrank": G["gate_rank"], "%ik_n2h": 2 * H})
    pat = G["swa_pattern"]
    cs, ce, loops, BLOCK = G["core_start"], G["core_end"], G["loops"], G["block"]
    core = ce - cs
    out = []
    pars = set()

    def par(var, name, ty=None):
        if var in pars:
            return ""
        pars.add(var)
        return f'  {var} = command.parameter %weights, "{name}" : {ty or f"view<{tbytes(name)}xi8>"}\n'

    def fpar(var, name):   # an f32 tensor as a typed view
        return par(var, name, f"view<{tbytes(name) // 4}xf32>")

    rows = lambda x, s, x16, n="%nH": (f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, {n}, {x}, {s}, {x16}) : "
                                       "[index](index, index, buffer, buffer, buffer)\n  }\n")
    PQ = g["ACT_Q8"]   # the int8 activation copies come from the producing mix / controller (gen_llm.quant_wiring: Q8_PRODUCED)

    def rows_pq(x, s, x16, n="%nH"):
        if not PQ:
            return rows(x, s, x16, n)
        return (f"  scf.if %gemm {{\n    {g['Q8_PRODUCED']} {x16}q\n    kernel.launch @g_row_scale_f16[%t](%t, {n}, {x}, {s}, {x16}) : "
                "[index](index, index, buffer, buffer, buffer)\n  }\n")
    pool, free_check = [], []

    def live_states():
        s = set(st["blocks"]) | set(st["prelude_blocks"] or []) | set(st["bank"] or [])
        s |= {st[k] for k in ("cur", "prelude_cur", "bank_last", "ffn_inp", "inp") if st.get(k)}
        return s

    def alloc():
        used = live_states()
        for p in pool:
            if p not in used:
                return p
        p = f"%ik_s{len(pool)}"
        pool.append(p)
        return p

    def f16_of(x):   # the GEMM operand of activation x (gen_llm.linear's x16 naming) and its row scales
        return ("%h16", "%s_h") if x == "%h" else (f"{x}16", f"%s{x[1:]}")

    def gap_rows(outs, q8):
        """The non-%gemm branch of a fused producer: its outputs' usual row-scale blocks, dead code here, which
        gen_draft.small_gemm turns into `scf.if %mm` (verification epochs of 5..63 tokens take the GEMMs too)."""
        return "".join("  " + ln + "\n" for o in outs
                       for ln in (rows_pq if q8 else rows)(o, f16_of(o)[1], f16_of(o)[0]).rstrip("\n").split("\n"))

    def mix(states, qtensor, qrow, Q, outs, weights=None, q8=False, f16=False):
        """f16 (weighted, IK_F16_FUSE): prefill epochs launch the _f16 variant, which also writes each output's GEMM
        operand (f16 row and scale): no g_row_scale_f16 after it (the caller emits none for these outputs)."""
        N = len(states)
        q8 = q8 and PQ
        qv = f"%ik_q_{qtensor.replace('.', '_')}"
        rows_n = tbytes(qtensor) // 4 // H
        t = fpar(qv, qtensor)
        consts.add(qrow)

        def launch(fused, ind="  "):
            USED.add(("mix", (N, Q, bool(weights), q8, fused)))
            args = (["%t", f"%ik_c{qrow}"] + list(states) + [qv] + list(outs) + list(weights or [])
                    + [f"{o}16q" for o in outs if q8] + [a for o in outs if fused for a in f16_of(o)])
            types = (["index", "index"] + ["buffer"] * N + [f"view<{rows_n * H}xf32>"] + ["buffer"] * Q
                     + [f"view<{H}xf32>"] * len(weights or []) + ["buffer"] * (Q if q8 else 0) + ["buffer"] * (2 * Q if fused else 0))
            return f"{ind}kernel.launch @{mix_name(N, Q, bool(weights), q8, f16=fused)}[%t]({', '.join(args)}) : [index]({', '.join(types)})\n"
        if not (f16 and F16_FUSE):
            return t + launch(False)
        assert weights
        return t + f"  scf.if %gemm {{\n{launch(True, '    ')}  }} else {{\n{launch(False, '    ')}{gap_rows(outs, q8)}  }}\n"

    def mix_pair(states, qtensors, qrow, outs):
        """Two 2-query mixes of the same states (query tensors qtensors, row qrow of each) as one launch."""
        N = len(states)
        USED.add(("mix2", (N, 4, 2)))
        qvs = [f"%ik_q_{q.replace('.', '_')}" for q in qtensors]
        t = "".join(fpar(qv, q) for qv, q in zip(qvs, qtensors))
        args = ["%t", f"%ik_c{qrow}"] + list(states) + qvs + list(outs)
        types = ["index", "index"] + ["buffer"] * N + [f"view<{tbytes(q) // 4}xf32>" for q in qtensors] + ["buffer"] * 4
        consts.add(qrow)
        return t + f"  kernel.launch @{mix_name(N, 4, False, False, 2)}[%t]({', '.join(args)}) : [index]({', '.join(types)})\n"

    def control(il, b, a, m, module, w, outbuf):
        """outbuf = rmsnorm(control(a, m)) * w (llama.cpp control() with the next input norm), and its int8 copy (PQ).
        IK_F16_FUSE: prefill epochs write the GEMM operands (cat's and outbuf's f16 rows and scales) from g_ik_cat_f16
        and g_ik_ctrl*_f16: the caller emits no g_row_scale_f16 for outbuf."""
        USED.add(("cat", ()))
        if LOOP:
            nmod = ("q", "k", "v", "ffn")[module]
            dn, gn, fn = (f"{b}loop_{nmod}_ctrl_{x}.weight" for x in ("down", "gain", "forget"))
        else:
            nmod = ("attn", "k", "v", "mlp")[module]
            dn, gn, fn = (f"{b}loop_{nmod}_{x}.weight" for x in ("down", "gain", "forget"))
        vd, vg, vf = (f"%ik_l{x}_{il}_{module}" for x in ("d", "g", "f"))
        t = par(vd, dn) + par(vg, gn) + par(vf, fn)
        cat = f"kernel.launch @g_ik_cat[%t](%t, {a}, {m}, %ik_cat) : [index](index, buffer, buffer, buffer)\n"
        if F16_FUSE:
            USED.add(("cat", (True,)))
            t += (f"  scf.if %gemm {{\n    kernel.launch @g_ik_cat_f16[%t](%t, {a}, {m}, %ik_cat16, %sik_cat) : [index](index, buffer, buffer, buffer, buffer)\n"
                  f"  }} else {{\n    {cat}" + "".join("  " + ln + "\n" for ln in rows("%ik_cat", "%sik_cat", "%ik_cat16", "%ik_n2h").rstrip("\n").split("\n"))
                  + "  }\n")
        else:
            t += "  " + cat + rows("%ik_cat", "%sik_cat", "%ik_cat16", "%ik_n2h")
        t += "  " + lin(fmt_of(dn), "%ik_cat", "%sik_cat", vd, tbytes(dn), "%ik_hd", "%ik_n2h", "%ik_nrank", 2 * H) + "\n"
        lr = fmt_of(gn) == fmt_of(fn) == "bf16"
        up_mma = lr and CTRL_UP and F16_FUSE
        if not up_mma:
            t += rows("%ik_hd", "%sik_hd", "%ik_hd16", "%ik_nrank")
        q, qt = (f", {outbuf}16q", ", buffer") if PQ else ("", "")
        sfx = "_q8" if PQ else ""
        lr_launch = (f"kernel.launch @g_ik_ctrl_lr[%t](%t, {a}, {m}, %ik_hd, {vg}, {vf}, %ik_gn) : "
                     f"[index](index, buffer, buffer, buffer, view<{tbytes(gn)}xi8>, view<{tbytes(fn)}xi8>, buffer)\n")
        norm = f"kernel.launch @g_ik_norm{sfx}[%t](%t, %ik_gn, {outbuf}, {w}{q}) : [index](index, buffer, buffer, view<{H}xf32>{qt})\n"
        if up_mma:   # prefill: g_ik_ctrl_up (WMMA up-projections + apply), then the norm writing the GEMM operand too
            USED.update({("ctrl_lr", ()), ("ctrl_up", ()), ("norm", (PQ,)), ("norm", (PQ, True))})
            o16 = ", ".join(f16_of(outbuf))
            up_launch = lr_launch.replace("@g_ik_ctrl_lr[%t](%t,", "@g_ik_ctrl_up[%t](%t, %info,").replace("(index, buffer,", "(index, buffer, buffer,", 1)
            return t + (f"  scf.if %gemm {{\n    {up_launch}"
                        f"    kernel.launch @g_ik_norm{sfx}_f16[%t](%t, %ik_gn, {outbuf}, {w}{q}, {o16}) : "
                        f"[index](index, buffer, buffer, view<{H}xf32>{qt}, buffer, buffer)\n"
                        f"  }} else {{\n    {lr_launch}    {norm}{gap_rows([outbuf], PQ)}  }}\n")
        proj = ("  " + lin(fmt_of(gn), "%ik_hd", "%sik_hd", vg, tbytes(gn), "%ik_gn", "%ik_nrank", "%nH", G["gate_rank"]) + "\n"
                + "  " + lin(fmt_of(fn), "%ik_hd", "%sik_hd", vf, tbytes(fn), "%ik_fg", "%ik_nrank", "%nH", G["gate_rank"]) + "\n")

        def apply(fused):
            USED.add(("ctrl", (PQ, fused)))
            o16 = (", " + ", ".join(f16_of(outbuf)), ", buffer, buffer") if fused else ("", "")
            return (f"  kernel.launch @g_ik_ctrl{sfx}{'_f16' if fused else ''}[%t](%t, {a}, {m}, %ik_gn, %ik_fg, {w}, {outbuf}{q}{o16[0]}) : "
                    f"[index](index, buffer, buffer, buffer, buffer, view<{H}xf32>, buffer{qt}{o16[1]})\n")
        gap = gap_rows([outbuf], PQ) if F16_FUSE else ""
        up = proj + apply(F16_FUSE)
        if not lr:
            return t + (f"  scf.if %gemm {{\n{up}  }} else {{\n{proj + apply(False)}{gap}  }}\n" if F16_FUSE else up)
        USED.add(("ctrl_lr", ())); USED.add(("norm", (PQ,)))   # decode: the up-projections inside the apply (ctrl_lr_kernel), then the norm
        return t + f"  scf.if %gemm {{\n{up}  }} else {{\n    {lr_launch}    {norm}{gap}  }}\n"

    consts = set()
    if spec_on():
        hooks = g["MODEL_PARTS"].setdefault("verify_hooks", [])
        if not any(h["name"] == "inkling2" for h in hooks):
            hooks.append(verify_hook(G))
    taps = dflash_taps()
    assert all(1 <= t <= G["visits"] for t in taps), taps

    def tap(t, x):
        k = taps.index(t)
        return (f"  %tap_slot_{k} = index.constant {k} : index\n"
                f"  kernel.launch @g_dfl_tap[%t](%t, %tap_slot_{k}, {x}, %features) : [index](index, index, buffer, buffer)\n")
    st = dict(cur="%ik_s0", blocks=[], prelude_blocks=None, prelude_cur=None, bank=None, bank_last=None, ffn_inp=None, inp=None)
    pool.append("%ik_s0")
    for il in range(G["visits"]):
        ip = loop_layer(G, il)
        b = f"blk.{ip}."
        swa = bool(pat[il])
        msgs = False
        T = [f"  // ---- visit {il}: layer {ip}{' (sliding)' if swa else ''}\n  %ik_layer_{il} = index.constant {il} : index\n"]
        lay = f"%ik_layer_{il}"
        if loops > 1 and cs <= ip < ce:
            pss = (il - cs) // core
            if ip == cs:
                if pss == 0:
                    st["prelude_blocks"], st["prelude_cur"] = list(st["blocks"]), st["cur"]
                else:
                    st["bank"] = st["blocks"][len(st["prelude_blocks"]) + 1:]
                    st["bank_last"] = st["cur"]
                    st["blocks"], st["cur"] = list(st["prelude_blocks"]), st["prelude_cur"]
            if pss > 0:
                msgs = True
                row = 2 * (ip - cs)
                bank = st["bank"] + [st["bank_last"]]
                if LOOP:
                    T.append(mix(bank, b + "loop_msg_query.weight", 0, 4, ["%ik_mq", "%ik_mk", "%ik_mv", "%ik_mm"]))
                elif ROWS4:
                    T.append(mix_pair(bank, ("loop_res_query.weight", "loop_kv_res_query.weight"), row, ["%ik_mq", "%ik_mm", "%ik_mk", "%ik_mv"]))
                else:
                    T.append(mix(bank, "loop_res_query.weight", row, 2, ["%ik_mq", "%ik_mm"]))
                    T.append(mix(bank, "loop_kv_res_query.weight", row, 2, ["%ik_mk", "%ik_mv"]))
        st["inp"] = st["cur"]
        inp = st["cur"]
        if il in taps:
            T.append(tap(il, inp))
        states = st["blocks"] + [inp]
        # attention inputs (llama.cpp: mix, then the messages' controllers, then the input norms)
        if swa:
            T.append(fpar(f"%ik_an_{ip}", b + "attn_norm.weight"))
            norms = [f"%ik_an_{ip}"] * 3
        else:
            for n in ("q", "k", "v"):
                T.append(fpar(f"%ik_{n}n_{ip}", b + f"attn_{n}_inp_norm.weight"))
            norms = [f"%ik_{n}n_{ip}" for n in ("q", "k", "v")]
        has_q = b + "attn_res_query.weight" in TENS
        if not has_q:
            assert swa and not msgs
            USED.add(("norm", (False,)))
            T.append(f"  kernel.launch @g_ik_norm[%t](%t, {inp}, %ik_ia, {norms[0]}) : [index](index, buffer, buffer, view<{H}xf32>)\n")
            ins = ["%ik_ia"] * 3
        elif not msgs:
            nq = 1 if swa else 3
            outs = ["%ik_ia", "%ik_ib", "%ik_ic"][:nq]
            T.append(mix(states, b + "attn_res_query.weight", 0, nq, outs, norms[:nq], q8=True, f16=True))
            ins = outs * 3 if swa else outs
        else:
            nq = 1 if swa else 3
            raws = ["%ik_m0", "%ik_m1", "%ik_m2"][:nq]
            T.append(mix(states, b + "attn_res_query.weight", 0, nq, raws))
            ins = ["%ik_ia", "%ik_ib", "%ik_ic"]
            for j, m in enumerate(("%ik_mq", "%ik_mk", "%ik_mv")):
                T.append(control(il, b, raws[0] if swa else raws[j], m, j, norms[j], ins[j]))
        x0, x1, x2 = ins[0], ins[1], ins[2]
        for x in dict.fromkeys(ins) if not (has_q and F16_FUSE) else ():   # fused: the mix / controller wrote them
            T.append((rows_pq if has_q else rows)(x, f"%s{x[1:]}", f"{x}16"))
        nm = lambda n: b + n + ".weight"
        sz = lambda n: tbytes(nm(n))
        w = lambda n: f"%ik_w{n}_{ip}"
        for n in ("attn_q", "attn_k", "attn_v", "attn_rel", "attn_gate", "attn_output", "attn_sink_proj"):
            T.append(par(w(n), nm(n)))
        if not swa:
            T.append(par(w("attn_k_conv_proj"), nm("attn_k_conv_proj")) + par(w("attn_v_conv_proj"), nm("attn_v_conv_proj")))
        for n in ("attn_k_conv", "attn_v_conv", "attn_post_conv", "ffn_post_conv", "attn_q_clip", "attn_rel_clip", "attn_rel_bias"):
            T.append(fpar(w(n), nm(n)))
        groups = {}   # projections of one input and format: one multi-matrix decode launch (lin_multi)
        for x, n, y, nout in ((x0, "attn_q", "%q", "%nQ"), (x0, "attn_rel", "%ik_r", "%ik_n384"), (x0, "attn_gate", "%ik_gate", "%nQ"),
                              (x1, "attn_k", "%ik_kraw", "%nKV"), (x2, "attn_v", "%ik_vraw", "%nKV")):
            groups.setdefault((x, fmt_of(nm(n))), []).append((w(n), sz(n), y, nout, None))
        for (x, fmt), mats in groups.items():
            T.append("  " + lin_multi(fmt, x, f"%s{x[1:]}", mats, "%nH", H) + "\n")
        def narrow(n, x, y, nsym, nv):   # prefill: g_ik_proj (bf16, IK_PROJ=1); decode-shaped epochs: the matvecs
            mv = lin_mv(fmt_of(nm(n)), x, w(n), sz(n), y, nsym, H)
            if not (PROJ and fmt_of(nm(n)) == "bf16"):
                return "  " + mv + "\n"
            USED.add(("proj", (H, nv)))
            x16, s16 = f16_of(x)
            return (f"  scf.if %gemm {{\n    kernel.launch @{proj_name(H, nv)}[%t](%t, %info, {x16}, {s16}, {w(n)}, {y}) : "
                    f"[index](index, buffer, buffer, buffer, view<{sz(n)}xi8>, buffer)\n"
                    f"  }} else {{\n  {mv}\n  }}\n")
        T.append(narrow("attn_sink_proj", x0, "%ik_sink", "%ik_nqh", QH))
        if not swa:
            T.append(narrow("attn_k_conv_proj", x1, "%ik_dk", "%ik_ndyn", KVH * G["K"]))
            T.append(narrow("attn_v_conv_proj", x2, "%ik_dv", "%ik_ndyn", KVH * G["K"]))
        USED.add(("qr", (not swa,))); USED.add(("kv", (not swa,)))
        T.append(f"  kernel.launch @g_ik_qr{'' if swa else '_tau'}[%t](%t, %info, %q, %ik_r, {w('attn_q_clip')}, {w('attn_rel_clip')}) : "
                 f"[index](index, buffer, buffer, buffer, view<{QH * D}xf32>, view<{QH * NR}xf32>)\n")
        cw = f"view<{G['KD'] * G['K']}xf32>"
        dyn_a, dyn_t = (", %ik_dk, %ik_dv", ", buffer, buffer") if not swa else ("", "")
        T.append(f"  kernel.launch @g_ik_kv{'' if swa else '_dyn'}[%t](%t, %spans, {lay}, %context, %pool, %metadata, %info, %origins, %arena, "
                 f"%ik_kraw, %ik_vraw, {w('attn_k_conv')}, {w('attn_v_conv')}{dyn_a}) : [index](index, index, index, index, index, buffer, "
                 f"buffer, buffer, buffer, buffer, buffer, {cw}, {cw}{dyn_t})\n")
        USED.add(("attn", (swa, "listed")))
        if PQ:
            USED.add(("attn_q8", (swa,)))
        sw = "_swa" if swa else ""
        rb, rbt = w("attn_rel_bias"), f"view<{G['extent'] * NR}xf32>"
        args = f"{lay}, %context, %pool, %q, %ik_r, %ik_sink, %ik_gate, {rb}, %info, %origins, %arena, %o"
        types = f"index, index, index, buffer, buffer, buffer, buffer, {rbt}, buffer, buffer, buffer, buffer"
        # prefill: the tiles by gen_flash2 (gen_llm adds its partial / deep kernels after the launch), the other tokens per token
        T.append(f"  scf.if %gemm {{\n"
                 f"    kernel.launch @g_attention_flash2[%t](%t, {lay}, {'%ik_swa1' if swa else '%ik_swa0'}, %context, %pool, %q, %ik_r, {rb}, "
                 f"%ik_sink, %ik_gate, %info, %flash_tiles, %origins, %arena, %o) : [index](index, index, i32, index, index, buffer, buffer, "
                 f"{rbt}, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n"
                 f"    kernel.launch @g_ik_attn{sw}_listed[%fallback_count](%t, %fallback_list, {args}) : [buffer](index, buffer, {types})\n"
                 f"  }} else {{\n    kernel.launch @g_ik_attn{sw}{'_q8' if PQ else ''}[%t](%t, {args}{', %o16q' if PQ else ''}) : "
                 f"[index](index, {types}{', buffer' if PQ else ''})\n  }}\n")
        T.append(rows_pq("%o", "%s_o", "%o16", "%nQ"))
        T.append("  " + lin(fmt_of(nm("attn_output")), "%o", "%s_o", w("attn_output"), sz("attn_output"), "%ik_oraw", "%nQ", "%nH", QH * D) + "\n")
        hw = f"view<{H * G['K']}xf32>"
        if ip % BLOCK == 0:
            st["blocks"].append(inp)
            new = alloc()
            USED.add(("pconv", (False,)))
            T.append(f"  kernel.launch @g_ik_pconv[%t](%t, %spans, {lay}, %ik_ch_o, %metadata, %info, %origins, %arena, %ik_oraw, "
                     f"{w('attn_post_conv')}, {new}) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, "
                     f"{hw}, buffer)\n")
        else:
            new = alloc()
            USED.add(("pconv", (True,)))
            T.append(f"  kernel.launch @g_ik_pconv_r[%t](%t, %spans, {lay}, %ik_ch_o, %metadata, %info, %origins, %arena, %ik_oraw, "
                     f"{w('attn_post_conv')}, {inp}, {new}) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, "
                     f"{hw}, buffer, buffer)\n")
        st["cur"] = new
        st["inp"] = None
        st["ffn_inp"] = new
        # FFN: mix (+ the mlp message's controller) and ffn_norm into %h, the MoE into %y
        T.append(fpar(f"%ik_fn_{ip}", b + "ffn_norm.weight"))
        if not msgs:
            T.append(mix(st["blocks"] + [new], b + "ffn_res_query.weight", 0, 1, ["%h"], [f"%ik_fn_{ip}"], q8=True, f16=True))
        else:
            T.append(mix(st["blocks"] + [new], b + "ffn_res_query.weight", 0, 1, ["%ik_m0"]))
            T.append(control(il, b, "%ik_m0", "%ik_mm", 3, f"%ik_fn_{ip}", "%h"))
        if not F16_FUSE:
            T.append(rows_pq("%h", "%s_h", "%h16"))
        T.append(g["moe_routed"](il, b))
        fin = alloc()
        USED.add(("pconv", (True,)))
        T.append(f"  kernel.launch @g_ik_pconv_r[%t](%t, %spans, {lay}, %ik_ch_f, %metadata, %info, %origins, %arena, %y, "
                 f"{w('ffn_post_conv')}, {new}, {fin}) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, "
                 f"{hw}, buffer, buffer)\n")
        st["cur"] = fin
        st["ffn_inp"] = None
        USED.add(("commit", ()))
        T.append(f"  kernel.launch @g_ik_commit[%spans](%t, %spans, {lay}, %metadata, %origins, %arena, %ik_kraw, %ik_vraw, %ik_oraw, %y) : "
                 "[index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n")
        out.append("".join(T))
    out.append("  // ---- output: depth mix, output_norm\n" + fpar("%ik_on", "output_norm.weight")
               + mix(st["blocks"] + [st["cur"]], "output_res_query.weight", 0, 1, ["%h"], ["%ik_on"])
               + (tap(G["visits"], "%h") if G["visits"] in taps else ""))
    xs = lambda n: f"  %ik_b{n} = index.constant {n} : offset\n  %ik_z{n} = index.scale %t, %ik_b{n} : index, offset -> offset\n"
    widths = {H * 4, 2 * H * 4, QH * NR * 4, QH * 4, KVH * G["K"] * 4, G["gate_rank"] * 4, QH * D * 4, G["KD"] * 4}
    head = "".join(xs(n) for n in sorted(widths))
    allocs = {**{p: H * 4 for p in pool if p != "%ik_s0"}, "%ik_ia": H * 4, "%ik_ib": H * 4, "%ik_ic": H * 4, "%ik_m0": H * 4, "%ik_m1": H * 4,
              "%ik_m2": H * 4, "%ik_mq": H * 4, "%ik_mk": H * 4, "%ik_mv": H * 4, "%ik_mm": H * 4, "%ik_cat": 2 * H * 4,
              "%ik_hd": G["gate_rank"] * 4, "%ik_gn": H * 4, "%ik_fg": H * 4, "%ik_r": QH * NR * 4, "%ik_sink": QH * 4,
              "%ik_gate": QH * D * 4, "%ik_kraw": G["KD"] * 4, "%ik_vraw": G["KD"] * 4, "%ik_dk": KVH * G["K"] * 4,
              "%ik_dv": KVH * G["K"] * 4, "%ik_oraw": H * 4}
    for p, n in allocs.items():
        head += f"  {p} = buffer.alloca<global> align(256) %ik_z{n} : buffer\n"
    for x in ("%ik_ia", "%ik_ib", "%ik_ic"):
        head += f"  {x}16 = buffer.alloca<global> align(256) %h16_size : buffer\n  %s{x[1:]} = buffer.alloca<global> align(256) %scale_size : buffer\n"
    if loops > 1:   # the controllers' GEMM inputs: f16 copies of [a, m] and of the rank-wide hidden
        head += (f"  %ik_b16c = index.constant {2 * H * 2} : offset\n  %ik_z16c = index.scale %t, %ik_b16c : index, offset -> offset\n"
                 f"  %ik_b16r = index.constant {G['gate_rank'] * 2} : offset\n  %ik_z16r = index.scale %t, %ik_b16r : index, offset -> offset\n"
                 "  %ik_cat16 = buffer.alloca<global> align(256) %ik_z16c : buffer\n  %sik_cat = buffer.alloca<global> align(256) %scale_size : buffer\n"
                 "  %ik_hd16 = buffer.alloca<global> align(256) %ik_z16r : buffer\n  %sik_hd = buffer.alloca<global> align(256) %scale_size : buffer\n"
                 f"  %ik_n2h = index.constant {2 * H} : index\n")
    head += (f"  %ik_n384 = index.constant {QH * NR} : index\n  %ik_nqh = index.constant {QH} : index\n"
             f"  %ik_ndyn = index.constant {KVH * G['K']} : index\n  %ik_nrank = index.constant {G['gate_rank']} : index\n"
             f"  %ik_ch_o = index.constant {G['CH_O']} : index\n  %ik_ch_f = index.constant {G['CH_F']} : index\n"
             "  %ik_swa0 = scalar.constant 0 : i32\n  %ik_swa1 = scalar.constant 1 : i32\n")
    head += "".join(f"  %ik_c{r} = index.constant {r} : index\n" for r in sorted(consts))
    return head + "".join(out)
