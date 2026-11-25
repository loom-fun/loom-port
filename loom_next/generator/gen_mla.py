"""Multi-head latent attention (MLA, DeepSeek-V2 and its derivatives; llama.cpp src/models/deepseek2.cpp, the path
without the absorption optimization) served as plain multi-head attention. gen_llm.py includes these kernels when the
config has an "mla" block.

Per token and layer: q = W_q h (QH heads of [q_nope (NOPE) | q_pe (R)]); [c (KVL) | k_pe (R)] = W_kv_a h, one k_pe
shared by every head; kv = W_kv_b rmsnorm(c) (QH heads of [k_nope (NOPE) | v (V)]). RoPE rotates q_pe and k_pe
(llama.cpp: the trailing R dims of each head, interleaved pairs), then attention over K = [k_nope | k_pe], V = v.

The attention kernels take one head width D for Q, K and V (a multiple of 32, at most 256) and rotate the first
rope_dims dims of a head in whole lanes of D / 32 dims, so g_mla_pack writes heads padded to D:
    q = [q_pe | q_nope | 0],  k = [k_pe | k_nope | 0],  v = [v | 0]
(a permutation of the dims and zeros: the scores are unchanged), and g_mla_unpad keeps each output head's first V
dims for attn_output. Scores are scaled by 1/sqrt(D) there: inspect_gguf.py folds sqrt(D / (NOPE + R)) into q_scale.
"""


def mla_head_dim(nope, rope, v):
    """The padded head width: the smallest multiple of 32 (at most 256) that holds [rope | nope] and v and whose
    lanes (D / 32 dims each) cover the rope dims exactly; None when there is none."""
    for d in range(32, 257, 32):
        if d >= nope + rope and d >= v and rope % (d // 32) == 0:
            return d
    return None


def mla_geometry(cfg):
    m = cfg["mla"]
    QH, D = cfg["heads"], cfg["head_dim"]
    KVL, R, NOPE, V = m["kv_lora"], m["rope"], m["nope"], m["v"]
    assert D == mla_head_dim(NOPE, R, V) and cfg["kv_heads"] == QH and cfg.get("rope_dims") == R
    return dict(QH=QH, D=D, KVL=KVL, R=R, NOPE=NOPE, V=V, QW=QH * (NOPE + R), KA=KVL + R, KB=QH * (NOPE + V), OW=QH * V)


def mla_kernels(cfg, eps):
    G = mla_geometry(cfg)
    QH, D, KVL, R, NOPE, V, KA = (G[k] for k in ("QH", "D", "KVL", "R", "NOPE", "V", "KA"))
    QK, KV = NOPE + R, NOPE + V
    assert KVL % 256 == 0, "mla: kv_lora_rank a multiple of 256"
    RN = KVL // 256
    nl = "\n".join(f"""  %i{m}c = index.constant {256 * m} : index
  %i{m}v = index.add %thread, %i{m}c : index
  %i{m} = index.assume %i{m}v [range(%i{m}v, 0, {KVL - 1})] : index
  %x{m} = view.load %in_view[%token, %i{m}] : view<[%tokens]x{KA}xf32> -> f32
  %s{m} = scalar.fmaf %x{m}, %x{m}, {"%zero_f" if m == 0 else f"%s{m - 1}"} : f32""" for m in range(RN))
    nw = "\n".join(f"""  %w{m} = view.load %w_view[%i{m}] : view<{KVL}xf32> -> f32
  %n{m}a = scalar.mulf %x{m}, %inv : f32
  %n{m} = scalar.mulf %n{m}a, %w{m} : f32
  view.store %n{m}, %out_view[%token, %i{m}] : f32, view<[%tokens]x{KVL}xf32>""" for m in range(RN))
    return f"""
// MLA latent: c = rmsnorm(the first {KVL} values of each token's attn_kv_a_mqa row) * attn_kv_a_norm (kv_b's input).
kernel.def export("g_mla_kv_norm") @g_mla_kv_norm(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %kva: buffer, %weight: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %eps = scalar.constant {eps!r} : f32
  %count = scalar.constant {float(KVL)!r} : f32
  %in_view = buffer.view %kva[%zero] : buffer -> view<[%tokens]x{KA}xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{KVL}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{KVL}xf32>
{nl}
  %sum = kernel.workgroup.reduce<addf> %s{RN - 1} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
{nw}
  kernel.return
}}

// MLA as multi-head attention: per head h, q = [q_pe | q_nope | 0], k = [k_pe (shared) | k_nope | 0], v = [v | 0]
// of {D} values, from q ({QH} x [nope {NOPE} | pe {R}]), kv_a ([c {KVL} | k_pe {R}]) and kv_b ({QH} x [k_nope {NOPE} | v {V}]).
kernel.def export("g_mla_pack") @g_mla_pack(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %qraw: buffer, %kva: buffer, %kvb: buffer, %q: buffer, %k: buffer, %v: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %c256 = index.constant 256 : index
  %call = index.constant {QH * D} : index
  %cd = index.constant {D} : index
  %cr = index.constant {R} : index
  %cnope_q = index.constant {NOPE} : index
  %ckvl = index.constant {KVL} : index
  %cnope_v = index.constant {NOPE} : index
  %crn = index.constant {QK} : index
  %cv = index.constant {V} : index
  %qr_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{QH}x{QK}xf32>
  %ka_view = buffer.view %kva[%zero] : buffer -> view<[%tokens]x{KA}xf32>
  %kb_view = buffer.view %kvb[%zero] : buffer -> view<[%tokens]x{QH}x{KV}xf32>
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %k_view = buffer.view %k[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %v_view = buffer.view %v[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  scf.for %i = [%thread to %call step %c256] {{
    %bi = index.assume %i [range(%i, 0, {QH * D - 1})] : index
    %h_value = index.div %bi, %cd : index
    %h = index.assume %h_value [range(%h_value, 0, {QH - 1})] : index
    %d_value = index.rem %bi, %cd : index
    %d = index.assume %d_value [range(%d_value, 0, {D - 1})] : index
    %is_pe = index.cmp ult, %d, %cr : index
    %is_k = index.cmp ult, %d, %crn : index
    %qv, %kv = scf.if %is_pe -> (f32, f32) {{
      %pe = index.assume %d [range(%d, 0, {R - 1})] : index
      %qc_value = index.add %pe, %cnope_q : index
      %qc = index.assume %qc_value [range(%qc_value, {NOPE}, {QK - 1})] : index
      %q_pe = view.load %qr_view[%token, %h, %qc] : view<[%tokens]x{QH}x{QK}xf32> -> f32
      %kc_value = index.add %pe, %ckvl : index
      %kc = index.assume %kc_value [range(%kc_value, {KVL}, {KA - 1})] : index
      %k_pe = view.load %ka_view[%token, %kc] : view<[%tokens]x{KA}xf32> -> f32
      scf.yield %q_pe, %k_pe : f32, f32
    }} else {{
      %qk2, %kk2 = scf.if %is_k -> (f32, f32) {{
        %n_value = index.sub %d, %cr : index
        %n = index.assume %n_value [range(%n_value, 0, {NOPE - 1})] : index
        %q_nope = view.load %qr_view[%token, %h, %n] : view<[%tokens]x{QH}x{QK}xf32> -> f32
        %k_nope = view.load %kb_view[%token, %h, %n] : view<[%tokens]x{QH}x{KV}xf32> -> f32
        scf.yield %q_nope, %k_nope : f32, f32
      }} else {{
        scf.yield %zero_f, %zero_f : f32, f32
      }}
      scf.yield %qk2, %kk2 : f32, f32
    }}
    %is_v = index.cmp ult, %d, %cv : index
    %vv = scf.if %is_v -> (f32) {{
      %vc_value = index.add %d, %cnope_v : index
      %vc = index.assume %vc_value [range(%vc_value, {NOPE}, {KV - 1})] : index
      %v_val = view.load %kb_view[%token, %h, %vc] : view<[%tokens]x{QH}x{KV}xf32> -> f32
      scf.yield %v_val : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %qv, %q_view[%token, %h, %d] : f32, view<[%tokens]x{QH}x{D}xf32>
    view.store %kv, %k_view[%token, %h, %d] : f32, view<[%tokens]x{QH}x{D}xf32>
    view.store %vv, %v_view[%token, %h, %d] : f32, view<[%tokens]x{QH}x{D}xf32>
  }}
  kernel.return
}}

// MLA attention output: each head's first {V} values (the rest are the zero padding of v) -> attn_output's input.
kernel.def export("g_mla_unpad") @g_mla_unpad(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %o: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %call = index.constant {QH * V} : index
  %cv = index.constant {V} : index
  %o_view = buffer.view %o[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x{V}xf32>
  scf.for %i = [%thread to %call step %c256] {{
    %bi = index.assume %i [range(%i, 0, {QH * V - 1})] : index
    %h_value = index.div %bi, %cv : index
    %h = index.assume %h_value [range(%h_value, 0, {QH - 1})] : index
    %d_value = index.rem %bi, %cv : index
    %d = index.assume %d_value [range(%d_value, 0, {V - 1})] : index
    %x = view.load %o_view[%token, %h, %d] : view<[%tokens]x{QH}x{D}xf32> -> f32
    view.store %x, %out_view[%token, %h, %d] : f32, view<[%tokens]x{QH}x{V}xf32>
  }}
  kernel.return
}}
"""
