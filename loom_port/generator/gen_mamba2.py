"""Mamba2 (selective state space) token mixer kernels for hybrid models such as Nemotron-H
(llama.cpp: src/models/graph-context-mamba.cpp build_mamba2_layer + ggml_ssm_scan). gen_llm.py includes them when
the config has "mamba2_layers".

Per layer and token: zxbcdt = W_in h, rows [z (DI) | xBC (C = DI + 2*NG*N) | dt (HV)]. Causal depthwise conv1d
(kernel K) over xBC plus its bias, then SiLU; xBC splits into x (HV heads of P = DI/HV), B and C (NG groups of N);
head h reads group h // (HV/NG). Per head, with state S[p][n]:
    dt = softplus(dt + dt_bias)   (dt itself above 20, as ggml_ssm_scan)
    S  = S * exp(dt * A) + B[n] * x[p] * dt;   y[p] = sum_n S[p][n] C[n] + D x[p]
then y * silu(z), an RMSNorm per group of DI/NG channels times ssm_norm, and the output projection.

The state lives in the runtime's recurrent slots with gen_gdn.py's slot protocol (g_gdn_slots / g_gdn_span): per
Mamba2 layer, S (HV*P*N f32, index (h*P + p)*N + n) followed by the conv history (K-1 previous xBC inputs, [K-1][C]
f32, oldest first). Speculative verification (spans that must not publish) is not modeled: gen_llm.py builds Mamba2
models without a drafter.
"""
from gen_gdn import SLOT


def mamba2_geometry(cfg):
    m = cfg["mamba2"]
    HV, N, NG, K, DI = m["heads"], m["state"], m["groups"], m["conv_kernel"], m["inner"]
    P = DI // HV
    C = DI + 2 * NG * N
    state_bytes = HV * P * N * 4
    layer_bytes = (state_bytes + (K - 1) * C * 4 + 255) // 256 * 256
    return dict(HV=HV, P=P, N=N, NG=NG, K=K, DI=DI, C=C, NIN=DI + C + HV, GS=DI // NG, state_bytes=state_bytes,
                layer_bytes=layer_bytes, slot_bytes=layer_bytes * len(cfg["mamba2_layers"]))


def mamba2_kernels(cfg, eps, with_slot=True):
    G = mamba2_geometry(cfg)
    HV, P, N, NG, K, DI, C, NIN, GS = (G[k] for k in ("HV", "P", "N", "NG", "K", "DI", "C", "NIN", "GS"))
    SB, LB = G["state_bytes"], G["layer_bytes"]
    NL = len(cfg["mamba2_layers"])
    assert N % 32 == 0 and P % 4 == 0 and HV % NG == 0 and GS % 32 == 0, "mamba2: state a multiple of 32, head_dim of 4"
    RN = N // 32
    CB = (C + 255) // 256
    T = [SLOT[:SLOT.index("// Whether span `span` publishes")] + SLOT[SLOT.index("// Span `span` of the epoch"):]] if with_slot else []
    # ---- conv1d + bias + SiLU over the span's xBC inputs and the stored history
    taps = []
    for j in range(K):
        back = K - 1 - j
        taps.append(f"""    %w{j} = view.load %w_view[%ch, {j}] : view<{C}x{K}xf32> -> f32
    %back{j} = index.constant {back} : index
    %has_rel{j} = index.cmp uge, %rel, %back{j} : index
    %has_token{j} = index.cmp uge, %token, %back{j} : index
    %has{j} = scalar.andi %has_rel{j}, %has_token{j} : i1
    %x{j} = scf.if %has{j} -> (f32) {{
      %src{j} = index.sub %token, %back{j} : index
      %bsrc{j} = index.assume %src{j} [lt(%src{j}, %tokens)] : index
      %v{j} = view.load %in_view[%bsrc{j}, %col] : view<[%tokens]x{NIN}xf32> -> f32
      scf.yield %v{j} : f32
    }} else {{
      %h{j} = scf.if %fresh -> (f32) {{
        scf.yield %zero_f : f32
      }} else {{
        %hk{j}a = index.constant {K - 1 - back} : index
        %hk{j}b = index.add %hk{j}a, %rel : index
        %hk{j} = index.assume %hk{j}b [range(%hk{j}b, 0, {K - 2})] : index
        %hv{j} = view.load %hist_view[%hk{j}, %ch] : view<{K - 1}x{C}xf32> -> f32
        scf.yield %hv{j} : f32
      }}
      scf.yield %h{j} : f32
    }}
    %acc{j} = scalar.fmaf %w{j}, %x{j}, {"%bias_c" if j == 0 else f"%acc{j - 1}"} : f32""")
    T.append(f"""
// out[t, c] = silu(bias[c] + sum_j w[c, j] xBC[t - (K-1) + j, c]); xBC is zxbcdt's columns {DI}..{DI + C - 1};
// inputs before the span come from the history.
kernel.def export("g_m2_conv") @g_m2_conv(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%tokens, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %zx: buffer, %weight: buffer, %bias: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %c256b = index.constant 256 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256b : index
  %c_raw = index.add %thread, %cblk_off : index
  %cC = index.constant {C} : index
  %in_c = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %live, %in_c : i1
  scf.if %go {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {C - 1})] : index
    %xoff = index.constant {DI} : index
    %col_v = index.add %ch, %xoff : index
    %col = index.assume %col_v [range(%col_v, {DI}, {DI + C - 1})] : index
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant {LB} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {SB} : offset
    %history_at = index.add %reader, %history_skip : offset
    %hist_view = buffer.view %arena[%history_at] : buffer -> view<{K - 1}x{C}xf32>
    %in_view = buffer.view %zx[%zero] : buffer -> view<[%tokens]x{NIN}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{C}xf32>
    %w_view = buffer.view %weight[%zero] : buffer -> view<{C}x{K}xf32>
    %b_view = buffer.view %bias[%zero] : buffer -> view<{C}xf32>
    %bias_c = view.load %b_view[%ch] : view<{C}xf32> -> f32
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
{chr(10).join(taps)}
    %silu = scalar.siluf<afn> %acc{K - 1} : f32
    view.store %silu, %out_view[%token, %ch] : f32, view<[%tokens]x{C}xf32>
  }}
  kernel.return
}}
""")
    # ---- history commit: the last K-1 xBC inputs of each span (after g_m2_conv read the old ones)
    reads, writes = [], []
    for k in range(K - 1):
        reads.append(f"""    %need{k} = index.constant {K - 1 - k} : index
    %has{k} = index.cmp uge, %length, %need{k} : index
    %val{k} = scf.if %has{k} -> (f32) {{
      %off{k}a = index.add %first, %length : index
      %src{k} = index.sub %off{k}a, %need{k} : index
      %bsrc{k} = index.assume %src{k} [lt(%src{k}, %tokens)] : index
      %v{k} = view.load %in_view[%bsrc{k}, %col] : view<[%tokens]x{NIN}xf32> -> f32
      scf.yield %v{k} : f32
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
    }}""")
        writes.append(f"    view.store %val{k}, %new_view[{k}, %ch] : f32, view<{K - 1}x{C}xf32>")
    T.append(f"""
kernel.def export("g_m2_conv_commit") @g_m2_conv_commit(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%spans, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %zx: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %c256b = index.constant 256 : index
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %cblk_id = kernel.workgroup.id<y> : index
  %cblk_off = index.mul %cblk_id, %c256b : index
  %c_raw = index.add %thread, %cblk_off : index
  %cC = index.constant {C} : index
  %in_c = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %active, %in_c : i1
  scf.if %go {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {C - 1})] : index
    %xoff = index.constant {DI} : index
    %col_v = index.add %ch, %xoff : index
    %col = index.assume %col_v [range(%col_v, {DI}, {DI + C - 1})] : index
    %layer_stride = index.constant {LB} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {SB} : offset
    %old_at = index.add %reader, %history_skip : offset
    %new_at = index.add %writer, %history_skip : offset
    %old_view = buffer.view %arena[%old_at] : buffer -> view<{K - 1}x{C}xf32>
    %new_view = buffer.view %arena[%new_at] : buffer -> view<{K - 1}x{C}xf32>
    %in_view = buffer.view %zx[%zero] : buffer -> view<[%tokens]x{NIN}xf32>
{chr(10).join(reads)}
{chr(10).join(writes)}
  }}
  kernel.return
}}
""")
    # ---- selective scan: workgroup (head, 4-column tile of head_dim, span) of 32 lanes; lane owns state rows lane + 32m
    loads, upd = [], []
    for m in range(RN):
        loads.append(f"""    %nb{m}c = index.constant {32 * m} : index
    %nb{m} = index.add %b_col0, %nb{m}c : index
    %nc{m} = index.add %c_col0, %nb{m}c : index
    %b{m} = view.load %x_view[%tabs, %nb{m}] : view<[%tokens]x{C}xf32> -> f32
    %cv{m} = view.load %x_view[%tabs, %nc{m}] : view<[%tokens]x{C}xf32> -> f32
    %bv{m} = vector.splat %b{m} : vector<4xf32>
    %cvv{m} = vector.splat %cv{m} : vector<4xf32>
    %dec{m} = vector.mulf %old{m}, %decay_vector : vector<4xf32>
    %up{m} = vector.mulf %bv{m}, %xdt : vector<4xf32>
    %new{m} = vector.addf %dec{m}, %up{m} : vector<4xf32>
    %ot{m} = vector.mulf %new{m}, %cvv{m} : vector<4xf32>""")
    osum = "%ot0"
    for m in range(1, RN):
        upd.append(f"    %os{m} = vector.addf {osum}, %ot{m} : vector<4xf32>"); osum = f"%os{m}"
    state_idx = "  %si0 = index.add %state_index0, %c0 : index\n" + "\n".join(f"""  %si{m}c = index.constant {32 * m} : index
  %si{m} = index.add %state_index0, %si{m}c : index""" for m in range(1, RN))
    gathers = "\n".join(f"    %g{m} = vector.gather %state_view[%si{m}][%column_offsets] : view<{HV * P * N}xf32>, vector<4xindex> -> vector<4xf32>" for m in range(RN))
    scatters = "\n".join(f"  vector.scatter %final{m}, %next_view[%si{m}][%column_offsets] : vector<4xf32>, view<{HV * P * N}xf32>, vector<4xindex>" for m in range(RN))
    v4 = ", ".join(["vector<4xf32>"] * RN)
    T.append(f"""
// y[t, h*P + p] = sum_n S[p][n] C[n] + D[h] x[p] after S = S exp(dt A[h]) + B[n] x[p] dt, over the span's tokens in order.
kernel.def export("g_m2_scan") @g_m2_scan(%spans: index) {{
  %c1 = index.constant 1 : index
  %heads = index.constant {HV} : index
  %tiles = index.constant {P // 4} : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%heads, %tiles, %spans) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %x: buffer, %zx: buffer, %ssm_a: buffer, %dt_bias: buffer, %ssm_d: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %head_id = kernel.workgroup.id<x> : index
  %h = index.assume %head_id [range(%head_id, 0, {HV - 1})] : index
  %tile_id = kernel.workgroup.id<y> : index
  %tile = index.assume %tile_id [range(%tile_id, 0, {P // 4 - 1})] : index
  %span_id = kernel.workgroup.id<z> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c4 = index.constant 4 : index
  %zero_f = scalar.constant 0.0 : f32
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  scf.if %active {{
  %layer_stride = index.constant {LB} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %zx_view = buffer.view %zx[%zero] : buffer -> view<[%tokens]x{NIN}xf32>
  %a_view = buffer.view %ssm_a[%zero] : buffer -> view<{HV}xf32>
  %bias_view = buffer.view %dt_bias[%zero] : buffer -> view<{HV}xf32>
  %d_view = buffer.view %ssm_d[%zero] : buffer -> view<{HV}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{DI}xf32>
  %state_view = buffer.view %arena[%reader] : buffer -> view<{HV * P * N}xf32>
  %next_view = buffer.view %arena[%writer] : buffer -> view<{HV * P * N}xf32>
  %cn = index.constant {N} : index
  %cp = index.constant {P} : index
  %column_offsets = vector.iota %c0 step %cn : vector<4xindex>
  %hpg = index.constant {HV // NG} : index
  %grp = index.div %h, %hpg : index
  %grp_base = index.mul %grp, %cn : index
  %b_skip = index.constant {DI} : index
  %c_skip = index.constant {DI + NG * N} : index
  %b_base = index.add %b_skip, %grp_base : index
  %c_base = index.add %c_skip, %grp_base : index
  %b_col0 = index.add %b_base, %lane : index
  %c_col0 = index.add %c_base, %lane : index
  %column_base = index.mul %tile, %c4 : index
  %head_columns = index.mul %h, %cp : index
  %x_channel = index.add %head_columns, %column_base : index
  %state_column_base = index.mul %x_channel, %cn : index
  %state_index0 = index.add %state_column_base, %lane : index
{state_idx}
  %zero4 = vector.splat %zero_f : vector<4xf32>
  {", ".join(f"%init{m}" for m in range(RN))} = scf.if %fresh -> ({v4}) {{
    scf.yield {", ".join(["%zero4"] * RN)} : {v4}
  }} else {{
{gathers}
    scf.yield {", ".join(f"%g{m}" for m in range(RN))} : {v4}
  }}
  %a = view.load %a_view[%h] : view<{HV}xf32> -> f32
  %dt_bias_value = view.load %bias_view[%h] : view<{HV}xf32> -> f32
  %d = view.load %d_view[%h] : view<{HV}xf32> -> f32
  %d_vector = vector.splat %d : vector<4xf32>
  %dt_skip = index.constant {DI + C} : index
  %dt_col = index.add %dt_skip, %h : index
  %softplus_cut = scalar.constant 20.0 : f32
  {", ".join(f"%final{m}" for m in range(RN))} = scf.for %step = [%c0 to %length step %c1i]({", ".join(f"%old{m} = %init{m} : vector<4xf32>" for m in range(RN))}) -> ({v4}) {{
    %tabs_value = index.add %first, %step : index
    %tabs = index.assume %tabs_value [lt(%tabs_value, %tokens)] : index
    %dt_raw = view.load %zx_view[%tabs, %dt_col] : view<[%tokens]x{NIN}xf32> -> f32
    %dt_biased = scalar.addf %dt_raw, %dt_bias_value : f32
    %dt_soft = scalar.softplusf<afn> %dt_biased : f32
    %dt_large = scalar.cmpf ogt, %dt_biased, %softplus_cut : f32
    %dt = scf.select %dt_large, %dt_biased, %dt_soft : f32
    %dta = scalar.mulf %dt, %a : f32
    %decay = scalar.expf<afn> %dta : f32
    %decay_vector = vector.splat %decay : vector<4xf32>
    %xv = vector.load %x_view[%tabs, %x_channel] : view<[%tokens]x{C}xf32> -> vector<4xf32>
    %dt_vector = vector.splat %dt : vector<4xf32>
    %xdt = vector.mulf %xv, %dt_vector : vector<4xf32>
{chr(10).join(loads)}
{chr(10).join(upd)}
    %output = kernel.workgroup.reduce<addf> {osum} : vector<4xf32>
    %leader = index.cmp eq, %lane, %c0 : index
    scf.if %leader {{
      %skip = vector.mulf %xv, %d_vector : vector<4xf32>
      %y = vector.addf %output, %skip : vector<4xf32>
      vector.store %y, %out_view[%tabs, %x_channel] : vector<4xf32>, view<[%tokens]x{DI}xf32>
    }}
    scf.yield {", ".join(f"%new{m}" for m in range(RN))} : {v4}
  }}
{scatters}
  }}
  kernel.return
}}
""")
    # ---- gate then grouped RMSNorm: o = rmsnorm_group(y * silu(z)) * w; padding tokens get zeros
    WL = max(w for w in (256, 128, 64, 32) if GS % w == 0)
    RG = GS // WL
    nl = "\n".join(f"""  %gi{m}c = index.constant {WL * m} : index
  %gd{m} = index.add %lane, %gi{m}c : index
  %gc{m}v = index.add %gbase, %gd{m} : index
  %gc{m} = index.assume %gc{m}v [range(%gc{m}v, 0, {DI - 1})] : index
  %r{m} = view.load %raw_view[%token, %gc{m}] : view<[%tokens]x{DI}xf32> -> f32
  %z{m} = view.load %zx_view[%token, %gc{m}] : view<[%tokens]x{NIN}xf32> -> f32
  %zs{m} = scalar.siluf<afn> %z{m} : f32
  %gy{m} = scalar.mulf %r{m}, %zs{m} : f32
  %ss{m} = scalar.fmaf %gy{m}, %gy{m}, {"%zero_f" if m == 0 else f"%ss{m - 1}"} : f32""" for m in range(RG))
    nw = "\n".join(f"""  %wd{m} = view.load %w_view[%gc{m}] : view<{DI}xf32> -> f32
  %n{m}a = scalar.mulf %gy{m}, %inv : f32
  %n{m} = scalar.mulf %n{m}a, %wd{m} : f32
  %res{m} = scf.select %live, %n{m}, %zero_f : f32""" for m in range(RG))
    nw += "\n" + "\n".join(f"  view.store %res{m}, %o_view[%token, %gc{m}] : f32, view<[%tokens]x{DI}xf32>" for m in range(RG))
    T.append(f"""
kernel.def export("g_m2_norm_gate") @g_m2_norm_gate(%tokens: index) {{
  %c1 = index.constant 1 : index
  %groups = index.constant {NG} : index
  %lanes = index.constant {WL} : index
  kernel.launch.config workgroups(%tokens, %groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %raw: buffer, %zx: buffer, %weight: buffer, %o: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %group_id = kernel.workgroup.id<y> : index
  %g = index.assume %group_id [range(%group_id, 0, {NG - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {WL - 1})] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %eps = scalar.constant {eps!r} : f32
  %count = scalar.constant {float(GS)!r} : f32
  %cgs = index.constant {GS} : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %raw_view = buffer.view %raw[%zero] : buffer -> view<[%tokens]x{DI}xf32>
  %zx_view = buffer.view %zx[%zero] : buffer -> view<[%tokens]x{NIN}xf32>
  %o_view = buffer.view %o[%zero] : buffer -> view<[%tokens]x{DI}xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{DI}xf32>
  %gbase = index.mul %g, %cgs : index
{nl}
  %sum = kernel.workgroup.reduce<addf> %ss{RG - 1} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
{nw}
  kernel.return
}}
""")
    return "\n".join(T)
