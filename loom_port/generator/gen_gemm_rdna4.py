"""The f16 WMMA spelling of each target, for the WMMA GEMM emitters (gen_gemm.gemm, gemm_big, gemm_big256 and the kernels
gen_moe.py, gen_moe_lfm.py and vision/gen_vision.py specialize from them).

A gfx12 f16 16x16x16 WMMA takes lhs/rhs fragments of vector<8xf16> (gfx11: vector<16xf16>); the accumulator is
vector<8xf32> on both. The lhs comes from vector.fragment.load<lhs> (layout neutral: only the type changes). On gfx11 the rhs
fragment is built from a raw per-lane row load of the weight stage; on gfx12 it is vector.fragment.load<rhs> from a
transposed ([1, C]-strided) view of the same LDS bytes (B[k][n] = W[n][k]) at the tile's row base, the same for every lane.
A gfx12 kernel is `<name>_rdna4` (target(@rdna4), same launch signature); the dual_target.py post-pass tags the gfx11 kernels
and routes each launch.

  RDNA3, RDNA4         the two Wmma spellings; targets() the ones this build emits (LOOM_RDNA4=0: gfx11 only)
  with_rdna4(emit)     emit(Wmma) -> one kernel: the gfx11 kernel, then its gfx12 one (and, GEMM_F16O_ON=swiglu, f16out of it)
"""
import os, re


def enabled():
    return os.environ.get("LOOM_RDNA4", "1") not in ("", "0", "false", "no")


class Wmma:
    def __init__(self, rdna4):
        self.rdna4 = rdna4
        self.frag = "vector<8xf16>" if rdna4 else "vector<16xf16>"   # an lhs / rhs fragment
        self.mma = f"{self.frag}, {self.frag}, vector<8xf32>"          # the vector.mma operand types

    def header(self, name):
        """The kernel.def up to its config arguments."""
        if self.rdna4:
            return f'kernel.def target(@rdna4) export("{name}_rdna4") @{name}_rdna4('
        return f'kernel.def export("{name}") @{name}('

    def stage_view(self, V, buf, R, C):
        """The declaration of the RxC f16 LDS stage V the rhs fragments read (gfx12: and its transposed view V_t)."""
        decl = f"  {V} = buffer.view {buf}[%origin] : buffer -> view<{R}x{C}xf16>"
        if self.rdna4:
            decl += (f"\n  {V}_tl = encoding.layout.strided [1, {C}] : encoding<layout>"
                     f"\n  {V}_t = buffer.view {buf}[%origin] : buffer -> view<{C}x{R}xf16, {V}_tl>")
        return decl

    def rhs(self, ind, rv, frag, V, row, k, R, C, stage=None):
        """The rhs fragment FRAG of rows ROW (this lane's row; gfx12: the tile's, ROW - lane_row) and columns K.. of V.
        stage (gfx12): (S, base, SR), the fragment read from stage S's transposed view (SR rows) at row BASE instead."""
        if not self.rdna4:
            return (f"{ind}{rv} = vector.load {V}[{row}, {k}] : view<{R}x{C}xf16> -> vector<16xf16>\n"
                    f"{ind}{frag} = vector.fragment<rhs> {rv} shape [%c16, %c16] : vector<16xf16>")
        S, base, SR = stage or (V, f"index.sub {row}, %lane_row", R)
        return (f"{ind}{rv}_b = {base} : index\n"
                f"{ind}{frag} = vector.fragment.load<rhs> {S}_t[{k}, {rv}_b] shape [%c16, %c16] : view<{C}x{SR}xf16, {S}_tl> -> vector<8xf16>")


RDNA3, RDNA4 = Wmma(False), Wmma(True)


def targets():
    return (RDNA3, RDNA4) if enabled() else (RDNA3,)


def with_rdna4(emit):
    """emit(Wmma) -> one WMMA kernel text. The gfx11 kernel, then (enabled()) its gfx12 kernel and, for a swiglu kernel with
    GEMM_F16O_ON=swiglu, that kernel's f16-output variant (f16out)."""
    t = emit(RDNA3)
    if not enabled():
        return t
    tw = emit(RDNA4)
    out = t + tw.rstrip("\n") + "\n\n"
    if os.environ.get("GEMM_F16O_ON") == "swiglu" and "swiglu" in t.split("\n", 1)[0]:
        out += f16out(tw).rstrip("\n") + "\n\n"
    return out


def f16out(twin_text):
    """The `<K>_f16o_rdna4` kernel of a swiglu twin `<K>_rdna4`: the f32 result is stored as f16 (an f32 fragment stored into an f16
    view narrows; no row scale: the down GEMM that reads it takes scale 1) and the kernel writes the scales its consumer reads:
    scales_out[row] = (1, 1) for a live row (input scale != 0), (0, 0) for a dead row, from the tile's n-tile 0. It replaces
    `<K>` + g_row_scale_f16[_live] of the f32 result (dual_target group, program.py): no f32 round trip and no second pass."""
    old = re.search(r'kernel\.def target\(@rdna4\) export\("(\w+)"\)', twin_text).group(1)
    assert old.endswith("_rdna4") and "swiglu" in old, old
    new = old[:-len("_rdna4")] + "_f16o_rdna4"
    t = twin_text.replace(f'export("{old}") @{old}(', f'export("{new}") @{new}(', 1)
    assert t.count(", %y: buffer) {") == 1
    t = t.replace(", %y: buffer) {", ", %y: buffer, %scales_out: buffer) {", 1)
    assert t.count("%tile_offset = index.scale %tile_first, %four : index, offset -> offset") == 1
    t = t.replace("%tile_offset = index.scale %tile_first, %four : index, offset -> offset", "%tile_offset = index.scale %tile_first, %two : index, offset -> offset")
    t, n1 = re.subn(r"(view<\d+x\d+x)f32(, %y_layout>)", r"\1f16\2", t)
    assert n1 >= 3, n1
    live = "  %tile_live = scalar.cmpf one, %tile_any, %no_scale : f32\n"
    assert t.count(live) == 1, "f16out needs GEMM_SKIP_PADDING=1 (gen_llm's default): the dead-row scales are written where the tile skip is decided"
    t = t.replace(live, live + """  %so_view = buffer.view %scales_out[%origin] : buffer -> view<[%rows]x2xf32>
  %so_n0 = index.cmp eq, %out_group, %c0 : index
  %so_act = scalar.andi %so_n0, %skip_in : i1
  scf.if %so_act {
    %so_one = scalar.constant 1.0 : f32
    %so_live = scalar.cmpf one, %tile_scale, %no_scale : f32
    %so_val = scf.select %so_live, %so_one, %no_scale : f32
    view.store %so_val, %so_view[%tile_row, %c0] : f32, view<[%rows]x2xf32>
    view.store %so_val, %so_view[%tile_row, %c1] : f32, view<[%rows]x2xf32>
  }
""")
    return t


F16O = os.environ.get("GEMM_F16O", "")   # "swiglu": also emit the f16-output swiglu twins (used through f16o_fuse.py's groups)


def f16o_swiglu(cfg=None):
    """Whether this build fuses the swiglu GEMM with its row scale on gfx12: env GEMM_F16O=swiglu, or the model's llm_config key
    `rdna4_f16_ffn` (GEMM_F16O=0 turns either off). Always False with LOOM_RDNA4=0."""
    e = os.environ.get("GEMM_F16O", "")
    if not enabled() or e.lower() in ("0", "off", "no", "false"):
        return False
    return "swiglu" in e or bool((cfg or {}).get("rdna4_f16_ffn"))
