"""The RDNA4 (gfx12) flash2 kernels, which gen_flash2.py and gen_flash2s.py emit with FLASH2_ARCH=rdna4 (R4, OP, LANE_H8).

The gfx11 kernels assume RDNA3's WMMA layouts: the 16x16 f32 result holds, in lane l, column l % 16 and rows
2i + l / 16 (element i), and the f16 operands are vector<16xf16> (a lane holds all 16 k, both lane halves alike).
gfx12 holds rows i + 8 * (l / 16) in the result and vector<8xf16> operands whose lane l holds k = 8 * (l / 16) + j.
The result layout of S^T (rows = keys) therefore IS the rhs layout of P^T (k = keys): the softmax weights of a lane
are its P^T fragment as they are, so the xor-16 shuffles and the even/odd interleave of the gfx11 kernel disappear.
Row reductions stay in-lane plus one xor-16 shuffle (the lane pair of a column), the key positions of a lane's
elements are 8 * half + i, and a lane's V^T keys (the masked path's zeroing) are 8 * half + j.
"""
import re


def twin_names(text):
    """kernel.def export("K") @K( -> kernel.def target(@rdna4) export("K_rdna4") @K_rdna4(  (same launch signature)."""
    return re.sub(r'kernel\.def export\("(\w+)"\) @(\w+)\(', r'kernel.def target(@rdna4) export("\1_rdna4") @\2_rdna4(', text)


def twin_env(environ):
    """The environment of the generator run that emits the gfx12 twin. A per-target choice (choices.py per_target) whose value
    differs between the families reaches the build as <ENV> (the gfx11 kernel) and <ENV>__RDNA4 (this twin): the twin's value
    replaces the base variable ("" unsets it)."""
    env = dict(environ)
    for k in [k for k in env if k.endswith("__RDNA4")]:
        v = env.pop(k)
        if v == "":
            env.pop(k[:-len("__RDNA4")], None)
        else:
            env[k[:-len("__RDNA4")]] = v
    return env
