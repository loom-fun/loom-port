"""Minimal Loom IR splitter and canonicalizer (no SDK needed).

A .loom file is a sequence of top-level blocks that start at column 0 (kernel.def, func.def, template.def,
global.rodata, command.program.def, config.*, ...). Each block is hashed at three abstraction levels:

  L0  raw     comments and blank lines stripped
  L1  alpha   SSA names renamed by first use, the block's own symbol and export name replaced, `@selN_` normalized
  L2  shape   L1 with every numeric literal (constants, type dims, digits inside symbol names) replaced by `#`;
              the literals are kept, in order, as the block's parameter vector

Two blocks with the same L2 hash are the same kernel up to numbers: a donor's kernel re-specializes to a target
exactly when the target's numbers can be computed (see holes.py).
"""
import hashlib
import re

START = re.compile(r"^(kernel\.def|func\.def|func\.decl|template\.def|template\.decl|global\.rodata|"
                   r"command\.program|config\.def|config\.decl|target\.decl|amdgpu\.target)\b")
SYM = re.compile(r"@([A-Za-z_][\w.]*)")
SSA = re.compile(r"%[A-Za-z_]\w*|%\d+")
COMMENT = re.compile(r"//.*$")
NUM = re.compile(r"(?<![A-Za-z_\d.#])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z_\d])|(?<=x)\d+(?=[x>\]])")
SYMDIGITS = re.compile(r"\d+")


class Block:
    __slots__ = ("kind", "name", "target", "text", "lines", "l0", "l1", "l2", "consts", "callees", "file")

    def __repr__(self):
        return f"<{self.kind} {self.name} {self.lines}L>"


def split(text):
    cur, out = [], []
    for line in text.splitlines():
        if START.match(line) and cur:
            out.append(cur)
            cur = []
        cur.append(line)
    if cur:
        out.append(cur)
    return ["\n".join(b) for b in out if START.match(b[0])]


def _h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def header(first):
    m = START.match(first)
    kind = m.group(1)
    if kind == "command.program":
        kind = "command.program"
    tgt = re.search(r"target\(@(\w+)\)", first)
    names = SYM.findall(first)
    # the defined symbol: the last @name before the first '(' after the keyword (skips target(@x) and template<@x>)
    name = None
    for n in names:
        if tgt and n == tgt.group(1):
            continue
        name = n
    if kind.startswith("template.def"):
        name = names[-1] if names else None
    return kind, name, tgt.group(1) if tgt else None


def canon(text, kind, name):
    lines = [COMMENT.sub("", l).rstrip() for l in text.splitlines()]
    lines = [l for l in lines if l.strip()]
    l0 = "\n".join(lines)
    # alpha-rename SSA values
    ren = {}

    def rs(m):
        k = m.group(0)
        if k not in ren:
            ren[k] = f"%v{len(ren)}"
        return ren[k]
    s = SSA.sub(rs, l0)
    if name:
        s = s.replace("@" + name + "(", "@SELF(").replace("@" + name + " ", "@SELF ")
        s = re.sub(r'export\("[^"]*"\)', 'export(SELF)', s)
    s = re.sub(r"@sel\d+_", "@sel#_", s)
    l1 = s
    consts = []

    def rn(m):
        consts.append(m.group(0))
        return "#"
    s2 = NUM.sub(rn, l1)

    def rsym(m):
        return "@" + SYMDIGITS.sub(lambda d: (consts.append(d.group(0)), "#")[1], m.group(1))
    s2 = SYM.sub(rsym, s2)
    return l0, l1, s2, consts


def parse(text, file=None):
    blocks = []
    for raw in split(text):
        b = Block()
        b.kind, b.name, b.target = header(raw.splitlines()[0])
        b.text = raw
        b.file = file
        b.lines = raw.count("\n") + 1
        l0, l1, l2, consts = canon(raw, b.kind, b.name)
        b.l0, b.l1, b.l2 = _h(l0), _h(l1), _h(l2)
        b.consts = consts
        b.callees = sorted({n for n in SYM.findall(raw) if n != b.name})
        blocks.append(b)
    return blocks


def family(name):
    """Kernel family from a generated name: digits and shape suffixes dropped (g_mv_q4_k_k1024_t4_q8_r1 -> g_mv_q4_k_k_t_q8_r)."""
    if not name:
        return None
    n = re.sub(r"^sel\d+_", "", name)
    n = re.sub(r"_(rdna[34]|rdna3|gfx\w+)$", "", n)
    return re.sub(r"\d+", "", n)
