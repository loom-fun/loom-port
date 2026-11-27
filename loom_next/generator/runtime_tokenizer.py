"""tokenizer.json in a form loom-serve's tokenizer loads, tokenizing as HF tokenizers does (build.py applies it): exactly,
except for the third rewrite below, which the runtime leaves no exact form for.

Rewrites, each a no-op unless the file has that shape:
- a pre-tokenizer regex `(?:X)+(?!X)` becomes `(?:X)+`: the negative lookahead of exactly the group a greedy repetition
  just stopped on can never fail (the repetition stops only where X does not match), so both match the same text. The
  runtime's regex engine rejects a group inside a lookahead (Laguna's newline split `(?:\\r?\\n)+(?!\\r?\\n)`). X holds no
  parentheses and does not end in a backslash.
- a positive lookahead on major categories before a negated ASCII class, `(?=[\\p{L}\\p{M}])([^a-z])`, becomes one negated
  class, `([^a-z\\s\\p{N}\\p{P}\\p{S}\\p{Z}\\p{C}])`: every codepoint has exactly one major category, so "in L or M and not
  a-z" is "not a-z and in none of the other categories"; \\s joins because the runtime gives non-ASCII whitespace its
  own class, and all whitespace is Z or C. The runtime has no positive lookahead ("unknown group type (?"); llama.cpp
  writes Tekken's and GPT-4o's letter-case classes so. Only when the lookahead names neither Z nor C.
- a normalizer `Replace` of `(?<!\\n)^` (the start of the text: Onig's ^ is a line start) becomes a `Prepend` of its
  content; the runtime has no lookbehind (llm-jp-4's SentencePiece prefix space). In the decoder, which takes no regex
  `Replace` at all, a regex without metacharacters becomes a `String` one and `(?<!\\n)^X` -> "" after `Fuse` (one
  string) a `Strip` of one leading X, as generate() writes for SentencePiece.
- a BPE model's `unk_token` that is neither in the vocabulary nor an added token is dropped: HF never emits it (it has
  no id), and the runtime refuses to load it (Laguna: "[UNK]").
- a character class with more non-ASCII codepoints and ranges than the runtime's regex holds
  (IREE_TOKENIZER_UTIL_REGEX_MAX_CHAR_CLASS_RANGES, 10, per class and per DFA state, so no alternation of smaller classes
  loads either; ASCII members are a bitmap, \\p{...} categories are major ones only) is APPROXIMATED by at most 10
  ranges: each kept range spans consecutive member ranges (taking in the gaps between them), the rest are dropped,
  chosen to change the membership of the fewest codepoints, weighted 1 below U+0800 and in the fullwidth forms, 0.1
  elsewhere in the BMP and 0.01 above it (DeepSeek-V2's cased-letter class, 85 ranges: Latin, Greek, Cyrillic,
  Armenian, Latin Extended Additional and fullwidth Latin stay members; µ, ligatures, letterlike symbols and some rare
  scripts are dropped; ×, ÷ and a few Greek / Cyrillic signs join). Negated classes stay.

usage: python runtime_tokenizer.py   (self-check)
"""
import re

_REDUNDANT_LOOKAHEAD = re.compile(r"\(\?:([^()]*[^()\\])\)\+\(\?!\1\)")
_CATEGORY_LOOKAHEAD = re.compile(r"\(\?=\[((?:\\p\{[LMNPS]\})+)\]\)\(\[\^([\x20-\x5a\x5e-\x7e]+)\]\)")
CLASS_RANGES = 10


def _category_class(m):
    cats = set(re.findall(r"\{(\w)\}", m.group(1)))
    rest = "".join("\\p{" + c + "}" for c in "NPSZCLM" if c not in cats)
    return f"([^{m.group(2)}\\s{rest}])"


def _class_atom(p, i):
    """(text, codepoint or None, end) of the class member at p[i]: a literal or escaped character has a codepoint,
    a shorthand (\\s, \\p{L}, ...) has none."""
    if p[i] != "\\":
        return p[i], ord(p[i]), i + 1
    c = p[i + 1]
    if c in "pP" and i + 2 < len(p) and p[i + 2] == "{":
        j = p.index("}", i) + 1
        return p[i:j], None, j
    if c in "sSdDwW":
        return p[i:i + 2], None, i + 2
    if c in "ux":
        n = 4 if c == "u" else 2
        return p[i:i + 2 + n], int(p[i + 2:i + 2 + n], 16), i + 2 + n
    return p[i:i + 2], {"n": 10, "r": 13, "t": 9, "f": 12, "v": 11}.get(c, ord(c)), i + 2


def _split_classes(p):
    out, i = [], 0
    while i < len(p):
        if p[i] == "\\":
            out.append(p[i:i + 2]); i += 2
            continue
        if p[i] != "[" or p.startswith("[^", i):
            if p[i] == "[":   # a negated class: copied through to its end
                j = i + 2 + (p[i + 2:i + 3] == "]")
                while p[j] != "]":
                    j += 2 if p[j] == "\\" else 1
                out.append(p[i:j + 1]); i = j + 1
            else:
                out.append(p[i]); i += 1
            continue
        j, narrow, wide = i + 1, [], []   # ASCII members and shorthands (text); non-ASCII ranges (first, last)
        while p[j] != "]" or j == i + 1:
            text, lo, j = _class_atom(p, j)
            hi = lo
            if lo is not None and p[j] == "-" and p[j + 1] != "]":
                text2, hi, j = _class_atom(p, j + 1)
                text += "-" + text2
            if hi is None or hi < 0x80:
                narrow.append(text)
            elif lo < 0x80:
                narrow.append(f"\\u{lo:04x}-\\u007f"); wide.append((0x80, hi))
            else:
                wide.append((lo, hi))
        if len(wide) <= CLASS_RANGES:
            out.append(p[i:j + 1])
        else:
            kept = _fit_ranges(sorted(wide))
            out.append("[" + "".join(narrow) + "".join(chr(a) if a == b else f"{chr(a)}-{chr(b)}" for a, b in kept) + "]")
            APPROXIMATED.append((len(wide), _changed(wide, kept)))
        i = j + 1
    return "".join(out)


def _weight(a, b):
    """The weight of codepoints a..b (see the module docstring)."""
    w = 0.0
    for lo, hi, x in ((0, 0x7FF, 1.0), (0x800, 0xFEFF, 0.1), (0xFF00, 0xFFEF, 1.0), (0xFFF0, 0xFFFF, 0.1), (0x10000, 0x10FFFF, 0.01)):
        w += x * max(0, min(b, hi) - max(a, lo) + 1)
    return w


def _fit_ranges(r):
    """At most CLASS_RANGES ranges approximating the sorted ranges r (dynamic program over r: drop a range, or start a
    kept range spanning r[i..j])."""
    n = len(r)
    T = [None] * n + [[(0.0, ())] * (CLASS_RANGES + 1)]   # T[i][k]: (cost, ranges) for r[i:] with at most k ranges
    for i in range(n - 1, -1, -1):
        T[i] = []
        for k in range(CLASS_RANGES + 1):
            best = (T[i + 1][k][0] + _weight(*r[i]), T[i + 1][k][1])
            gap = 0.0
            for j in range(i, n if k else i):
                if j > i:
                    gap += _weight(r[j - 1][1] + 1, r[j][0] - 1)
                c, kept = T[j + 1][k - 1]
                if gap + c < best[0]:
                    best = (gap + c, ((r[i][0], r[j][1]),) + kept)
            T[i].append(best)
    return list(T[0][CLASS_RANGES][1])


def _changed(wide, kept):
    """Codepoints whose membership the approximation changes."""
    inside = lambda c, rs: any(a <= c <= b for a, b in rs)
    edges = sorted({a for a, _ in wide + kept} | {b + 1 for _, b in wide + kept})
    return sum(e2 - e1 for e1, e2 in zip(edges, edges[1:]) if inside(e1, wide) != inside(e1, kept))


APPROXIMATED = []   # (non-ASCII ranges, codepoints changed) per class runtime_regex approximated


def runtime_regex(pattern):
    pattern = _CATEGORY_LOOKAHEAD.sub(_category_class, pattern)
    return _split_classes(_REDUNDANT_LOOKAHEAD.sub(lambda m: f"(?:{m.group(1)})+", pattern))


def _rewrite_normalizer(node):
    """The normalizer node with each Replace of (?<!\\n)^ as a Prepend; -> (node, number of changes)."""
    if not isinstance(node, dict):
        return node, 0
    if node.get("type") == "Replace" and (node.get("pattern") or {}).get("Regex") == r"(?<!\n)^":
        return {"type": "Prepend", "prepend": node["content"]}, 1
    if node.get("type") == "Sequence":
        n = 0
        for i, sub in enumerate(node.get("normalizers") or []):
            node["normalizers"][i], k = _rewrite_normalizer(sub)
            n += k
        return node, n
    return node, 0


def _rewrite_decoder(node):
    """The decoder node with its regex Replaces in String / Strip form where exact; -> (node, number of changes)."""
    if not isinstance(node, dict) or node.get("type") != "Sequence":
        return node, 0
    n, fused = 0, False
    for i, sub in enumerate(node.get("decoders") or []):
        fused = fused or sub.get("type") == "Fuse"
        rx = (sub.get("pattern") or {}).get("Regex") if sub.get("type") == "Replace" else None
        if rx is None:
            continue
        if not re.search(r"[\\^$.|?*+()\[\]{}]", rx):
            node["decoders"][i] = dict(sub, pattern={"String": rx})
            n += 1
        elif fused and sub.get("content") == "" and re.fullmatch(r"\(\?<!\\n\)\^[^\\^$.|?*+()\[\]{}]", rx):
            node["decoders"][i] = {"type": "Strip", "content": rx[-1], "start": 1, "stop": 0}
            n += 1
    return node, n


def rewrite_tokenizer(tok):
    """Rewrites a tokenizer.json dict in place; returns the number of changes."""
    n = 0
    def walk(node):
        nonlocal n
        if isinstance(node, dict):
            pat = node.get("pattern")
            if isinstance(pat, dict) and isinstance(pat.get("Regex"), str):
                new = runtime_regex(pat["Regex"])
                n += new != pat["Regex"]
                pat["Regex"] = new
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    del APPROXIMATED[:]
    walk(tok.get("pre_tokenizer"))
    for ranges, changed in APPROXIMATED:
        print(f"WARNING: tokenizer: a pre-tokenizer character class of {ranges} non-ASCII ranges approximated by {CLASS_RANGES} "
              f"(loom-serve's regex limit): {changed} codepoints change membership, text in them may tokenize differently")
    if tok.get("normalizer"):
        tok["normalizer"], k = _rewrite_normalizer(tok["normalizer"])
        n += k
    if tok.get("decoder"):
        tok["decoder"], k = _rewrite_decoder(tok["decoder"])
        n += k
    model = tok.get("model") or {}
    unk = model.get("unk_token")
    if unk is not None and unk not in model.get("vocab", {}) and unk not in {t["content"] for t in tok.get("added_tokens", [])}:
        model["unk_token"] = None
        n += 1
    return n


if __name__ == "__main__":
    texts = ["a\n\nb", "\r\n\r\nx\n", "x\r\ry\n\r\n\nz", "\n", "no newline", "a\r\n\rb\n\n\n", "abab aab ab", "aaab"]
    cases = {r"(?:\r?\n)+(?!\r?\n)": r"(?:\r?\n)+", r"(?:ab|a)+(?!ab|a)": r"(?:ab|a)+",
             r"\s+(?!\S)|\s+": None, r"(?:a)+(?!b)": None, r"(?:\r?\n)+?(?!\r?\n)": None}
    for src, want in cases.items():
        got = runtime_regex(src)
        assert got == (want or src), (src, got)
        for t in texts:
            assert [m.span() for m in re.finditer(src, t)] == [m.span() for m in re.finditer(got, t)], (src, t)
    few = "".join(f"{chr(a)}-{chr(a + 5)}" for a in range(0x100, 0x100 + 10 * 8, 8))
    many = "".join(f"{chr(a)}-{chr(a + 5)}" for a in range(0x100, 0x100 + 24 * 8, 8)) + "\U00010400-\U0001044f"
    for src in (r"\s?[A-Za-z" + few + r"]+", "[^" + many + "]+", r"\[" + many + "]"):   # within the limit, negated, not a class
        assert runtime_regex(src) == src, src
    got = runtime_regex(r"\s?[A-Za-z\-\]\u00b5\p{N}" + many + "]+")
    body = got[got.index("[") + 1:got.rindex("]")]
    assert got.startswith(r"\s?[A-Za-z\-\]\p{N}") and got.endswith("]+") and body.count("-") - 3 == CLASS_RANGES, got
    assert "\U00010400" not in got and APPROXIMATED[-1][0] == 26, (got, APPROXIMATED)   # the supplementary range weighs least
    assert _fit_ranges([(0x100, 0x105), (0x108, 0x10d)]) == [(0x100, 0x105), (0x108, 0x10d)]
    assert _changed([(0x100, 0x105), (0x108, 0x10d)], [(0x100, 0x10d)]) == 2
    split = lambda r: {"type": "Split", "pattern": {"Regex": r}}
    tok = {"pre_tokenizer": {"type": "Sequence", "pretokenizers": [split(r"(?:\r?\n)+(?!\r?\n)"), split(r"\s+(?!\S)|\s+")]},
           "model": {"type": "BPE", "unk_token": "[UNK]", "vocab": {"a": 0}}, "added_tokens": [{"id": 1, "content": "<unk>"}]}
    assert rewrite_tokenizer(tok) == 2 and tok["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == r"(?:\r?\n)+"
    assert tok["model"]["unk_token"] is None
    for unk in ("a", "<unk>"):   # an unk_token the tokenizer can emit stays
        t2 = {"model": {"unk_token": unk, "vocab": {"a": 0}}, "added_tokens": [{"id": 1, "content": "<unk>"}]}
        assert rewrite_tokenizer(t2) == 0 and t2["model"]["unk_token"] == unk
    print("runtime_tokenizer OK")
