"""A Hugging Face tokenizer.json from the GGUF's own tokenizer.ggml.* metadata, tokenizing as llama.cpp does.

llama.cpp never reads a tokenizer.json: it rebuilds the tokenizer from the GGUF (src/llama-vocab.cpp). The same rules,
written as tokenizer.json components:
  llama (SentencePiece)  BPE over the vocabulary with merges ranked by the merged piece's score, byte fallback, the
                         prefix space (tokenizer.ggml.add_space_prefix, default true) and ' ' -> U+2581
  gpt2                   byte-level BPE with the GGUF's merges, split first by the regexes llama.cpp gives the GGUF's
                         tokenizer.ggml.pre (llama.cpp's default regexes when the GGUF names none)
  gemma4                 BPE with byte fallback over ' ' -> U+2581 text, no byte-level encoding
The pre-tokenizer names, flags and regexes are llama-vocab.cpp's, at the commit llama_vocab.json pins (refresh it with
`python -m loom_next.gguf_tokenizer --refresh [COMMIT]`). Control and user-defined tokens (types 3, 4) are added tokens.
No post-processor: Loom adds BOS from the chat block, not the tokenizer. Their lstrip/rstrip, which no GGUF field
records, follow llama.cpp's model-name rules (Phi-3: rstrip), or the Hugging Face tokenizer.json port cross-checks with.
"""
import json
import os
import re
import sys

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama_vocab.json")
SPACE = "\u2581"
# probe texts for comparing two tokenizers (special tokens are added per vocabulary, see probe())
PROBE = [
    "Hello, world! How are you?", "def f(x):\n    return x**2  # \U0001F600", "Привет мир 你好 1234567",
    "  spaces   and\ttabs\n\n\nnewlines", "The year 2024 had 366 days; ok?",
    "I'm sure they'll say we've done it, didn't we? I'D LIKE THAT.", " leading space", "trailing space ",
    "\n\nstarts with newlines", "こんにちは世界。カタカナとひらがな。", "안녕하세요 세계", "مرحبا بالعالم",
    "Ünïcödé àccents ñ ß Ø", "https://example.com/path?q=1&b=2#frag", "3.14159 1,000,000 0x1F 1e-9 12345678901234567890",
    '<html><body class="x">Text</body></html>', "for (int i = 0; i < n; ++i) {\n\tsum += a[i];\n}",
    "\U0001F44D\U0001F3FD\U0001F468\u200d\U0001F469\u200d\U0001F467\u200d\U0001F466 \U0001F1FA\U0001F1F8", "a\r\nb\rc",
    "    indented code\n        more", "word" * 40, "!!! ??? ... --- ***", "\ufb01 ligature \u210c \u2460", "   ", "x",
    "The quick brown fox jumps over the lazy dog. " * 3, "Ελληνικά και हिन्दी और ภาษาไทย",
    "snake_case camelCase PascalCase kebab-case CONSTANT_CASE",
]


def table():
    with open(TABLE, encoding="utf-8") as f:
        return json.load(f)


def _added(tokens, types):
    return [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
             "special": y == 3} for i, (t, y) in enumerate(zip(tokens, types)) if y in (3, 4)]


def spm_merges(tokens, scores, types):
    """SentencePiece merges as llama.cpp ranks them: every split of a normal piece into two normal pieces, the merged
    piece's higher score first (then lower ids)."""
    vocab = {t: i for i, t in enumerate(tokens) if types[i] in (1, 6)}
    out = []
    for i, piece in enumerate(tokens):
        if types[i] != 1 or len(piece) < 2:
            continue
        for k in range(1, len(piece)):
            l, r = vocab.get(piece[:k]), vocab.get(piece[k:])
            if l is not None and r is not None and types[l] == 1 and types[r] == 1:
                out.append((-scores[i], i, l, r))
    out.sort()
    return [[tokens[l], tokens[r]] for _, _, l, r in out]


def _bpe(vocab, merges, byte_fallback, ignore_merges=False, unk=None, fuse_unk=False):
    return {"type": "BPE", "dropout": None, "unk_token": unk, "continuing_subword_prefix": None, "end_of_word_suffix": None,
            "fuse_unk": fuse_unk, "byte_fallback": byte_fallback, "ignore_merges": ignore_merges, "vocab": vocab,
            "merges": merges}


def generate(g):
    """g: a parsed GGUF header (gguf_file.GGUF). -> (tokenizer.json dict, None, gaps) or (None, why not, []).
    gaps: what the GGUF does not record, for which llama.cpp's default was taken."""
    tok, why, gaps = _generate(g)
    name = (g.get("general.name", errors="replace") or "").lower()
    if tok and ("phi-3" in name or "phi3" in name):   # llama-vocab.cpp sets token attributes by model name
        for a in tok["added_tokens"]:
            a["rstrip"] = a["content"] not in ("<unk>", "<s>", "<|endoftext|>")
    return tok, why, gaps


def adopt_strip(gen, hf_tok):
    """gen with the lstrip/rstrip of hf_tok's added tokens of the same id and content (no GGUF field records them;
    llama.cpp guesses them from the model name). -> (tok, how many tokens changed)."""
    flags = {(a["id"], a["content"]): (a.get("lstrip", False), a.get("rstrip", False)) for a in hf_tok.get("added_tokens", [])}
    tok, n = json.loads(json.dumps(gen)), 0
    for a in tok["added_tokens"]:
        f = flags.get((a["id"], a["content"]))
        if f and f != (a["lstrip"], a["rstrip"]):
            a["lstrip"], a["rstrip"] = f
            n += 1
    return tok, n


def _generate(g):
    model = g.get("tokenizer.ggml.model")
    if "tokenizer.ggml.tokens" not in g:
        return None, "no tokenizer.ggml.tokens", []
    tokens = g.strings("tokenizer.ggml.tokens", "replace")
    types = g.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    vocab = {t: i for i, t in enumerate(tokens)}   # a duplicated piece maps to its last id, as llama.cpp's token_to_id
    tok = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": _added(tokens, types),
           "post_processor": None}
    gaps = []
    if model == "llama":
        if "tokenizer.ggml.add_space_prefix" not in g:
            gaps.append("tokenizer.ggml.add_space_prefix")
        space = g.get("tokenizer.ggml.add_space_prefix", True)
        unk = g.get("tokenizer.ggml.unknown_token_id", 0)
        scores = g.get("tokenizer.ggml.scores") or [0.0] * len(tokens)
        tok["normalizer"] = {"type": "Sequence", "normalizers": ([{"type": "Prepend", "prepend": SPACE}] if space else [])
                             + [{"type": "Replace", "pattern": {"String": " "}, "content": SPACE}]}
        tok["pre_tokenizer"] = None
        tok["decoder"] = {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": SPACE}, "content": " "},
                                                           {"type": "ByteFallback"}, {"type": "Fuse"}]
                          + ([{"type": "Strip", "content": " ", "start": 1, "stop": 0}] if space else [])}
        tok["model"] = _bpe(vocab, spm_merges(tokens, scores, types), True, unk=tokens[unk] if unk < len(tokens) else None,
                            fuse_unk=True)
        return tok, None, gaps
    if model not in ("gpt2", "gemma4"):
        return None, f"tokenizer.ggml.model {model!r} is not generated (llama, gpt2 and gemma4 are)", []
    t = table()
    pre = "gemma4" if model == "gemma4" else g.get("tokenizer.ggml.pre") or ""
    if not pre:
        gaps.append("tokenizer.ggml.pre")
        ptype, flags = "DEFAULT", {}
    elif pre not in t["pre"]:
        return None, f"tokenizer.ggml.pre {pre!r} is unknown to llama.cpp {t['commit'][:7]}", []
    else:
        ptype, flags = t["pre"][pre]
    rx = t["types"].get(ptype) or t["types"]["DEFAULT"]
    if flags.get("lowercase") or not rx["byte_encode"] and ptype != "GEMMA4":
        return None, f"pre-tokenizer {pre!r} ({ptype}) is not generated", []
    merges = [p for p in (m.split(" ", 1) for m in g.strings("tokenizer.ggml.merges", "replace") or [])
              if len(p) == 2 and p[0] in vocab and p[1] in vocab and p[0] + p[1] in vocab]
    splits = [{"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": False} for r in rx["regex"]]
    if rx["byte_encode"]:
        tok["normalizer"] = None
        tok["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": splits + [
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
        tok["decoder"] = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}
    else:
        esc = flags.get("escape_whitespaces", False)
        tok["normalizer"] = {"type": "Replace", "pattern": {"String": " "}, "content": SPACE} if esc else None
        tok["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": splits} if splits else None
        tok["decoder"] = {"type": "Sequence", "decoders": ([{"type": "Replace", "pattern": {"String": SPACE}, "content": " "}]
                                                           if esc else []) + [{"type": "ByteFallback"}, {"type": "Fuse"}]}
    tok["model"] = _bpe(vocab, merges, not rx["byte_encode"], flags.get("ignore_merges", False))
    return tok, None, gaps


def probe(tok):
    """PROBE plus texts around the vocabulary's first two special added tokens, with and without whitespace after them."""
    sp = [a["content"] for a in tok["added_tokens"] if a.get("special")][:2]
    return PROBE + [f"Hi{t}there" for t in sp] + [f"Hi{t}\n there" for t in sp]


def encodings(tok, texts):
    """Token ids of each text (no special tokens added), or None when the tokenizers library can't load tok."""
    from tokenizers import Tokenizer
    try:
        t = Tokenizer.from_str(json.dumps(tok))
    except Exception:  # noqa: BLE001
        return None
    return [t.encode(x, add_special_tokens=False).ids for x in texts]


def _bos_free(a, b):
    """Whether two encodings differ only by a leading BOS."""
    return a == b or a[1:] == b or a == b[1:]


def lookahead(tok):
    """Whether a split regex of tok keeps a positive lookahead '(?=' after build.py's runtime_tokenizer rewrite, which
    loom-serve's tokenizer does not parse (the rewrite removes llama.cpp's Tekken letter-case lookaheads exactly)."""
    from .generator.runtime_tokenizer import runtime_regex
    pre = (tok or {}).get("pre_tokenizer") or {}
    return any("(?=" in runtime_regex((p.get("pattern") or {}).get("Regex", "")) for p in pre.get("pretokenizers", [pre]))


def adopt_added(hf_tok, gen):
    """hf_tok plus gen's added tokens past every id hf_tok knows (dolphin-2.9.1-mixtral's <|im_end|>, its EOS and chat
    terminal, and <|im_start|> are GGUF ids 32000/32001 on a 32000-piece HF vocabulary). -> (tok, how many were added)."""
    vocab = hf_tok["model"].get("vocab") or {}
    if isinstance(vocab, list):   # Unigram: [[piece, score], ...] by id (llm-jp)
        vocab = {p[0]: i for i, p in enumerate(vocab)}
    known = set(vocab.values()) | {a["id"] for a in hf_tok.get("added_tokens", [])}
    contents = set(vocab) | {a["content"] for a in hf_tok.get("added_tokens", [])}
    top = max(known, default=-1)
    extra = [a for a in gen["added_tokens"] if a["id"] > top and a["content"] not in contents]
    if not extra:
        return hf_tok, 0
    tok = json.loads(json.dumps(hf_tok))
    tok["added_tokens"] = tok.get("added_tokens", []) + extra
    return tok, len(extra)


def pick(gen, gaps, hf_tok, hf_src):
    """Which tokenizer.json port ships when both exist. -> (tok, "gguf" | "hf", note, warning or None).
    They agree on probe(gen) (BOS aside): the GGUF's. They disagree: the HF one when the disagreement can come from what
    the GGUF does not record (gaps, or an HF normalizer, which no GGUF field carries); else the GGUF's, which is how the
    model was quantized and how llama.cpp runs it. The HF one whenever only the GGUF's has a lookahead (lookahead()).
    Either way the added tokens' lstrip/rstrip are the HF one's, and the HF one gets the GGUF's added tokens past its ids
    (adopt_added)."""
    gen, n = adopt_strip(gen, hf_tok)
    hf_tok, n_added = adopt_added(hf_tok, gen)
    if n_added:
        hf_src = f"{hf_src} (+{n_added} GGUF added tokens)"
    texts = probe(gen)
    a, b = encodings(gen, texts), encodings(hf_tok, texts)
    if a is None:
        return hf_tok, "hf", "", f"the generated tokenizer.json does not load: using {hf_src}'s"
    if b is None:
        return gen, "gguf", "", f"{hf_src}'s tokenizer.json does not load; not cross-checked"
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if not _bos_free(x, y)]
    if lookahead(gen) and not lookahead(hf_tok):
        return hf_tok, "hf", "", (f"the generated regex has a lookahead (?=...), which loom-serve does not parse: using "
                                  f"{hf_src}'s ({len(texts) - len(bad)}/{len(texts)} probe texts agree)")
    if not bad:
        return gen, "gguf", (f"agrees with {hf_src} on {len(texts)}/{len(texts)} probe texts"
                             + (f", with its lstrip/rstrip on {n} added tokens" if n else "")), None
    first = f"{len(bad)}/{len(texts)} probe texts differ from {hf_src} (first {texts[bad[0]][:24]!r}: {a[bad[0]][:8]} vs {b[bad[0]][:8]})"
    norm = hf_tok.get("normalizer")
    if gaps:
        return hf_tok, "hf", "", f"{first}; the GGUF has no {', '.join(gaps)}: using {hf_src}'s"
    if norm and not _spm_like(norm):
        return hf_tok, "hf", "", f"{first}; {hf_src} normalizes ({norm.get('type')}), which a GGUF can't record: using {hf_src}'s"
    return gen, "gguf", "", f"{first}; keeping the GGUF's (llama.cpp tokenizes so)"


def _spm_like(norm):
    """An HF normalizer made only of the prefix space and ' ' -> U+2581, as generate() writes for SentencePiece."""
    parts = norm.get("normalizers") if norm.get("type") == "Sequence" else [norm]
    return all(p.get("type") in ("Prepend", "Replace") for p in parts or [])


def parse_llama_vocab(src):
    """llama-vocab.cpp -> {"pre": {name: [type, flags]}, "types": {type: {"regex": [...], "byte_encode": bool}}}."""
    a = src.index("if (tokenizer_pre.empty())")
    b = src.index("} else if (type == LLAMA_VOCAB_TYPE_SPM)", a)
    pre = {}
    for chunk in re.split(r"\}\s*else if\s*\(", src[a:b])[1:]:
        t = re.search(r"pre_type\s*=\s*LLAMA_VOCAB_PRE_TYPE_(\w+)", chunk)
        flags = {k: v == "true" for k, v in re.findall(r"\b(\w+)\s*=\s*(true|false);", chunk)}
        for n in re.findall(r'tokenizer_pre\s*==\s*"([^"]+)"', chunk):
            pre[n] = [t.group(1), flags]
    s = src.index("switch (vocab.get_pre_type())", src.index("struct llm_tokenizer_bpe : llm_tokenizer"))
    types, pending = {}, []
    for m in re.finditer(r"case LLAMA_VOCAB_PRE_TYPE_(\w+):|default:|regex_exprs = \{(.*?)\};|byte_encode = (true|false);|break;",
                         src[s:src.index("\n        }\n", s)], re.S):
        w = m.group(0)
        if w.startswith("case"):
            pending.append(m.group(1))
        elif w == "default:":
            pending.append("DEFAULT")
        elif w.startswith("regex_exprs"):
            types.update({p: {"regex": _literals(m.group(2)), "byte_encode": True} for p in pending})
        elif w.startswith("byte_encode"):
            for p in pending:
                types[p]["byte_encode"] = m.group(3) == "true"
        else:
            pending = []
    return {"pre": dict(sorted(pre.items())), "types": dict(sorted(types.items()))}


_ESC = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}


def _literals(block):
    """A C++ initializer list of string literals -> strings (adjacent literals joined, // lines skipped)."""
    block = "\n".join(ln for ln in block.splitlines() if not ln.strip().startswith("//"))
    items, cur, pos = [], None, 0
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', block):
        if cur is not None and "," in block[pos:m.start()]:
            items.append(cur)
            cur = None
        cur = (cur or "") + re.sub(r"\\(.)", lambda e: _ESC.get(e.group(1), "\\" + e.group(1)), m.group(1))
        pos = m.end()
    return items + ([cur] if cur is not None else [])


def refresh(commit=None):
    import requests
    if not commit:
        r = requests.get("https://api.github.com/repos/ggml-org/llama.cpp/commits",
                         params={"path": "src/llama-vocab.cpp", "per_page": 1}, timeout=60)
        r.raise_for_status()
        commit = r.json()[0]["sha"]
    r = requests.get(f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{commit}/src/llama-vocab.cpp", timeout=60)
    r.raise_for_status()
    t = {"commit": commit, **parse_llama_vocab(r.text)}
    with open(TABLE, "w", encoding="utf-8") as f:
        json.dump(t, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{TABLE}: llama.cpp {commit}, {len(t['pre'])} pre-tokenizer names, {len(t['types'])} regex sets")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--refresh"]:
        sys.exit(__doc__)
    refresh(sys.argv[2] if len(sys.argv) > 2 else None)
