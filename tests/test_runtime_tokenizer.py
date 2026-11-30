"""runtime_tokenizer.py: the tokenizer.json rewrites into forms loom-serve's tokenizer parses, checked against HF tokenizers
(Onig) on the original form."""
import json
import os
import sys

import pytest

tokenizers = pytest.importorskip("tokenizers")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loom_port", "generator"))
sys.path.insert(0, ROOT)
import runtime_tokenizer as rt  # noqa: E402
from loom_port import gguf_tokenizer as gt  # noqa: E402

# a letter, mark, number, punctuation, symbol, separator and other of each script range, upper and lower case
TEXT = ("HelloWorld XMLHttpRequest iPhone ÉCOLE école ÜberMaß ΑθήναΣ σοφία МоскваКРЕМЛЬ ДОМдом ǅungla ʰmodifier "
        "a\u0301b\u0308C\u0327 नमस्ते 你好世界 カタカナ ﾊﾝｶｸ ＡＢＣａｂｃ 𝐀𝐁𝐂𝐚𝐛𝐜 Ⅻⅰⅱ ①②½ 123 4.5e6 ٣٤ "
        "it's I'D they'll — «quote» ¿qué? ¡sí! $€¥ ±×÷ © ™ ← ∑ 😀👍🏽 \u00a0nbsp\u2003em\u2028line\u0085nel\t\r\n\n"
        "snake_case camelCase PascalCase kebab-case CONSTANT_CASE x/y/z a\u200db \ufeffbom \ue000pua \U000e0041tag")


def splits(regex, text):
    pre = tokenizers.pre_tokenizers.Split(tokenizers.Regex(regex), "isolated")
    return [s for s, _ in pre.pre_tokenize_str(text)]


@pytest.mark.parametrize("pre", ["tekken", "gpt-4o"])
def test_category_lookahead_rewrite_is_exact(pre):
    every = "".join(f"x{chr(c)}Ab{chr(c)}C " for c in [*range(0x20, 0x3000), *range(0xff00, 0xfff0), *range(0x1d400, 0x1d500)])
    for src in gt.table()["types"][gt.table()["pre"][pre][0]]["regex"]:
        got = rt.runtime_regex(src)
        assert "(?=" in src and "(?=" not in got, got
        assert splits(got, TEXT) == splits(src, TEXT)
        assert splits(got, every) == splits(src, every)


def test_category_lookahead_left_alone():
    for src in (r"(?=[\p{L}\p{Z}])([^a-z])", r"(?=[\p{L}])([^\p{N}])", r"(?=[\p{L}])([^a\]z])", r"(?=x)([^a-z])"):
        assert rt.runtime_regex(src) == src
    assert rt.runtime_regex(r"(?=[\p{L}\p{M}])([^A-Z])") == r"([^A-Z\s\p{N}\p{P}\p{S}\p{Z}\p{C}])"


def test_lookbehind_line_start_normalizer():
    norm = {"type": "Sequence", "normalizers": [{"type": "Replace", "pattern": {"Regex": r"(?<!\n)^"}, "content": "\u2581"},
                                                {"type": "Replace", "pattern": {"Regex": " "}, "content": "\u2581"}]}
    tok = {"version": "1.0", "added_tokens": [], "normalizer": json.loads(json.dumps(norm)), "pre_tokenizer": None,
           "model": {"type": "BPE", "vocab": {}, "merges": []}}
    assert rt.rewrite_tokenizer(tok) == 1
    assert tok["normalizer"]["normalizers"][0] == {"type": "Prepend", "prepend": "\u2581"}
    before = tokenizers.Tokenizer.from_str(json.dumps(dict(tok, normalizer=norm))).normalizer
    after = tokenizers.Tokenizer.from_str(json.dumps(tok)).normalizer
    for text in ("Hello world", " lead", "two\nlines\n\nhere", "\nstarts", "x"):
        assert after.normalize_str(text) == before.normalize_str(text), text


def test_regex_decoder():
    dec = {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Replace", "pattern": {"Regex": "\u2581"}, "content": " "},
                                            {"type": "Fuse"}, {"type": "Replace", "pattern": {"Regex": r"(?<!\n)^ "}, "content": ""}]}
    tok = {"version": "1.0", "added_tokens": [], "normalizer": None, "pre_tokenizer": None, "decoder": json.loads(json.dumps(dec)),
           "model": {"type": "BPE", "vocab": {}, "merges": []}}
    assert rt.rewrite_tokenizer(tok) == 2
    assert [d["type"] for d in tok["decoder"]["decoders"]] == ["ByteFallback", "Replace", "Fuse", "Strip"]
    assert tok["decoder"]["decoders"][1]["pattern"] == {"String": "\u2581"} and "Regex" not in json.dumps(tok["decoder"])
    before = tokenizers.Tokenizer.from_str(json.dumps(dict(tok, decoder=dec))).decoder
    after = tokenizers.Tokenizer.from_str(json.dumps(tok)).decoder
    for pieces in (["\u2581Hello", "\u2581world"], ["\u2581\u2581two", "\n", "\u2581lines", "\n", "\n", "\u2581x"], ["<0x41>", "b"],
                   ["\n", "\u2581after"], ["\u2581", "\u2581y"], []):
        assert after.decode(pieces) == before.decode(pieces), pieces
    other = {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"Regex": r"(?<!\n)^ "}, "content": ""}, {"type": "Fuse"}]}
    assert rt._rewrite_decoder(json.loads(json.dumps(other))) == (other, 0)   # before Fuse: per token, not the text's start
