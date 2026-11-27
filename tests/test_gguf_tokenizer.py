"""gguf_tokenizer.py: tokenizer.json from the GGUF's own metadata, as llama.cpp tokenizes, and port's choice between it and
the Hugging Face one. Synthetic vocabularies for the rules; the validated models' headers (corpus/) for real ones."""
import json
import os
import sys

import pytest

pytest.importorskip("tokenizers")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loom_next import gguf_tokenizer as gt  # noqa: E402


class G(dict):
    """A parsed GGUF header's interface (gguf_file.GGUF) over a dict."""
    def get(self, key, default=None, errors="strict"):
        return super().get(key, default)

    def strings(self, key, errors="replace"):
        return self.get(key)


def spm(**kw):
    return G({"tokenizer.ggml.model": "llama",
              "tokenizer.ggml.tokens": ["<unk>", "<s>", "</s>", "\u2581", "a", "b", "ab", "\u2581ab"],
              "tokenizer.ggml.token_type": [2, 3, 3, 1, 1, 1, 1, 1],
              "tokenizer.ggml.scores": [0, 0, 0, 0, 0, 0, 0.5, 1.0], **kw})


def bpe(**kw):
    return G({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "llama-bpe",
              "tokenizer.ggml.tokens": ["H", "i", "\u0120", "t", "Hi", "\u0120t", "<|eot|>"],
              "tokenizer.ggml.token_type": [1, 1, 1, 1, 1, 1, 3],
              "tokenizer.ggml.merges": ["H i", "\u0120 t", "Q z"], **kw})


def ids(tok, text):
    return gt.encodings(tok, [text])[0]


def test_spm():
    tok, why, gaps = gt.generate(spm(**{"tokenizer.ggml.add_space_prefix": True}))
    assert why is None and gaps == []
    assert tok["model"]["merges"] == [["\u2581", "ab"], ["a", "b"]]   # the merged piece's score ranks the merges
    assert ids(tok, "ab ab") == [7, 7]
    assert tok["added_tokens"] == [{"id": i, "content": c, "single_word": False, "lstrip": False, "rstrip": False,
                                    "normalized": False, "special": True} for i, c in ((1, "<s>"), (2, "</s>"))]
    from tokenizers import Tokenizer
    assert Tokenizer.from_str(json.dumps(tok)).decode([7, 7]) == "ab ab"
    tok, _, _ = gt.generate(spm(**{"tokenizer.ggml.add_space_prefix": False}))
    assert ids(tok, "ab ab") == [6, 7]
    assert gt.generate(spm())[2] == ["tokenizer.ggml.add_space_prefix"]   # llama.cpp's default (a prefix space) taken


def test_phi3_rstrip():
    """llama.cpp's model-name rule: a Phi-3's special tokens (but <s>, <unk>, <|endoftext|>) eat the whitespace after."""
    tok, _, _ = gt.generate(spm(**{"general.name": "Phi3"}))
    assert [(a["content"], a["rstrip"]) for a in tok["added_tokens"]] == [("<s>", False), ("</s>", True)]
    assert ids(tok, "</s>\n ab") == [2, 7]
    assert not any(a["rstrip"] for a in gt.generate(spm(**{"general.name": "Phi 3.5 Mini"}))[0]["added_tokens"])


def test_bpe():
    tok, why, gaps = gt.generate(bpe())
    assert why is None and gaps == []
    assert tok["model"]["merges"] == [["H", "i"], ["\u0120", "t"]]   # merges of pieces the vocabulary lacks are dropped
    assert tok["model"]["ignore_merges"] is True and tok["post_processor"] is None   # llama-bpe: ignore_merges; no BOS
    assert ids(tok, "Hi t") == [4, 5]
    assert ids(tok, "Hi<|eot|> t") == [4, 6, 5]
    assert gt.generate(bpe(**{"tokenizer.ggml.pre": ""}))[2] == ["tokenizer.ggml.pre"]


@pytest.mark.parametrize("kw, why", [({"tokenizer.ggml.pre": "no-such-pre"}, "unknown to llama.cpp"),
                                     ({"tokenizer.ggml.model": "bert"}, "is not generated"),
                                     ({"tokenizer.ggml.pre": "whitespace"}, "is not generated")])
def test_not_generated(kw, why):
    tok, msg, _ = gt.generate(bpe(**kw))
    assert tok is None and why in msg


def test_pick():
    gen, _, _ = gt.generate(bpe())
    tok, which, note, warn = gt.pick(gen, [], json.loads(json.dumps(gen)), "org/m")
    assert (tok, which, warn) == (gen, "gguf", None) and "agrees with org/m" in note
    other = json.loads(json.dumps(gen))
    other["model"]["merges"] = [["H", "i"]]   # tokenizes ' t' differently
    tok, which, _, warn = gt.pick(gen, [], other, "org/m")
    assert (tok, which) == (gen, "gguf") and "keeping the GGUF's" in warn
    tok, which, _, warn = gt.pick(gen, ["tokenizer.ggml.pre"], other, "org/m")
    assert (tok, which) == (other, "hf") and "has no tokenizer.ggml.pre" in warn
    other["normalizer"] = {"type": "NFKC"}
    tok, which, _, warn = gt.pick(gen, [], other, "org/m")
    assert (tok, which) == (other, "hf") and "normalizes (NFKC)" in warn
    hf = json.loads(json.dumps(gen))
    hf["added_tokens"][0]["rstrip"] = True   # no GGUF field records it: the HF tokenizer's wins
    tok, which, note, warn = gt.pick(gen, [], hf, "org/m")
    assert (tok, which, warn) == (hf, "gguf", None) and "lstrip/rstrip on 1 added tokens" in note


def test_pick_hf_adopts_gguf_added():
    """The HF tokenizer gets the GGUF's added tokens past its vocabulary (dolphin-2.9.1-mixtral: <|im_end|>, the EOS and
    chat terminal, is GGUF id 32000 on a 32000-piece HF vocabulary)."""
    g = spm(**{"tokenizer.ggml.tokens": spm()["tokenizer.ggml.tokens"] + ["<|im_end|>", "<|im_start|>"],
               "tokenizer.ggml.token_type": spm()["tokenizer.ggml.token_type"] + [4, 4],
               "tokenizer.ggml.scores": spm()["tokenizer.ggml.scores"] + [-1000, -1000]})
    gen, _, gaps = gt.generate(g)
    hf, _, _ = gt.generate(spm())
    hf["normalizer"]["normalizers"] = hf["normalizer"]["normalizers"][1:]   # disagrees on the prefix space the GGUF lacks
    tok, which, _, warn = gt.pick(gen, gaps, hf, "org/m")
    assert which == "hf" and "+2 GGUF added tokens" in warn
    assert [(a["id"], a["content"]) for a in tok["added_tokens"]] == [(1, "<s>"), (2, "</s>"), (8, "<|im_end|>"), (9, "<|im_start|>")]
    assert ids(tok, "ab<|im_end|>") == [6, 8] and len(hf["added_tokens"]) == 2   # hf itself is not modified
    assert gt.adopt_added(gen, gen) == (gen, 0)   # nothing past the HF ids: the HF tokenizer as it is
    uni = {"added_tokens": [], "model": {"type": "Unigram", "vocab": [[t, 0.0] for t in g["tokenizer.ggml.tokens"][:8]]}}
    tok, n = gt.adopt_added(uni, gen)   # a Unigram vocabulary is a list of [piece, score] by id (llm-jp)
    assert n == 2 and [a["id"] for a in tok["added_tokens"]] == [8, 9]


def test_pick_lookahead():
    tekken, _, _ = gt.generate(bpe(**{"tokenizer.ggml.pre": "tekken"}))
    assert not gt.lookahead(tekken)   # build.py's runtime_tokenizer rewrites Tekken's lookaheads exactly
    other = json.loads(json.dumps(tekken))
    other["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r"(?=[ab])\p{L}+|\s+"
    assert gt.lookahead(other) and not gt.lookahead(gt.generate(bpe())[0])
    hf = json.loads(json.dumps(tekken))
    hf["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\s+"
    tok, which, _, warn = gt.pick(other, [], hf, "org/m")
    assert (tok, which) == (hf, "hf") and "lookahead" in warn
    tok, which, _, _ = gt.pick(tekken, [], hf, "org/m")
    assert which == "gguf"


HEADERS = os.path.join(ROOT, "corpus", "headers")


def _validated():
    if not os.path.isdir(HEADERS):
        return []
    from loom_next import corpus
    return sorted(corpus.models().items())


@pytest.mark.parametrize("slug, m", _validated(), ids=lambda x: x if isinstance(x, str) else "")
def test_validated_models(slug, m):
    """Every validated model's tokenizer is generated, with exactly port's added tokens."""
    from loom_next import corpus, gguf_header, port
    f = corpus.main_file(m) or next(v for k, v in m["files"].items() if "mmproj" not in k.lower())
    g = gguf_header.parsed(corpus.header(f), corpus.BLOBS)
    tok, why, _ = gt.generate(g)
    assert why is None
    assert [{"content": t["content"], "id": t["id"]} for t in tok["added_tokens"]] == port.added_tokens(g)
    assert gt.encodings(tok, gt.probe(tok)) is not None


@pytest.mark.network
def test_table_is_llama_cpp():
    """llama_vocab.json is llama-vocab.cpp at its pinned commit, as --refresh writes it."""
    import requests
    t = gt.table()
    r = requests.get(f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{t['commit']}/src/llama-vocab.cpp", timeout=60)
    r.raise_for_status()
    assert gt.parse_llama_vocab(r.text) == {k: v for k, v in t.items() if k != "commit"}
