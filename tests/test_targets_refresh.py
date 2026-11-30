""".github/scripts/targets_refresh.py: one entry per model, and the GGUF signals of a model that doesn't write chat replies."""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("targets_refresh", os.path.join(ROOT, ".github", "scripts", "targets_refresh.py"))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def row(rank, model, q4, sha=None):
    return {"rank": rank, "model": model, "q4_repo": q4, "sha256": sha, "reasons": []}


def test_dedupe_names():
    rows = [row(1, "Qwen/Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF"), row(2, "unsloth/Qwen3.5-9B", "unsloth/Qwen3.5-9B-GGUF"),
            row(3, "gguf/Qwen3.5-9B-GGUF", "ggml-org/Qwen3.5-9B-GGUF"), row(4, "openai/gpt-oss-20b", "ggml-org/gpt-oss-20b-GGUF")]
    tr.dedupe_names(rows)
    assert [(r["rank"], r.get("dup_by")) for r in rows] == [(1, None), (2, "q4_repo"), (3, "name"), (4, None)]


def test_dedupe_files_prefers_the_source_model():
    rows = [row(1, "mirror/Granite-3B-LocalAI", "mirror/Granite-3B-LocalAI", "s1"), row(2, "ibm/granite-3b", "unsloth/granite-3b-GGUF", "s1"),
            row(3, "a/x", "b/x-GGUF", "s2"), row(4, "c/y", "d/y-GGUF", "s2")]
    tr.dedupe_files(rows)
    assert (rows[0]["rank"], rows[0]["model"], "duplicate_of" in rows[0]) == (1, "ibm/granite-3b", False)
    assert (rows[1]["rank"], rows[1]["model"], rows[1]["duplicate_of"]) == (2, "mirror/Granite-3B-LocalAI", "ibm/granite-3b")
    assert rows[3]["duplicate_of"] == "a/x" and "duplicate_of" not in rows[2]


class Tensor:
    def __init__(self, name):
        self.name = name


class Header:
    """The part of gguf_file.GGUF gguf_reasons reads."""
    def __init__(self, kv, tensors=(), size=1):
        self.kv, self.tensors, self.size = kv, [Tensor(t) for t in tensors], size

    def get(self, key, default=None, errors="strict"):
        return self.kv.get(key, default)

    def keys(self):
        return self.kv.keys()


CHAT = {"general.architecture": "qwen35", "tokenizer.chat_template": "{{ messages }}"}


def test_gguf_reasons():
    assert tr.gguf_reasons(Header(CHAT, ["token_embd.weight", "output.weight"])) == []
    assert "non-causal" in tr.gguf_reasons(Header(dict(CHAT, **{"qwen35.attention.causal": False})))[0]
    assert "head" in tr.gguf_reasons(Header(dict(CHAT, **{"qwen35.decision.labels": ["a", "b"]})))[0]
    assert "head" in tr.gguf_reasons(Header(CHAT, ["cls.output.weight"]))[0]
    assert tr.gguf_reasons(Header(dict(CHAT, **{"general.architecture": "diffusion-gemma"})))[0].startswith("non-LLM")
    assert tr.gguf_reasons(Header({"general.architecture": "llama"}))[0].startswith("no chat template")
    plain = {"general.architecture": "qwen2", "tokenizer.chat_template": "<im_start>user\n{prompt}\n<im_end>\n"}
    assert "never reads the messages" in tr.gguf_reasons(Header(plain))[0]


def test_targets_json_has_one_entry_per_model():
    models = json.load(open(os.path.join(ROOT, "loom_port", "targets.json"), encoding="utf-8"))["models"]
    assert [m["rank"] for m in models] == list(range(1, len(models) + 1))
    assert len({m["q4_repo"].lower() for m in models}) == len(models)
    assert len({tr.name_key(m["model"]) for m in models}) == len(models)
