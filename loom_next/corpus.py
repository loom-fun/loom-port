"""The corpus loom-next learns from: every GGUF model published on loom-fun.

  corpus/models.json        slug -> {"model_id", "arch", "overlay", "build": {context, pool, ...},
                                     "files": {name: {"origin", "repo", "revision", "path", "size", "header"}}}
  corpus/headers/<slug>/    the GGUF header dumps (gguf_header.py), the reviewed llm_config.json and tokenizer_min.json
  corpus/blobs/             large header values (vocabularies, chat templates), shared between dumps
  corpus/reviews.json       slug -> [arch, inspect_gguf.py output, reviewed llm_config.json] (`loom_next corpus` writes it)
  hub/<slug>/               the published package (programs, model.json), without weights
"""
import json
import os

from . import gguf_header

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "corpus")
HEADERS = os.path.join(CORPUS, "headers")
REVIEWS = os.path.join(CORPUS, "reviews.json")
HUB = os.path.join(ROOT, "hub")

MEMORY_GIB = "4096"   # never the build machine's RAM: with context and pool given, the budget only has to not clamp them

_MODELS = None


def models():
    global _MODELS
    if _MODELS is None:
        with open(os.path.join(CORPUS, "models.json"), encoding="utf-8") as f:
            _MODELS = json.load(f)
    return _MODELS


def header(f):
    """The header dump of a corpus file entry (models()[slug]["files"][name])."""
    return gguf_header.load(os.path.join(HEADERS, f["header"]))


def main_file(m):
    """The model's checkpoint GGUF entry, or None (a package built from a quantized copy, not the checkpoint repo's file)."""
    return next((f for f in m["files"].values() if f["origin"] == "checkpoint" and "mmproj" not in f["path"].lower()), None)


def reviewed_config(slug):
    with open(os.path.join(HEADERS, slug, "llm_config.json"), encoding="utf-8") as f:
        return json.load(f)


def tokenizer(slug):
    return os.path.join(HEADERS, slug, "tokenizer_min.json")


def programs(slug):
    return os.path.join(HUB, slug, "program")


def build_args(m, slug=None):
    """build.py's command line for a model's published build settings (tokenizer_min.json in the work dir)."""
    b = m["build"]
    args = (["--slug", slug] if slug else []) + ["--tokenizer", "tokenizer_min.json", "--model-id", m["model_id"],
                                                 "--memory-gib", MEMORY_GIB]
    for flag, key in (("--context", "context"), ("--pool", "pool"), ("--prefill", "prefill"), ("--rows", "rows"),
                      ("--max-tokens", "max_tokens"), ("--draft-depth", "draft_depth")):
        if b.get(key) is not None:
            args += [flag, str(b[key])]
    return args
