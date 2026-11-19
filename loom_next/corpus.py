"""Every GGUF model published on loom-fun: what the generator must reproduce, and what counts as already published.

  corpus/models.json        slug -> {"model_id", "arch", "overlay", "build": {context, pool, ...},
                                     "files": {name: {"origin", "repo", "revision", "path", "size", "header"}}}
  corpus/headers/<slug>/    the GGUF header dumps (gguf_header.py), the published llm_config.json and tokenizer_min.json
  corpus/blobs/             large header values (vocabularies, chat templates), shared between dumps
  hub/<slug>/               the published package (programs, model.json), without weights
  corpus/validated.json     slug -> the same fields + "validation": models loom-next ported (`port --unvalidated`) and
                            validated on hardware with real weights (`record`): kernel tests and the loom-benchmark gates
                            vs llama.cpp passed. Not published, so not in `evaluate`; coverage counts their kernels.
"""
import json
import os

from . import gguf_header

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "corpus")
HEADERS = os.path.join(CORPUS, "headers")
HUB = os.path.join(ROOT, "hub")

MEMORY_GIB = "4096"   # never the build machine's RAM: with context and pool given, the budget only has to not clamp them
# llm_config.json keys that are a package's deployment inputs (its drafter, vision projector, id), not read from the header
BUILD_INPUTS = ("vision", "draft", "drafter", "assistant", "model_id")
# ... and keys that only record where a package came from
PROVENANCE = ("generator", "sdk", "reference", "resolved", "tensors", "gguf", "name")

_MODELS = None
_VALIDATED = None
VALIDATED = os.path.join(CORPUS, "validated.json")


def models():
    global _MODELS
    if _MODELS is None:
        with open(os.path.join(CORPUS, "models.json"), encoding="utf-8") as f:
            _MODELS = json.load(f)
    return _MODELS


def validated():
    """slug -> entry of every model validated on hardware by loom-next (corpus/validated.json), not published."""
    global _VALIDATED
    if _VALIDATED is None:
        _VALIDATED = json.load(open(VALIDATED, encoding="utf-8")) if os.path.exists(VALIDATED) else {}
    return _VALIDATED


def header(f):
    """The header dump of a corpus file entry (models()[slug]["files"][name])."""
    return gguf_header.load(os.path.join(HEADERS, f["header"]))


def main_file(m):
    """The model's checkpoint GGUF entry, or None (a package built from a quantized copy, not the checkpoint repo's file)."""
    return next((f for f in m["files"].values() if f["origin"] == "checkpoint" and "mmproj" not in f["path"].lower()), None)


def published_config(slug):
    """The package's llm_config.json as published."""
    with open(os.path.join(HEADERS, slug, "llm_config.json"), encoding="utf-8") as f:
        return json.load(f)


def config_diff(cfg, pcfg):
    """Keys whose values differ between two configs, deployment inputs and provenance left out."""
    return sorted(k for k in (set(cfg) | set(pcfg)) - set(BUILD_INPUTS) - set(PROVENANCE) if cfg.get(k) != pcfg.get(k))


def write_stubs(m, work):
    """Header-only stubs of every GGUF of corpus model M in WORK."""
    for name, f in m["files"].items():
        gguf_header.write_stub(header(f), os.path.join(work, name))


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
