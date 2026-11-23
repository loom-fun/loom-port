"""The test payload of every validated model (the models of loom_next/support.json): what `evaluate` rebuilds and compares
with. Not an input of `port`.

  corpus/headers/<slug>/    the GGUF header dumps (gguf_header.py), the validated package's llm_config.json and
                            tokenizer_min.json, and expected.json.gz: its kernels (loom_ir.l0set) and model.json presets
  corpus/blobs/             large header values (vocabularies, chat templates), shared between dumps

A loom-fun model's expected.json.gz comes from its published package on huggingface.co/loom-fun/<slug> (`support
--refresh` downloads its programs and model.json). Read by `evaluate`, by `triage SLUG` (a validated model judged as if
new), by `support --refresh`, and by `port` for a report when it is there.
"""
import gzip
import json
import os

from . import gguf_header, loom_ir, support

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CORPUS = os.path.join(ROOT, "corpus")
HEADERS = os.path.join(CORPUS, "headers")
BLOBS = gguf_header.BLOBS
PACKAGE_REPO = "loom-fun/{slug}"   # a published package on Hugging Face

MEMORY_GIB = "4096"   # never the build machine's RAM: with context and pool given, the budget only has to not clamp them
# llm_config.json keys that are a package's deployment inputs (its drafter, vision projector, id), not read from the header
BUILD_INPUTS = ("vision", "draft", "drafter", "assistant", "model_id")
# ... and keys that only record where a package came from
PROVENANCE = ("generator", "sdk", "reference", "resolved", "tensors", "gguf", "name")


def models():
    return support.models()


def header(f):
    """The header dump of a file entry (models()[slug]["files"][name])."""
    return gguf_header.load(os.path.join(HEADERS, f["header"]))


def main_file(m):
    """The model's checkpoint GGUF entry, or None (a package built from a quantized copy, not the checkpoint repo's file)."""
    return next((f for f in m["files"].values() if f["origin"] == "checkpoint" and "mmproj" not in f["path"].lower()), None)


def validated_config(slug):
    """The validated package's llm_config.json."""
    with open(os.path.join(HEADERS, slug, "llm_config.json"), encoding="utf-8") as f:
        return json.load(f)


def config_diff(cfg, pcfg):
    """Keys whose values differ between two configs, deployment inputs and provenance left out."""
    return sorted(k for k in (set(cfg) | set(pcfg)) - set(BUILD_INPUTS) - set(PROVENANCE) if cfg.get(k) != pcfg.get(k))


def write_stubs(m, work):
    """Header-only stubs of every GGUF of model M in WORK."""
    for name, f in m["files"].items():
        gguf_header.write_stub(header(f), os.path.join(work, name))


def tokenizer(slug):
    return os.path.join(HEADERS, slug, "tokenizer_min.json")


def expected(slug):
    """The validated package: {"kernels": {L0 hash: [block name, lines]}, "presets": its model.json presets}."""
    with gzip.open(os.path.join(HEADERS, slug, "expected.json.gz"), "rb") as f:
        return json.loads(f.read())


def save_expected(slug, pkg):
    """expected.json.gz of model SLUG from its validated package directory PKG."""
    d = {"kernels": dict(sorted(loom_ir.l0set(os.path.join(pkg, "program")).items())),
         "presets": json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8"))["presets"]}
    os.makedirs(os.path.join(HEADERS, slug), exist_ok=True)
    with gzip.GzipFile(os.path.join(HEADERS, slug, "expected.json.gz"), "wb", mtime=0) as f:
        f.write(json.dumps(d, separators=(",", ":")).encode())


def fetch_package(slug, revision, dest):
    """The programs and model.json of the published package SLUG at REVISION, downloaded to DEST -> DEST."""
    from huggingface_hub import snapshot_download
    return snapshot_download(PACKAGE_REPO.format(slug=slug), revision=revision,
                             allow_patterns=["program/**", "model.json"], local_dir=dest)


def validated_l0():
    """L0 hash -> slug of the first validated package (expected.json.gz) that has it."""
    known = {}
    for slug in sorted(models()):
        if os.path.exists(os.path.join(HEADERS, slug, "expected.json.gz")):
            for h in expected(slug)["kernels"]:
                known.setdefault(h, slug)
    return known


def build_args(m, slug=None):
    """build.py's command line for a model's validated build settings (tokenizer_min.json in the work dir)."""
    b = m["build"]
    args = (["--slug", slug] if slug else []) + ["--tokenizer", "tokenizer_min.json", "--model-id", m["model_id"],
                                                 "--memory-gib", MEMORY_GIB]
    for flag, key in (("--context", "context"), ("--pool", "pool"), ("--prefill", "prefill"), ("--rows", "rows"),
                      ("--max-tokens", "max_tokens"), ("--draft-depth", "draft_depth")):
        if b.get(key) is not None:
            args += [flag, str(b[key])]
    return args
