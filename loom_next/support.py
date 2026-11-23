"""The validated models: the one list `port` (what the generator is trusted to build) and `evaluate` (what it must still
rebuild) both read.

  loom_next/support.json   {"models": {slug: {"source", "arch", "model_id", "overlay", "build", "files", "evidence", "units"}}}

  source    "loom-fun" (published on huggingface.co/loom-fun and validated there) or "loom-next" (validated by `record`)
  build     the settings its validated package was built with (context, pool, prefill, rows, max_tokens, draft_depth)
  files     its GGUFs, {name: {"origin", "repo", "path", "size", "header"}}; header names a dump under corpus/headers/
  evidence  the validation: the published package and its revision on Hugging Face, or the kernel tests and gates of
            the hardware run
  units     its requirement units (coverage.py, closed under relax); absent for a package not built from its checkpoint's
            own GGUF

`port` and `triage` stop on a unit no validated model has, and read nothing else of a validated model. `evaluate` rebuilds
every model listed here from its corpus/headers/<slug>/ and compares with its validated package (corpus.expected). `record`
adds a model; `support --refresh` recomputes the units from the header dumps and the loom-fun models' expected packages
from the published packages (huggingface.co/loom-fun, or a local copy).
"""
import json
import os
import tempfile

from . import coverage

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "support.json")
SOURCES = ("loom-fun", "loom-next")
_DATA = None


def load():
    global _DATA
    if _DATA is None:
        _DATA = json.load(open(PATH, encoding="utf-8")) if os.path.exists(PATH) else {"models": {}}
    return _DATA


def models():
    return load()["models"]


def save(d):
    global _DATA
    d = {"schema": "loom-next/support/2", "models": dict(sorted(d["models"].items()))}
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    _DATA = d


def pool(exclude=None):
    """The units of the validated models, EXCLUDE left out: what coverage.score() matches against."""
    return {u for s, m in models().items() if s != exclude for u in m.get("units", ())}


def archs(exclude=None):
    return {m["arch"] for s, m in models().items() if s != exclude and "units" in m}


def add(d, slug, entry, U):
    """Records model SLUG in D, replacing an earlier entry of it: ENTRY (source, arch, ...) and its units U (coverage.units)."""
    d["models"][slug] = dict(entry, units=sorted(coverage.closure(U)))


def refresh(packages=None):
    """Every model's units from its header dump; the expected package of every loom-fun model from PACKAGES/<slug>/, or
    downloaded from huggingface.co/loom-fun at the revision its evidence names."""
    from . import corpus
    d = load()
    with tempfile.TemporaryDirectory(prefix="loom-next-pkg-") as tmp:
        for slug, m in d["models"].items():
            m.pop("units", None)
            if (f := corpus.main_file(m)):
                m["units"] = sorted(coverage.closure(coverage.units(corpus.header(f))[1]))
            if m["source"] == "loom-fun":
                pkg = (os.path.join(packages, slug) if packages else
                       corpus.fetch_package(slug, m["evidence"]["revision"], os.path.join(tmp, slug)))
                corpus.save_expected(slug, pkg)
    save(d)


def main(a):
    if a.refresh:
        refresh(a.packages)
    ms = models()
    for src in SOURCES:
        mine = sorted(s for s, m in ms.items() if m["source"] == src)
        print(f"{src}: {len(mine)} models, archs {sorted({ms[s]['arch'] for s in mine})}")
    print(f"{len(pool())} units")
