"""What the generator is trusted to build: the requirement units (coverage.py) of every model validated on hardware.

  loom_next/support.json   {"models": {slug: {"arch", "source", "evidence"}}, "units": {unit: [slug, ...]}}

`port` and `triage` stop on a unit no validated model has. The record is the generator's own: `record` adds a model
loom-next validated (source "loom-next", with its kernel-test and gates evidence), and `support --import-corpus`
re-reads the models loom-fun published and validated (source "loom-fun") from corpus/. Nothing else reads corpus/.
"""
import json
import os

from . import coverage

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "support.json")
SOURCES = ("loom-fun", "loom-next")
_DATA = None


def load():
    global _DATA
    if _DATA is None:
        _DATA = json.load(open(PATH, encoding="utf-8")) if os.path.exists(PATH) else {"models": {}, "units": {}}
    return _DATA


def save(d):
    global _DATA
    d = {"schema": "loom-next/support/1", "models": dict(sorted(d["models"].items())),
         "units": {u: sorted(s) for u, s in sorted(d["units"].items())}}
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    _DATA = d


def pool(exclude=None, sources=SOURCES):
    """The units of the validated models (from SOURCES), EXCLUDE left out: what coverage.score() matches against."""
    d = load()
    keep = {s for s, m in d["models"].items() if s != exclude and m["source"] in sources}
    return {u for u, slugs in d["units"].items() if keep.intersection(slugs)}


def archs(exclude=None):
    return {m["arch"] for s, m in load()["models"].items() if s != exclude}


def add(d, slug, arch, U, source, evidence):
    """Records model SLUG (its units U, from coverage.units) in D, replacing an earlier entry of it."""
    for slugs in d["units"].values():
        if slug in slugs:
            slugs.remove(slug)
    d["units"] = {u: s for u, s in d["units"].items() if s}
    d["models"][slug] = {"arch": arch, "source": source, "evidence": evidence}
    for u in coverage.closure(U):
        d["units"].setdefault(u, []).append(slug)


def import_corpus():
    """The loom-fun models of corpus/models.json, re-read; the loom-next ones are kept."""
    from . import corpus
    d = load()
    d = {"models": {s: m for s, m in d["models"].items() if m["source"] != "loom-fun"},
         "units": {u: [s for s in slugs if d["models"][s]["source"] != "loom-fun"] for u, slugs in d["units"].items()}}
    n = 0
    for slug, m in corpus.models().items():
        f = corpus.main_file(m)
        if not f:
            continue
        arch, U = coverage.units(corpus.header(f))
        add(d, slug, arch, U, "loom-fun", {"package": f"https://huggingface.co/loom-fun/{slug}"})
        n += 1
    save(d)
    print(f"{PATH}: {n} loom-fun models, {sum(m['source'] == 'loom-next' for m in d['models'].values())} loom-next "
          f"models, {len(d['units'])} units")


def main(a):
    if a.import_corpus:
        import_corpus()
    d = load()
    for src in SOURCES:
        ms = sorted(s for s, m in d["models"].items() if m["source"] == src)
        print(f"{src}: {len(ms)} models, archs {sorted({d['models'][s]['arch'] for s in ms})}")
    print(f"{len(d['units'])} units")
