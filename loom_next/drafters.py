"""The drafter each model decodes with: its speculative-decoding choice measured on hardware, by GGUF repo.

  loom_next/drafters.json   {"models": {gguf repo: {"slug", "drafter": {"kind", "depth", "ctx_max", "occ_min"[, "adapt", "repo", "file"]},
                                                     ["assistant": {"repo", "file"}], ["quant": the GGUF quant measured]}}}

`port` builds a model whose GGUF repo has an entry with that drafter: the DFlash drafter or Gemma-4 assistant it names
(header only, like the model's own GGUF), at the measured depth and gates. Kind "none" was measured too: it turns off the
MTP block build.py would otherwise draft with. A model without an entry gets build.py's default (its MTP block, else no
drafter). `drafters --import-corpus` re-reads the drafter blocks of the packages loom-fun published (corpus/headers/<slug>/
llm_config.json), where an optimizer measured them; nothing else reads corpus/. It keeps the entries of repos corpus/ no
longer holds: loom-fun measured them too, for models since dropped from the reference set.
"""
import json
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "drafters.json")
DRAFTER_KEYS = ("kind", "depth", "ctx_max", "occ_min", "adapt")
_DATA = None


def load():
    global _DATA
    if _DATA is None:
        _DATA = json.load(open(PATH, encoding="utf-8")) if os.path.exists(PATH) else {"models": {}}
    return _DATA


def lookup(repo):
    return load()["models"].get(repo)


def files(entry):
    """[(repo, file)] of the GGUFs the drafter reads: the DFlash drafter or the Gemma-4 assistant."""
    d = entry["drafter"]
    if d["kind"] == "dflash":
        return [(d["repo"], d["file"])]
    if d["kind"] == "assist":
        return [(entry["assistant"]["repo"], entry["assistant"]["file"])]
    return []


def apply(cfg, entry):
    """CFG with the entry's drafter, its GGUF expected next to cfg.json under its own file name."""
    cfg = dict(cfg, drafter=dict(entry["drafter"]))
    cfg.pop("assistant", None)
    if entry["drafter"]["kind"] == "dflash":
        cfg["drafter"]["gguf"] = entry["drafter"]["file"]
    if entry["drafter"]["kind"] == "assist":
        cfg["assistant"] = dict(entry["assistant"], gguf=entry["assistant"]["file"])
    return cfg


def describe(entry):
    d = entry["drafter"]
    if d["kind"] == "none":
        return "none (measured)"
    what = " ".join(f"{repo}/{f}" for repo, f in files(entry)) or "the GGUF's MTP block"
    return ", ".join([f"{d['kind']} {what}", f"depth {d['depth']}"] + [f"{k} {d[k]}" for k in ("ctx_max", "occ_min", "adapt") if k in d])


def entry_of(slug, pcfg):
    """A published llm_config.json's drafter as an entry, or None: what its kind reads, without the measurement history."""
    pub = pcfg.get("drafter")
    if not pub or not pub.get("kind"):
        return None
    e = {"slug": slug, "drafter": {k: pub[k] for k in DRAFTER_KEYS if k in pub}}
    if pub["kind"] == "dflash":
        e["drafter"].update(repo=pub["repo"], file=pub["file"])
    if pub["kind"] == "assist":
        e["assistant"] = {"repo": pcfg["assistant"]["repo"], "file": pcfg["assistant"]["file"]}
    return e


def import_corpus():
    """Every published drafter block of corpus/, keyed by the GGUF repo the package was built from, over the entries
    drafters.json already has."""
    from . import corpus
    models = dict(load()["models"])
    for slug, m in sorted(corpus.models().items()):
        if m["source"] != "loom-fun":
            continue
        f = corpus.main_file(m)
        e = entry_of(slug, corpus.validated_config(slug))
        if f and e:
            models[f["repo"]] = e
    global _DATA
    _DATA = {"schema": "loom-next/drafters/1", "models": dict(sorted(models.items()))}
    with open(PATH, "w", encoding="utf-8") as fh:
        json.dump(_DATA, fh, indent=1)
        fh.write("\n")


def main(a):
    if a.import_corpus:
        import_corpus()
    for repo, e in load()["models"].items():
        print(f"{repo:55} {describe(e)}")
    print(f"{PATH}: {len(load()['models'])} models")
