"""`triage SPEC`: how much of a model is already published, and whether an LLM is needed. Header only, seconds."""
import collections
import json
import os
import shutil
import tempfile

from . import corpus, coverage, gguf_header, hf, review, workspace


def overlay_for(arch, rows):
    """The overlay most published models of the architecture were built with (None: the generator alone)."""
    models = corpus.models()
    used = collections.Counter(models[s]["overlay"] for s, (a, _, _) in rows.items() if a == arch)
    return used.most_common(1)[0][0] if used else None


def inspect_dumps(dumps, gguf_name, overlay, work=None):
    """inspect_gguf.py on header stubs of DUMPS -> (draft config or None, the generator's warnings). WORK keeps the workspace."""
    tmp = work is None
    work = work or tempfile.mkdtemp(prefix="loom-next-")
    try:
        for name, d in dumps.items():
            gguf_header.write_stub(d, os.path.join(work, name))
        return workspace.inspect(workspace.make(work, overlay), work, gguf_name)
    finally:
        if tmp:
            shutil.rmtree(work, ignore_errors=True)


def triage(spec):
    """SPEC: a published slug (judged leave-one-out against the other models) or ORG/REPO[:FILE.gguf]."""
    models, rows, units = corpus.models(), review.load_corpus(), coverage.corpus_units()
    if spec in models:
        exclude, m = spec, models[spec]
        dumps = {n: corpus.header(f) for n, f in m["files"].items()}
        main_name = os.path.basename(rows[spec][2]["gguf"])
        hkeys = review.header_keys(spec)
    else:
        exclude = None
        repo, _, fn = spec.partition(":")
        fn = fn or hf.pick_gguf(repo)[0]
        main_name = os.path.basename(fn)
        dumps = {main_name: gguf_header.dump(hf.url(repo, fn))}
        hkeys = review.keys_of_header(dumps[main_name])
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, coverage.published_closures(exclude))
    archs = {a for k, (a, _) in units.items() if k != exclude}
    print(f"== {spec}  (arch {arch}{'' if arch in archs else ', NEVER PORTED'})")
    print(f"kernels : {100 * s['have']:.0f}% already published, {100 * s['regen']:.0f}% re-specialized by the generator, "
          f"{100 * s['new']:.0f}% new")
    for u in s["new_units"][:12]:
        print(f"           new  {u}")

    rest = {k: v for k, v in rows.items() if k != exclude}
    overlay = models[spec]["overlay"] if exclude else overlay_for(arch, rest)
    fresh, warn = inspect_dumps(dumps, main_name, overlay)
    if fresh is None:
        print(f"config  : inspect_gguf.py FAILED with overlay {overlay or 'none'}: {warn}")
        print("verdict : LLM port (the generator cannot read this model)")
        return
    chat_before = json.dumps(fresh.get("chat"), sort_keys=True)
    cfg, flags, applied = review.review(fresh, rows, hkeys, exclude)
    if json.dumps(cfg.get("chat"), sort_keys=True) != chat_before:
        print("chat    : derived block matches reviewed packages whose review changed it -> their reviewed block taken")
    print(f"config  : inspect_gguf.py (overlay {overlay or 'none'}) + {len(applied)} learned review rule(s) {applied}")
    bad_chat = not cfg.get("chat") or any("chat" in w for w in warn)
    print(f"chat    : {'NEEDS REVIEW' if bad_chat else 'derived from the template, every probe OK or unsupported by it'}")
    for w in warn:
        print(f"warning : {w[:150]}")
    for k, why in flags:
        print(f"flag    : '{k}' - the reviewed corpus never decided it with header key(s) {why}")
    todo = [f"port op {u}" for u in s["new_units"]] + [f"review '{k}'" for k, _ in flags] + (["review chat"] if bad_chat else []) \
        + [f"generator warning: {w[9:70]}" for w in warn if "chat" not in w]
    if not todo:
        print("verdict : NO LLM - build, then the golden/e2e check (all kernels have published twins)")
    else:
        print(f"verdict : LLM needed for {len(todo)} item(s): " + "; ".join(todo[:10]))
    if exclude:
        pcfg = rows[spec][2]
        diff = sorted(k for k in (set(pcfg) | set(cfg)) - review.SKIP if cfg.get(k) != pcfg.get(k))
        print(f"truth   : published config differs from this prediction in {diff or 'nothing'}")
