"""`triage SPEC`: how much of a model is already published, and whether the generator can port it alone. Header only, seconds."""
import os
import shutil
import tempfile

from . import corpus, coverage, gguf_header, hf, workspace


def inspect_dumps(dumps, gguf_name, overlay, work=None):
    """inspect_gguf.py on header stubs of DUMPS -> (config or None, the generator's warnings). WORK keeps the workspace."""
    tmp = work is None
    work = work or tempfile.mkdtemp(prefix="loom-next-")
    try:
        for name, d in dumps.items():
            gguf_header.write_stub(d, os.path.join(work, name))
        return workspace.inspect(workspace.make(work, overlay), work, gguf_name)
    finally:
        if tmp:
            shutil.rmtree(work, ignore_errors=True)


def stops(cfg, warns, new_units):
    """What an LLM or a person must do before a build can be trusted: port the kernels no published package has, and
    resolve the generator's warnings (unsupported layouts, guessed values, a chat block it couldn't derive or verify)."""
    todo = [f"port op {u}" for u in new_units] + [f"generator warning: {w.removeprefix('WARNING: ')}" for w in warns]
    if cfg is not None and not cfg.get("chat") and not any("chat" in w for w in warns):
        todo.append("write the chat block")
    return todo


def triage(spec):
    """SPEC: a published slug (judged as if it were new: against the other published models) or ORG/REPO[:FILE.gguf]."""
    models = corpus.models()
    if spec in models:
        exclude, m = spec, models[spec]
        dumps = {n: corpus.header(f) for n, f in m["files"].items()}
        main_name = os.path.basename(corpus.published_config(spec)["gguf"])
    else:
        exclude = None
        repo, _, fn = spec.partition(":")
        fn = fn or hf.pick_gguf(repo)[0]
        main_name = os.path.basename(fn)
        dumps = {os.path.basename(p): gguf_header.dump(hf.url(repo, p)) for p in hf.parts(fn)}
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, coverage.published_closures(exclude))
    archs = {a for k, (a, _) in coverage.corpus_units().items() if k != exclude}
    print(f"== {spec}  (arch {arch}{'' if arch in archs else ', NEVER PORTED'})")
    print(f"kernels : {100 * s['have']:.0f}% already published, {100 * s['regen']:.0f}% re-specialized by the generator, "
          f"{100 * s['new']:.0f}% new")
    for u in s["new_units"][:12]:
        print(f"           new  {u}")

    overlay = workspace.OVERLAY_OF.get(arch)
    cfg, warns = inspect_dumps(dumps, main_name, overlay)
    if cfg is None:
        print(f"config  : inspect_gguf.py FAILED with overlay {overlay or 'none'}: {warns}")
        print("verdict : LLM port (the generator cannot read this model)")
        return
    print(f"config  : inspect_gguf.py (overlay {overlay or 'none'})")
    print(f"chat    : {'NEEDS WORK' if not cfg.get('chat') or any('chat' in w for w in warns) else 'derived from the template, every probe OK or unsupported by it'}")
    if (cfg.get("chat") or {}).get("tools_unsupported"):
        print(f"          chat-only, tool calling disabled: {cfg['chat']['tools_unsupported'][:160]}")
    for w in warns:
        print(f"warning : {w[:150]}")
    todo = stops(cfg, warns, s["new_units"])
    if not todo:
        print("verdict : NO LLM - build, then the golden/e2e check (all kernels have published twins)")
    else:
        print(f"verdict : LLM needed for {len(todo)} item(s): " + "; ".join(t[:80] for t in todo[:10]))
    if exclude:
        print(f"truth   : the published config differs in {corpus.config_diff(cfg, corpus.published_config(spec)) or 'nothing'}")
