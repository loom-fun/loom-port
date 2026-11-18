"""Resolves a model's generator choices from loom_next/choices (choices.py, resolve.py, scope.json nodes) and puts them into
the environment the generators read.

build.py calls apply() once per build, before gen_llm.py starts; make_kernel_tests.py calls it too, so the tests exercise the
variants the model launches. With no scope.json setting anything for the model nothing is exported and every program is as
the generators' own defaults make it.

  apply(cfg, draft_kind, environ=os.environ, kit=None, devices=None, slug=None)   (slug: the package slug, matched by model nodes)
      resolves, exports into ENVIRON every choice whose environment spelling differs from the model's default, and returns the
      block build.py records in the package's llm_config.json["resolved"]:
        {"scopes", "choices": {key: {"value", "from", "evidence"}}, "devices", "facets", "env": {NAME: value}, "dirty": [keys]}
      A registered variable already set by the caller wins over the resolution and, when it differs from what the resolution
      would have produced, is listed in "dirty": that build is not reproducible from the choices.

Where the choices are: $LOOM_CHOICES, else choices_root of the workspace's PROVENANCE.json (provenance.py), else ../choices
next to this file (the generator run in place). Standard library only.
"""
import importlib.util
import json
import os
import sys

import provenance

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = ("0", "off", "no", "false")


def find_kb_root(kit=HERE):
    for c in (os.environ.get("LOOM_CHOICES"), provenance.read(kit).get("choices_root"), os.path.join(HERE, "..", "choices")):
        if c and os.path.isfile(os.path.join(c, "resolve.py")):
            return os.path.abspath(c)
    return None


def load_resolver(kb_root):
    spec = importlib.util.spec_from_file_location("loom_kb_resolve", os.path.join(kb_root, "resolve.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def kit_example(kit=HERE):
    """The overlay (gemma4, lfm2moe, ...) a workspace was made with (PROVENANCE.json), else None."""
    return provenance.read(kit).get("overlay")


def apply(cfg, draft_kind, environ=None, kit=None, devices=None, kit_dir=HERE, slug=None):
    environ = os.environ if environ is None else environ
    root = find_kb_root(kit_dir)
    if root is None:
        sys.exit("choices not found: set LOOM_CHOICES to loom_next/choices")
    rs = load_resolver(root)
    ch = rs.choices_module(root)
    kit = kit if kit is not None else kit_example(kit_dir)
    if devices is None:
        devices = ("rdna3",) if environ.get("LOOM_RDNA4", "1").strip().lower() in OFF else ("rdna3", "rdna4")
    try:
        res = rs.resolve_full(cfg, devices, root, draft_kind, kit, slug)
    except rs.ResolveError as e:
        sys.exit(f"choices: {e}")
    dirty = []
    for env, c in ch.BY_ENV.items():
        if env not in environ or (c.kits is not None and kit not in c.kits):
            continue
        want = c.to_env(res["values"][c.key])
        if environ[env] != (want if want is not None else ""):
            dirty.append(c.key)
    for env in [e for e in environ if e.endswith("__RDNA4") and e[:-7] in ch.BY_ENV]:   # a per-target twin value set by the caller
        if environ[env] != res["env"].get(env, environ.get(env[:-7], "")):
            dirty.append(ch.BY_ENV[env[:-7]].key)
    for env, val in res["env"].items():
        if env in environ:
            continue   # the caller's value wins (and is listed in dirty when it differs)
        if val is None:
            environ.pop(env, None)
        else:
            environ[env] = val
    block = rs.resolved_block(res)
    block["dirty"] = sorted(dirty)
    return block


def apply_for_tests(cfg, environ=None):
    """make_kernel_tests.py: the environment the kernels under test were generated with. A built package's llm_config.json carries
    it (resolved.env); a cfg.json before the build is resolved with the draft of cfg["draft"] or LLM_DRAFT (none: not drafted)."""
    environ = os.environ if environ is None else environ
    rec = cfg.get("resolved")
    if rec is not None:
        for env, val in (rec.get("env") or {}).items():
            if env not in environ:
                if val is None:
                    continue
                environ[env] = val
        return rec
    if cfg.get("generator") is not None:
        # a package built before the registry existed (stamped, no "resolved" block): its kernels were generated with the
        # generators' defaults = the registry's legacy values; resolving today's choices could pick a later scope rule
        return None
    if find_kb_root() is None:
        # A package built before the registry (no "resolved" block) with no choices found: its kernels were generated with the
        # generators' defaults, which are the registry's legacy values, so the tests need no override.
        print("kb_choices: no resolved block and no choices found: testing with the generators' defaults", file=sys.stderr)
        return None
    draft = cfg.get("draft") or json.loads(environ.get("LLM_DRAFT") or "null") or {}
    return apply(cfg, draft.get("kind") or None, environ)


def exempt_block(reason):
    """The resolved block of a build that runs no generator (catalog packages)."""
    return {"exempt": reason, "scopes": [], "choices": {}, "devices": [], "facets": [], "env": {}, "dirty": []}
