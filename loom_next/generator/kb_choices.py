"""Resolves a model's generator choices from loom_next/choices (choices.py, resolve.py, scope.json nodes) and puts them into
the environment the generators read.

build.py calls resolve() once per build and exports the result before gen_llm.py starts; make_kernel_tests.py calls apply()
too, so the tests exercise the variants the model launches. With no scope.json setting anything for the model nothing is
exported and every program is as the generators' own defaults make it.

  resolve(cfg, draft_kind, environ=os.environ, kit=None, devices=None, slug=None)   (slug: the package slug, matched by model nodes)
      a frozen Choices: .env, every choice whose environment spelling differs from the model's default, and .block, the
      record build.py writes to the package's llm_config.json["resolved"]:
        {"scopes", "choices": {key: {"value", "from", "evidence"}}, "devices", "facets", "env": {NAME: value}, "dirty": [keys]}
      A registered variable already set by the caller wins over the resolution and, when it differs from what the resolution
      would have produced, is listed in "dirty": that build is not reproducible from the choices.
  Choices.export(environ)   sets .env into ENVIRON (the caller's values win)
  apply(...)                resolve() + export(); returns the block

Where the choices are: $LOOM_CHOICES, else ../choices next to this file. Standard library only.
"""
import dataclasses
import importlib.util
import json
import os
import sys
import types

import kits

HERE = os.path.dirname(os.path.abspath(__file__))
OFF = ("0", "off", "no", "false")


def find_kb_root():
    for c in (os.environ.get("LOOM_CHOICES"), os.path.join(HERE, "..", "choices")):
        if c and os.path.isfile(os.path.join(c, "resolve.py")):
            return os.path.abspath(c)
    return None


def load_resolver(kb_root):
    spec = importlib.util.spec_from_file_location("loom_kb_resolve", os.path.join(kb_root, "resolve.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass(frozen=True)
class Choices:
    """A model's resolved choices. block: the llm_config.json "resolved" record; env: the exported spelling of each
    choice that differs from the generators' default (None: the variable must be unset)."""
    block: types.MappingProxyType
    env: types.MappingProxyType

    def export(self, environ):
        """Sets env into ENVIRON; a variable the caller already set keeps its value (block["dirty"] lists it)."""
        for env, val in self.env.items():
            if env in environ:
                continue
            if val is None:
                environ.pop(env, None)
            else:
                environ[env] = val


def resolve(cfg, draft_kind, environ=None, kit=None, devices=None, slug=None):
    """The Choices of a model; reads ENVIRON (LOOM_RDNA4 and the caller's overrides, for "dirty") but does not change it."""
    environ = os.environ if environ is None else environ
    root = find_kb_root()
    if root is None:
        sys.exit("choices not found: set LOOM_CHOICES to loom_next/choices")
    rs = load_resolver(root)
    ch = rs.choices_module(root)
    kit = kit if kit is not None else kits.of(cfg.get("arch"))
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
    block = rs.resolved_block(res)
    block["dirty"] = sorted(dirty)
    return Choices(types.MappingProxyType(block), types.MappingProxyType(dict(res["env"])))


def apply(cfg, draft_kind, environ=None, kit=None, devices=None, slug=None):
    """resolve() and export into ENVIRON; returns the "resolved" block."""
    environ = os.environ if environ is None else environ
    choices = resolve(cfg, draft_kind, environ, kit, devices, slug)
    choices.export(environ)
    return dict(choices.block)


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
