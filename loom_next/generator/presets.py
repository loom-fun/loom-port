"""The per-device presets of model.json: `<first preset><preset_suffix>` (`chat-r9700`, `chat-16gb`, `chat-gfx1150`), the serving
settings one GPU needs beyond the default preset. A device node's "preset_from" (loom_next/choices/device/<family>/<device>/device.json)
says where they come from:

  fit       computed from the package's own sizing and the device's memory_bytes. The memory left after the weights (drafter and
            projector included), the largest program's scratch at the preset's prefill chunk, the recurrent state of its rows and
            0.65 x the projector (the image producer's scratch) bounds the context: below the native context it is the preset's
            context_capacity. The exec.* choices the scope rules set for the model on the device go over it (exec.context_cap: a
            measured limit). A device served with --pool_backing=fixed commits the pool eagerly, so its context_capacity is also
            capped to the KV positions that fit beside the fixed bytes.
  results   measured: results.json next to device.json, one entry per model ({"fits", "max_context", "execution"}). A model with
            no fitting entry gets no preset there. The preset copies the preset of the device "same_programs_as" names (the R9700's
            for the gfx1201 16 GB class) when the package has one, and takes context_capacity = max_context. It is written for every
            fitting model when "preset_always" is set, else only where the entry sets execution or admits less context than that base.

Fit devices come first (a measured preset may copy one), then the measured ones by device name.

  add(card, cfg, slug, draft, sizing)   CARD (model.json) with the presets; sizing(prefill, rows) -> (fixed bytes, KV bytes per
                                        position, context): the package's resident bytes at that prefill chunk and row count
"""
import copy
import importlib.util
import json
import os

import kb_choices

HEADROOM = 2_000_000_000   # bytes beyond the fixed bytes and the KV cache a GPU keeps free
EXEC_KEYS = ("prefill_capacity", "context_capacity", "rows", "draft_depth", "cache_target_bytes")   # model.json execution fields, in this order


def _blocks(n):
    return max(0, int(n) // 1024 * 1024)


def _with_preset(card, name, execution, base=None):
    first = next(iter(card["presets"]))
    alt = copy.deepcopy(card["presets"].get(base or name) or card["presets"][first])
    alt["execution"].update(execution)
    ex = alt["execution"]
    if "pool_capacity" in ex and ex.get("context_capacity"):
        ex["pool_capacity"] = min(ex["pool_capacity"], ex["context_capacity"])
    card["presets"][name] = alt


def fit_execution(mem, rule, sizing, base, fixed_backing):
    """The execution a fit device's preset sets ({} when the default preset serves the device as it is), or None when the package
    does not fit MEM. RULE: the exec.* values of the scope rules (keys without "exec.")."""
    block = {k: rule[k] for k in EXEC_KEYS if k in rule}
    fixed, kvpp, ctx = sizing(block.get("prefill_capacity"), block.get("rows"))
    kv = kvpp * ctx
    if fixed + HEADROOM >= mem:
        return None
    room = _blocks((mem - fixed - HEADROOM) // kvpp) if kvpp else None   # KV positions beside the fixed bytes
    cap = rule.get("context_cap")
    served = None
    if fixed + kv + HEADROOM > mem or (cap and cap < ctx):
        served = room if kv else ctx
        served = min(served, cap) if cap else served
    ex = {"context_capacity": served} if served and block else {}
    ex.update(block)
    if served and "context_capacity" not in ex:
        ex["context_capacity"] = served
    pool = ex.get("context_capacity") or base.get("context_capacity")
    if fixed_backing and room is not None and pool and pool > room:
        ex["context_capacity"] = room
    return ex


def add(card, cfg, slug, draft, sizing):
    root = kb_choices.find_kb_root()
    if root is None:
        return card
    rs = kb_choices.load_resolver(root)
    spec = importlib.util.spec_from_file_location("loom_choices_registry", os.path.join(root, "registry.py"))
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    devices = registry.devices()
    first = next(iter(card["presets"]))
    for dev, d in devices.items():
        if d.get("preset_from") != "fit" or not d.get("memory_bytes"):
            continue
        rule = {k[len("exec."):]: v["value"] for k, v in rs.device_execution(cfg, dev, root, draft, slug).items()}
        fixed_backing = "--pool_backing=fixed" in (d.get("card") or {}).get("serve_args", [])
        ex = fit_execution(d["memory_bytes"], rule, sizing, card["presets"][first]["execution"], fixed_backing)
        if ex:
            _with_preset(card, f"{first}{d['preset_suffix']}", ex)
    measured = []
    for dev, d in devices.items():
        path = os.path.join(root, d["path"], "results.json")
        if d.get("preset_from") != "results" or not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        entry = res["models"].get(slug)
        if entry and entry["fits"]:
            measured.append((entry.get("date") or "", dev, d, res, entry))
    # presets in the order the devices were measured, as in the published model.json
    for _, dev, d, res, entry in sorted(measured, key=lambda m: m[:2]):
        other = devices.get(res.get("same_programs_as"))
        base = f"{first}{other['preset_suffix']}" if other else None
        base_ex = (card["presets"].get(base) or card["presets"][first])["execution"]
        ex = dict(entry.get("execution") or {})
        if entry.get("max_context"):
            ex.setdefault("context_capacity", entry["max_context"])
        needed = res.get("preset_always") or entry.get("execution") or (ex.get("context_capacity") or 0) < (base_ex.get("context_capacity") or 1 << 62)
        if needed and ex:
            _with_preset(card, f"{first}{d['preset_suffix']}", ex, base=base if base in card["presets"] else None)
    return card
