"""The per-device presets of model.json: `<first preset><preset_suffix>` (`chat-r9700`, `chat-16gb`, `chat-gfx1150`), the serving
settings one GPU needs beyond the default preset. A device node's "preset_from" (loom_next/choices/device/<family>/<device>/device.json)
says where they come from:

  fit       computed from the package's own sizing and the device's memory_bytes. The memory left after the weights (drafter and
            projector included), the largest program's scratch at the preset's prefill chunk, the recurrent state of its rows and
            0.65 x the projector (the image producer's scratch) bounds the context: below the native context it is the preset's
            context_capacity. The exec.* choices the scope rules set for the model on the device go over it (exec.context_cap: a
            measured limit). A device served with --pool_backing=fixed commits the pool eagerly, so its context_capacity is also
            capped to the KV positions that fit beside the fixed bytes.
  results   measured: results.json next to device.json, one entry per model ({"fits", "max_context", "execution", "serve_args"}). A model with
            no fitting entry gets no preset there. The preset copies the preset of the device "same_programs_as" names (the R9700's
            for the gfx1201 16 GB class) when the package has one, and takes context_capacity = max_context. It is written for every
            fitting model when "preset_always" is set, else only where the entry sets execution or admits less context than that base.

Fit devices come first (a measured preset may copy one), then the measured ones by device name.

  add(card, cfg, slug, draft, sizing)   (CARD (model.json) with the presets, SERVED); sizing(prefill, rows) -> (fixed bytes, KV
                                        bytes per position, context): the package's resident bytes at that prefill chunk and row
                                        count. SERVED: {device: None where the package does not fit, else {} or the measured
                                        {"serve_args"}}. The default device (the one with build_memory_gib) serves; a fit device
                                        when the package fits it, a measured one when its entry fits. A device the rules don't
                                        decide is left out
  info(card, served, weight_bytes, memory_bytes, serve_args)
                                        info.json: each served device's Quick start (quick_start), the others "unsupported"
"""
import copy
import importlib.util
import json
import os

import kb_choices

HEADROOM = 2_000_000_000   # bytes beyond the fixed bytes and the KV cache a GPU keeps free
EXEC_KEYS = ("prefill_capacity", "context_capacity", "rows", "draft_depth", "cache_target_bytes")   # model.json execution fields, in this order
QUICK_START_DEVICE = "amdgpu://?completion_spin_ns=4294967295"   # the active wait loom-fun's cards are measured with
PRELOAD_FLAG = "--parameter_mode=preload"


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


def devices():
    """The registry's devices ({key: device dict}, in registry order), or {} without the choices."""
    root = kb_choices.find_kb_root()
    if root is None:
        return {}
    spec = importlib.util.spec_from_file_location("loom_choices_registry", os.path.join(root, "registry.py"))
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    return registry.devices()


def add(card, cfg, slug, draft, sizing):
    root = kb_choices.find_kb_root()
    if root is None:
        return card, {}
    rs = kb_choices.load_resolver(root)
    devs = devices()
    served = {dev: {} for dev, d in devs.items() if d.get("build_memory_gib")}
    first = next(iter(card["presets"]))
    for dev, d in devs.items():
        if d.get("preset_from") != "fit" or not d.get("memory_bytes"):
            continue
        rule = {k[len("exec."):]: v["value"] for k, v in rs.device_execution(cfg, dev, root, draft, slug).items()}
        fixed_backing = "--pool_backing=fixed" in (d.get("card") or {}).get("serve_args", [])
        ex = fit_execution(d["memory_bytes"], rule, sizing, card["presets"][first]["execution"], fixed_backing)
        served[dev] = None if ex is None else {}
        if ex:
            _with_preset(card, f"{first}{d['preset_suffix']}", ex)
    measured = []
    for dev, d in devs.items():
        path = os.path.join(root, d["path"], "results.json")
        if d.get("preset_from") != "results" or not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            res = json.load(f)
        entry = res["models"].get(slug)
        if entry:
            served[dev] = {k: entry[k] for k in ("serve_args",) if k in entry} if entry["fits"] else None
        if entry and entry["fits"]:
            measured.append((entry.get("date") or "", dev, d, res, entry))
    # presets in the order the devices were measured, as in the published model.json
    for _, dev, d, res, entry in sorted(measured, key=lambda m: m[:2]):
        other = devs.get(res.get("same_programs_as"))
        base = f"{first}{other['preset_suffix']}" if other else None
        base_ex = (card["presets"].get(base) or card["presets"][first])["execution"]
        ex = dict(entry.get("execution") or {})
        if entry.get("max_context"):
            ex.setdefault("context_capacity", entry["max_context"])
        needed = res.get("preset_always") or entry.get("execution") or (ex.get("context_capacity") or 0) < (base_ex.get("context_capacity") or 1 << 62)
        if needed and ex:
            _with_preset(card, f"{first}{d['preset_suffix']}", ex, base=base if base in card["presets"] else None)
    return card, {dev: served[dev] for dev in devs if dev in served}


def quick_start(card, d, measured, weight_bytes, memory_bytes, serve_args=()):
    """How the package's card Quick start serves it on device D (loom-skills card_lib.quick_start): the preset, the loom-serve --device
    URI and every other flag after --model. The serve_args MEASURED for the model on the device as they are, else the device's own flags
    (device.json card.serve_args) and --parameter_mode=preload where the host copy of WEIGHT_BYTES fits (card.preload_max_weight_bytes:
    null = any size; absent = never); then the package's own SERVE_ARGS (llm_config.json "serve"). A device with none of these takes
    --memory_bytes=MEMORY_BYTES, at most its own memory_bytes. The preset is the device's `<first preset><preset_suffix>` when the package
    has it, else the first."""
    c = d.get("card") or {}
    if "serve_args" in measured:
        args = list(measured["serve_args"])
    else:
        args = list(c.get("serve_args") or [])
        limit = c.get("preload_max_weight_bytes", 0)
        if "preload_max_weight_bytes" in c and (limit is None or weight_bytes <= limit):
            args.append(PRELOAD_FLAG)
    args += [x for x in serve_args if x not in args]
    if not args and memory_bytes:
        args.append(f"--memory_bytes={min(memory_bytes, d.get('memory_bytes') or memory_bytes)}")
    first = next(iter(card["presets"]))
    alt = f"{first}{d.get('preset_suffix') or ''}"
    return {"preset": alt if alt in card["presets"] else first, "device": QUICK_START_DEVICE, "args": args}


def info(card, served, weight_bytes, memory_bytes, serve_args=()):
    """info.json for a package: {"devices": {device: {"quick_start": ...}}} for each device SERVED says it serves, {"state": "unsupported"}
    for the ones it says it does not. Launchers (Lemonade) start loom-serve with exactly the recorded quick_start; gates and performance
    are added by loom-fun's publishing step."""
    devs = devices()
    return {"schema": "loom-next/info/1",
            "devices": {dev: {"state": "unsupported"} if measured is None else
                        {"quick_start": quick_start(card, devs[dev], measured, weight_bytes, memory_bytes, serve_args)}
                        for dev, measured in served.items()}}
