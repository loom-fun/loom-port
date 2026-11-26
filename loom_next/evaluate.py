"""`evaluate`: rebuild the validated models (loom_next/support.json: the loom-fun packages and the ports loom-next
recorded) from their GGUF headers with the generator alone and compare their kernels with the validated packages. The
stops `port` would make are judged as if each model were new (against the other validated models).

By default the gate: every validated model but those loom_next/gate.json lists as covered by the others (the same
generator branches and kernel families). --full rebuilds every one of them.

By default each model is built exactly as `port` builds it: its GGUF and mmproj headers, the added tokens of its GGUF
vocabulary, build.py's default settings at the default device's budget, the drafter drafters.json records for its GGUF
repo and no per-model tuning. --use gives back some of the validated package's own inputs, to measure what each is worth:
  build      its build settings (support.json: context, pool, prefill, rows, max tokens)
  drafter    its drafter block as validated (llm_config draft/drafter/assistant), instead of drafters.json's
  vision     its llm_config vision block, instead of the one add_vision.py derives from the mmproj header
  tuning     its slug, so the measured per-model data applies: choices/model/<slug>/ and its entries in the devices'
             results.json (the 16 GB and 890M presets)
  model_id   its validated model id
  tokenizer  its validated tokenizer_min.json
  all        every one of them: the regression check of the validated packages
"""
import concurrent.futures as cf
import json
import os
import shutil
import time

from . import corpus, coverage, drafters, loom_ir, support, workspace
from .port import added_tokens, build_args, sizing
from .triage import stops

INPUTS = ("build", "drafter", "vision", "tuning", "model_id", "tokenizer")
DRAFT_INPUTS = ("draft", "drafter", "assistant")
GATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate.json")


def gate():
    """The models evaluate rebuilds by default: support.json's, those gate.json lists as covered left out."""
    with open(GATE, encoding="utf-8") as f:
        covered = set(json.load(f)["covered"])
    return sorted(s for s in corpus.models() if s not in covered)


def presets_diff(got, want):
    """What differs between two model.json "presets" blocks: ["chat-r9700.execution.context_capacity: 35840, validated 36864", ...]."""
    out = [f"{p}: not validated" for p in got if p not in want] + [f"{p}: missing" for p in want if p not in got]
    if [p for p in got if p in want] != [p for p in want if p in got]:
        out.append(f"order {list(got)}, validated {list(want)}")
    for p in (p for p in want if p in got):
        for k in sorted(set(got[p]) | set(want[p])):
            g, w = got[p].get(k), want[p].get(k)
            if isinstance(g, dict) and isinstance(w, dict):
                out += [f"{p}.{k}.{f}: {g.get(f)}, validated {w.get(f)}" for f in sorted(set(g) | set(w)) if g.get(f) != w.get(f)]
            elif g != w:
                out.append(f"{p}.{k}: {g}, validated {w}")
    return out


def drafted(pcfg):
    """The validated package's drafter kind, or None."""
    kind = (pcfg.get("drafter") or {}).get("kind") or (pcfg.get("draft") or {}).get("kind")
    return kind if kind and kind != "none" else None


def tuned(slug):
    """Whether choices/ holds measured data of this model: a choices/model/<slug>/ node or a device results.json entry."""
    if os.path.isdir(os.path.join(workspace.CHOICES, "model", slug)):
        return True
    for root, _, files in os.walk(os.path.join(workspace.CHOICES, "device")):
        if "results.json" in files and slug in json.load(open(os.path.join(root, "results.json"), encoding="utf-8"))["models"]:
            return True
    return False


def rebuild(slug, out, use):
    """inspect_gguf.py + build.py on the model's header stubs, with the validated inputs USE -> (slug, result, seconds)."""
    t0 = time.time()
    m, pcfg = corpus.models()[slug], corpus.validated_config(slug)
    main = os.path.basename(pcfg["gguf"])
    work = os.path.join(out, "_work", slug)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        corpus.write_stubs(m, work)
        if "tokenizer" in use:
            shutil.copy(corpus.tokenizer(slug), work)
        else:
            json.dump({"added_tokens": added_tokens(os.path.join(work, main))},
                      open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        cfg, warns = workspace.inspect(work, main)
        if cfg is None:
            return slug, {"error": "inspect: " + warns[-1][-200:]}, time.time() - t0
        res = {"kit": workspace.kit_of(m["arch"]), "warnings": warns, "chat": bool(cfg.get("chat")), "config_diff": corpus.config_diff(cfg, pcfg)}
        if "vision" in use:
            cfg.update({k: pcfg[k] for k in ("vision",) if k in pcfg})
        elif (mm := next((n for n in m["files"] if "mmproj" in n.lower()), None)):
            cfg, res["vision_note"] = workspace.vision(work, cfg, m["files"][mm].get("repo", ""), mm)
        repo = (corpus.main_file(m) or next(iter(m["files"].values())))["repo"]
        if "drafter" in use:
            cfg.update({k: pcfg[k] for k in DRAFT_INPUTS if k in pcfg})
        elif (drafter := drafters.lookup(repo)) and all(f in m["files"] for _, f in drafters.files(drafter)):
            cfg = drafters.apply(cfg, drafter)
        model_id = m["model_id"] if "model_id" in use else repo.split("/")[-1].lower().removesuffix("-gguf")
        cfg["model_id"] = pcfg["model_id"] if "model_id" in use and "model_id" in pcfg else model_id
        if "build" in use:
            args = [a for a in corpus.build_args(dict(m, model_id=model_id)) if a != "--slug"]
            if "--draft-depth" in args and "drafter" not in use:
                i = args.index("--draft-depth")
                del args[i:i + 2]
        else:
            args = build_args(model_id)
            if "drafter" in use and m["build"].get("draft_depth"):
                args += ["--draft-depth", str(m["build"]["draft_depth"])]
        if "tuning" in use:
            args = ["--slug", slug] + args
        rc, o = workspace.build(work, cfg, args)
        if rc:
            return slug, dict(res, error="build: " + o.strip().splitlines()[-1][-200:]), time.time() - t0
        exp = corpus.expected(slug)
        got, want = loom_ir.l0set(os.path.join(work, "pkg", "program")), exp["kernels"]
        presets = json.load(open(os.path.join(work, "pkg", "model.json"), encoding="utf-8"))["presets"]
        b = sizing(o)
        b["prefill"] = (next(iter(presets.values())).get("execution") or {}).get("prefill_capacity")
        inputs = []   # the validated package's inputs this build did not get, and that differ from what it used
        if "build" not in use and any(m["build"].get(k) is not None and m["build"][k] != v for k, v in b.items()):
            inputs.append("build " + ", ".join(f"{k} {v} (validated {m['build'][k]})" for k, v in b.items()
                                               if m["build"].get(k) is not None and m["build"][k] != v))
        if "drafter" not in use and drafted(pcfg) and not drafters.lookup(repo):
            inputs.append(f"drafter {drafted(pcfg)}")
        if "vision" not in use and ("vision" in pcfg) != ("vision" in cfg):
            inputs.append(f"vision {'not derived' if 'vision' in pcfg else 'not validated'}")
        if "tuning" not in use and tuned(slug):
            inputs.append("tuning")
        res.update(identical=set(got) == set(want), want=len(want), hit=len(set(got) & set(want)), inputs=inputs,
                   build=b, missing=sorted({want[h][0] for h in set(want) - set(got)})[:12],
                   presets=presets_diff(presets, exp["presets"]))
        return slug, res, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return slug, {"error": repr(e)[:300]}, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate(a):
    use = set(INPUTS) if a.use == "all" else {u for u in a.use.split(",") if u}
    if use - set(INPUTS):
        raise SystemExit(f"--use: unknown {sorted(use - set(INPUTS))}; one of {', '.join(INPUTS)} or all")
    slugs = [s for s in a.slugs.split(",") if s] or (sorted(corpus.models()) if a.full else gate())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    print(f"validated inputs given back: {', '.join(sorted(use)) or 'none (exactly what port builds)'}")
    print(f"models: {len(slugs)} of the {len(corpus.models())} validated"
          + ("" if a.slugs or a.full else " (the gate: loom_next/gate.json's covered ones left out; --full for all)"))
    results, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for f in cf.as_completed([ex.submit(rebuild, s, out, use) for s in slugs]):
            s, r, dt = f.result()
            r["seconds"] = round(dt, 1)
            results[s] = r
            state = r.get("error", "")[:120] or ("IDENTICAL" if r["identical"] else f"differs, {r['hit']}/{r['want']} kernels")
            print(f"{s:50} {state}  {dt:.0f}s", flush=True)
    shutil.rmtree(os.path.join(out, "_work"), ignore_errors=True)
    for s, r in results.items():
        m = corpus.models()[s]
        new = (coverage.score(coverage.units(corpus.header(f))[1], support.pool(s))["new_units"]
               if (f := corpus.main_file(m)) else [])
        r["stops"] = stops({"chat": r.get("chat")}, r.get("warnings", []), new)
    n = len(results)
    same = sorted(s for s, r in results.items() if r.get("identical"))
    stopped = sorted(s for s, r in results.items() if r["stops"])
    silent = sorted(s for s in results if s not in same and s not in stopped)
    explained = sorted(s for s in silent if results[s].get("inputs"))
    print()
    for s in sorted(results):
        r = results[s]
        if s not in same:
            why = f"; validated inputs it lacks: {'; '.join(r['inputs'])}" if r.get("inputs") else ""
            print(f"  {s[:50]:50} {r.get('error') or 'differs: ' + ', '.join(r['missing'][:6])}"[:220] + why[:200])
    for s in sorted(results):
        if results[s].get("identical") and results[s]["config_diff"]:
            print(f"  {s[:50]:50} identical; its validated llm_config.json also differs in {results[s]['config_diff']}")
    for s in stopped:
        print(f"  {s[:50]:50} port would stop: {'; '.join(t[:70] for t in results[s]['stops'][:4])}"[:220])
    for s in sorted(results):
        if results[s].get("presets"):
            print(f"  {s[:50]:50} model.json presets differ: {'; '.join(results[s]['presets'][:4])}"[:220])
    presets_same = sorted(s for s, r in results.items() if "presets" in r and not r["presets"])
    presets_off = sorted(s for s, r in results.items() if r.get("presets"))
    presets_explained = [s for s in presets_off if results[s].get("inputs")]
    by_source = ", ".join(f"{src} {sum(corpus.models()[s]['source'] == src for s in same)}/"
                          f"{sum(corpus.models()[s]['source'] == src for s in results)}" for src in support.SOURCES)
    print(f"\nvalidated inputs given back: {', '.join(sorted(use)) or 'none (exactly what port builds)'}")
    print(f"generator alone, identical to the validated package: {len(same)}/{n} ({by_source})")
    print(f"model.json presets (default + per device) identical to the validated ones: {len(presets_same)}/{n}; of the "
          f"{len(presets_off)} that differ, {len(presets_explained)} were built from other inputs than the validated package; "
          f"unexplained: {sorted(set(presets_off) - set(presets_explained))}")
    print(f"port would stop for a review, judged as if new: {len(stopped)}/{n} ({len(set(stopped) - set(same))} of them not identical)")
    print(f"not identical and not stopped: {len(silent)}, {len(explained)} of them built from other inputs than the "
          f"validated package (drafter, build settings, tuning, vision); unexplained: {sorted(set(silent) - set(explained))}")
    secs = sorted(r["seconds"] for r in results.values())
    print(f"time: {n} builds in {time.time() - t0:.0f} s wall clock ({a.jobs} jobs); per model median {secs[n // 2]:.0f} s, "
          f"min {secs[0]:.0f} s, max {secs[-1]:.0f} s")
    json.dump(results, open(os.path.join(out, "evaluate.json"), "w"), indent=1)
