"""`evaluate`: rebuild every published model from its GGUF header with the generator alone and compare its kernels with
the published package. The stops `port` would make are judged as if each model were new (against the other models)."""
import concurrent.futures as cf
import json
import os
import shutil
import time

from . import corpus, coverage, loom_ir, workspace
from .triage import stops


def presets_diff(got, want):
    """What differs between two model.json "presets" blocks: ["chat-r9700.execution.context_capacity: 35840, published 36864", ...]."""
    out = [f"{p}: not published" for p in got if p not in want] + [f"{p}: missing" for p in want if p not in got]
    if [p for p in got if p in want] != [p for p in want if p in got]:
        out.append(f"order {list(got)}, published {list(want)}")
    for p in (p for p in want if p in got):
        for k in sorted(set(got[p]) | set(want[p])):
            g, w = got[p].get(k), want[p].get(k)
            if isinstance(g, dict) and isinstance(w, dict):
                out += [f"{p}.{k}.{f}: {g.get(f)}, published {w.get(f)}" for f in sorted(set(g) | set(w)) if g.get(f) != w.get(f)]
            elif g != w:
                out.append(f"{p}.{k}: {g}, published {w}")
    return out


def rebuild(slug, out):
    """inspect_gguf.py + build.py on the model's header stubs, with its deployment inputs -> (slug, result, seconds)."""
    t0 = time.time()
    m, pcfg = corpus.models()[slug], corpus.published_config(slug)
    work = os.path.join(out, "_work", slug)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        corpus.write_stubs(m, work)
        shutil.copy(corpus.tokenizer(slug), work)
        overlay = workspace.OVERLAY_OF.get(m["arch"])
        kit = workspace.make(work, overlay)
        cfg, warns = workspace.inspect(kit, work, os.path.basename(pcfg["gguf"]))
        if cfg is None:
            return slug, {"error": "inspect: " + warns[-1][-200:]}, time.time() - t0
        res = {"overlay": overlay, "warnings": warns, "chat": bool(cfg.get("chat")), "config_diff": corpus.config_diff(cfg, pcfg)}
        cfg.update({k: pcfg[k] for k in corpus.BUILD_INPUTS if k in pcfg})
        rc, o = workspace.build(kit, work, cfg, corpus.build_args(m, slug=slug))
        if rc:
            return slug, dict(res, error="build: " + o.strip().splitlines()[-1][-200:]), time.time() - t0
        got, want = loom_ir.l0set(os.path.join(work, "pkg", "program")), loom_ir.l0set(corpus.programs(slug))
        res.update(identical=set(got) == set(want), want=len(want), hit=len(set(got) & set(want)),
                   missing=sorted({want[h][0] for h in set(want) - set(got)})[:12],
                   presets=presets_diff(json.load(open(os.path.join(work, "pkg", "model.json"), encoding="utf-8"))["presets"],
                                        json.load(open(os.path.join(corpus.HUB, slug, "model.json"), encoding="utf-8"))["presets"]))
        return slug, res, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return slug, {"error": repr(e)[:300]}, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate(a):
    slugs = [s for s in a.slugs.split(",") if s] or sorted(corpus.models())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    results, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for f in cf.as_completed([ex.submit(rebuild, s, out) for s in slugs]):
            s, r, dt = f.result()
            r["seconds"] = round(dt, 1)
            results[s] = r
            state = r.get("error", "")[:120] or ("IDENTICAL" if r["identical"] else f"differs, {r['hit']}/{r['want']} kernels")
            print(f"{s:50} {state}  {dt:.0f}s", flush=True)
    shutil.rmtree(os.path.join(out, "_work"), ignore_errors=True)
    units = coverage.corpus_units(validated=False)
    for s, r in results.items():
        new = coverage.score(units[s][1], coverage.published_closures(s, validated=False))["new_units"] if s in units else []
        r["stops"] = stops({"chat": r.get("chat")}, r.get("warnings", []), new)
    n = len(results)
    same = sorted(s for s, r in results.items() if r.get("identical"))
    stopped = sorted(s for s, r in results.items() if r["stops"])
    silent = sorted(s for s in results if s not in same and s not in stopped)
    print()
    for s in sorted(results):
        r = results[s]
        if s not in same:
            print(f"  {s[:50]:50} {r.get('error') or 'differs: ' + ', '.join(r['missing'][:6])}"[:220])
    for s in sorted(results):
        if results[s].get("identical") and results[s]["config_diff"]:
            print(f"  {s[:50]:50} identical; its published llm_config.json also differs in {results[s]['config_diff']}")
    for s in stopped:
        print(f"  {s[:50]:50} port would stop: {'; '.join(t[:70] for t in results[s]['stops'][:4])}"[:220])
    for s in sorted(results):
        if results[s].get("presets"):
            print(f"  {s[:50]:50} model.json presets differ: {'; '.join(results[s]['presets'][:4])}"[:220])
    presets_same = sorted(s for s, r in results.items() if "presets" in r and not r["presets"])
    print(f"\ngenerator alone, identical to the published package: {len(same)}/{n}")
    print(f"model.json presets (default + per device) identical to the published ones: {len(presets_same)}/{n}")
    print(f"port would stop for a review, judged as if new: {len(stopped)}/{n} ({len(set(stopped) - set(same))} of them not identical)")
    print(f"not identical and not stopped (silently wrong): {len(silent)}" + (f" {silent}" if silent else ""))
    secs = sorted(r["seconds"] for r in results.values())
    print(f"time: {n} builds in {time.time() - t0:.0f} s wall clock ({a.jobs} jobs); per model median {secs[n // 2]:.0f} s, "
          f"min {secs[0]:.0f} s, max {secs[-1]:.0f} s")
    json.dump(results, open(os.path.join(out, "evaluate.json"), "w"), indent=1)
