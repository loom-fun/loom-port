"""`evaluate`: leave-one-out over the published models. Each is rebuilt from its header twice, with its own reviewed config
(the control) and with the review learned from the other models, and its kernels compared with the published package."""
import collections
import concurrent.futures as cf
import json
import os
import shutil
import time

from . import corpus, coverage, loom_ir, review, workspace


def rebuild(slug, mode, out):
    """mode own: the model's own published config; learned: inspect_gguf.py + the review learned from the OTHER models.
    -> (slug, mode, result, seconds)."""
    t0 = time.time()
    m = corpus.models()[slug]
    work = os.path.join(out, "_work", f"{slug}.{mode}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        review.stub_files(m, work)
        shutil.copy(corpus.tokenizer(slug), work)
        kit = workspace.make(work, m["overlay"])
        pcfg = corpus.reviewed_config(slug)
        fresh, warns = workspace.inspect(kit, work, os.path.basename(pcfg["gguf"]))
        if fresh is None:
            return slug, mode, {"error": "inspect: " + warns[-1][-200:]}, time.time() - t0
        if mode == "own":
            cfg = {**fresh, **pcfg}
        else:
            cfg, flags, _ = review.review(fresh, review.load_corpus(), review.header_keys(slug), exclude=slug)
            flags += [("generator", [w[:100]]) for w in warns] + ([] if cfg.get("chat") else [("chat", ["no chat block derived"])])
        for k in ("vision", "draft", "drafter", "assistant", "model_id"):   # the package's own build inputs
            if k in pcfg:
                cfg[k] = pcfg[k]
        rc, o = workspace.build(kit, work, cfg, corpus.build_args(m, slug=slug))
        if rc:
            err = {"error": "build: " + o.strip().splitlines()[-1][-200:]}
            if mode == "learned":
                err["flags"] = flags
            return slug, mode, err, time.time() - t0
        got, want = loom_ir.l0set(os.path.join(work, "pkg", "program")), loom_ir.l0set(corpus.programs(slug))
        res = {"identical": set(got) == set(want), "hashes": sorted(got), "want": len(want), "hit": len(set(got) & set(want)),
               "missing": sorted({want[h][0] for h in set(want) - set(got)})[:12]}
        if mode == "learned":
            res["flags"] = flags
            res["diff_keys"] = sorted(k for k in (set(pcfg) | set(cfg)) - review.SKIP if pcfg.get(k) != cfg.get(k))
        return slug, mode, res, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return slug, mode, {"error": repr(e)[:300]}, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate(a):
    slugs = [s for s in a.slugs.split(",") if s] or sorted(corpus.models())
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    results, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(rebuild, s, mode, out) for s in slugs for mode in ("own", "learned")]
        for f in cf.as_completed(futs):
            s, mode, r, dt = f.result()
            r["seconds"] = round(dt, 1)
            results.setdefault(s, {})[mode] = r
            state = r.get("error", "")[:120] or ("IDENTICAL" if r["identical"] else f"differs, {r['hit']}/{r['want']} kernels")
            print(f"{mode:8} {s:50} {state}  {dt:.0f}s", flush=True)
    shutil.rmtree(os.path.join(out, "_work"), ignore_errors=True)
    units = coverage.corpus_units()
    for s, r in results.items():   # the same stop as `port`: kernels no other published model has
        lr = r.get("learned", {})
        if s in units and "flags" in lr:
            new = coverage.score(units[s][1], coverage.published_closures(s))["new_units"]
            lr["flags"] += [("new op", new)] if new else []
    tot = collections.Counter()
    print()
    for s in sorted(results):
        own, lr = results[s].get("own", {}), results[s].get("learned", {})
        if "error" in lr and lr.get("flags"):
            verdict = f"FLAGGED, the generator could not build it ({lr['error'][7:90]}); flags {lr['flags']}"
        elif "error" in own or "error" in lr:
            verdict = "ERROR"
        elif lr["identical"]:
            verdict = "IDENTICAL to published"
        elif lr["hashes"] == own["hashes"]:
            verdict = "= control (the published package predates a generator change)"
        else:
            verdict = ("FLAGGED " if lr["flags"] else "MISS ") + f"differs in {lr['diff_keys']}, flags {lr['flags']}"
        lr["verdict"] = verdict
        tot["control"] += not own.get("error") and own.get("identical", False)
        tot["identical"] += verdict.startswith("IDENTICAL")
        tot["reproduced"] += verdict.startswith(("IDENTICAL", "="))
        tot["flagged"] += verdict.startswith("FLAGGED")
        tot["stopped"] += verdict.startswith(("IDENTICAL", "=")) and bool(lr.get("flags"))
        if not verdict.startswith("IDENTICAL"):
            print(f"  {s[:50]:50} {verdict}"[:220])
    n = len(results)
    print(f"\ncontrol (own reviewed config) identical to published: {tot['control']}/{n}")
    print(f"learned review, no LLM: identical to published {tot['identical']}/{n}, reproduces the control "
          f"{tot['reproduced']}/{n}; of the rest, flagged before building {tot['flagged']}/{n - tot['reproduced']}")
    print(f"reproduced but flagged anyway (port would have stopped for a review): {tot['stopped']}")
    secs = sorted(r["learned"]["seconds"] for r in results.values() if "learned" in r)
    print(f"time: {len(results)} models x 2 builds in {time.time() - t0:.0f} s wall clock ({a.jobs} jobs); learned build per model "
          f"median {secs[len(secs) // 2]:.0f} s, min {secs[0]:.0f} s, max {secs[-1]:.0f} s")
    json.dump(results, open(os.path.join(out, "evaluate.json"), "w"), indent=1)
