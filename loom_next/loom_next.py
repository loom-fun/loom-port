"""loom-next: port GGUF models to Loom by reusing what the loom-fun hub already published, with no LLM when possible.

  python loom_next.py triage SPEC...           what is already done, and whether an LLM is needed (header only, seconds)
  python loom_next.py port ORG/REPO [options]  build the package with the kit and the learned review (no LLM)
  python loom_next.py evaluate [--slugs A,B]   leave-one-out over the published models: the 45/51 measurement
  python loom_next.py corpus                   re-harvest corpus.json from the fleet's header dumps

SPEC is a published package slug (judged leave-one-out against the other models) or ORG/REPO[:FILE.gguf] on Hugging Face.
"""
import argparse
import collections
import concurrent.futures as cf
import json
import os
import shutil
import sys
import tempfile
import time

import coverage
import review_rules as rr
from kit import BLOBS, FLEET, HUB, build_args, build_env, gguf_stub, kit_dir, l0set, sh, write_stub


def manifest():
    return json.load(open(os.path.join(FLEET, "manifest.json")))["models"]


def kit_for(arch, rows, models):
    """The kit example most published models of the architecture were built with (None: the plain starter)."""
    kits = collections.Counter(models[s].get("kit") for s, (a, _, _) in rows.items() if a == arch)
    return kits.most_common(1)[0][0] if kits else None


def pick_gguf(repo, quant="Q4_K_M"):
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf")]
    main = [f for f in files if "mmproj" not in f.lower()]
    fn = next((f for f in main if quant in f and ("-of-" not in f or "00001-of" in f)), None)
    if not fn:
        sys.exit(f"{repo}: no {quant} GGUF")
    mmproj = next((f for f in files if "mmproj" in f.lower() and "f16" in f.lower()), None) or \
        next((f for f in files if "mmproj" in f.lower()), None)
    return fn, mmproj


def run_inspect(dumps, gguf_name, kit, work=None):
    """inspect_gguf.py on header stubs -> (draft config or None, the kit's WARNING / chat FAIL lines)."""
    tmp = work is None
    work = work or tempfile.mkdtemp(prefix="loom-next-")
    try:
        for name, d in dumps.items():
            write_stub(d, os.path.join(work, name), BLOBS)
        k = kit_dir(kit, work)
        rc, o = sh([sys.executable, os.path.join(k, "inspect_gguf.py"), gguf_name, "fresh.json"], work)
        if rc:
            return None, o.strip().splitlines()[-1:]
        return json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8")), \
            [ln for ln in o.splitlines() if ln.startswith(("WARNING", "chat FAIL"))]
    finally:
        if tmp:
            shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------- triage
def triage(spec):
    models, rows, F = manifest(), rr.load_corpus(), coverage.fleet_units()
    if spec in models:
        exclude, m = spec, models[spec]
        dumps = {n: gguf_stub.load(os.path.join(FLEET, f["dump"])) for n, f in m["files"].items()}
        main_name = os.path.basename(rows[spec][2]["gguf"])
        hkeys = rr.header_keys(spec)
    else:
        exclude = None
        repo, _, fn = spec.partition(":")
        fn = fn or pick_gguf(repo)[0]
        main_name = os.path.basename(fn)
        dumps = {main_name: gguf_stub.dump(f"https://huggingface.co/{repo}/resolve/main/{fn}", BLOBS)}
        hkeys = rr.keys_of_header(dumps[main_name])
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, [coverage.closure(V) for k, (_, V) in F.items() if k != exclude])
    archs = {a for k, (a, _) in F.items() if k != exclude}
    print(f"== {spec}  (arch {arch}{'' if arch in archs else ', NEVER PORTED'})")
    print(f"kernels : {100 * s['have']:.0f}% already published, {100 * s['regen']:.0f}% re-specialized by the kit, "
          f"{100 * s['new']:.0f}% new")
    for u in s["new_units"][:12]:
        print(f"           new  {u}")

    rest = {k: v for k, v in rows.items() if k != exclude}
    kit = models[spec].get("kit") if exclude else kit_for(arch, rest, models)
    fresh, warn = run_inspect(dumps, main_name, kit)
    if fresh is None:
        print(f"config  : inspect_gguf.py FAILED with kit {kit or 'starter'}: {warn}")
        print("verdict : LLM port (the kit cannot read this model)")
        return
    chat_before = json.dumps(fresh.get("chat"), sort_keys=True)
    cfg, flags, applied = rr.review(fresh, rows, hkeys, exclude)
    if json.dumps(cfg.get("chat"), sort_keys=True) != chat_before:
        print("chat    : derived block matches reviewed packages whose review changed it -> their reviewed block taken")
    print(f"config  : kit {kit or 'starter'} inspect_gguf.py + {len(applied)} learned review rule(s) {applied}")
    bad_chat = not cfg.get("chat") or any("chat" in w for w in warn)
    print(f"chat    : {'NEEDS REVIEW' if bad_chat else 'derived from the template, every probe OK or unsupported by it'}")
    for w in warn:
        print(f"kit     : {w[:150]}")
    for k, why in flags:
        print(f"flag    : '{k}' - the reviewed corpus never decided it with header key(s) {why}")
    todo = [f"port op {u}" for u in s["new_units"]] + [f"review '{k}'" for k, _ in flags] + (["review chat"] if bad_chat else []) \
        + [f"kit warning: {w[9:70]}" for w in warn if "chat" not in w]
    if not todo:
        print("verdict : NO LLM - build with the kit, then the golden/e2e check (all kernels have published twins)")
    else:
        print(f"verdict : LLM needed for {len(todo)} item(s): " + "; ".join(todo[:10]))
    if exclude:
        pcfg = rows[spec][2]
        diff = sorted(k for k in (set(pcfg) | set(cfg)) - rr.SKIP if cfg.get(k) != pcfg.get(k))
        print(f"truth   : published config differs from this prediction in {diff or 'nothing'}")


# ------------------------------------------------------------------------------------------------------------ port
def added_tokens(stub_path):
    """tokenizer.json's added_tokens as the programs use them: control + user-defined tokens of the GGUF vocabulary."""
    import gguf
    f = gguf.GGUFReader(stub_path).fields
    toks, types = f["tokenizer.ggml.tokens"], f["tokenizer.ggml.token_type"]
    return [{"content": bytes(toks.parts[ti]).decode("utf-8", "replace"), "id": i}
            for i, (ti, yi) in enumerate(zip(toks.data, types.data)) if int(types.parts[yi][0]) in (3, 4)]


def find_tokenizer(repo, d, added):
    """The first HF tokenizer.json whose added tokens equal the GGUF vocabulary's: the GGUF's general.base_model.* repos,
    then the repo without -GGUF (gated or missing repos skipped)."""
    from huggingface_hub import hf_hub_download
    kv = {e["key"]: coverage.kv_value(e) for e in d["kv"] if e["key"].startswith("general.base_model.")}
    cands = [kv.get(f"general.base_model.{i}.repo_url", "").split("huggingface.co/", 1)[-1].strip("/")
             for i in range(int(kv.get("general.base_model.count") or 0))
             if "huggingface.co/" in (kv.get(f"general.base_model.{i}.repo_url") or "")]
    for cand in dict.fromkeys(cands + [repo.removesuffix("-GGUF").removesuffix("-gguf")]):
        try:
            p = hf_hub_download(cand, "tokenizer.json")
        except Exception as ex:  # noqa: BLE001
            print(f"    {cand}: no tokenizer.json ({type(ex).__name__})")
            continue
        if [{"content": t["content"], "id": t["id"]} for t in json.load(open(p, encoding="utf-8"))["added_tokens"]] == added:
            return cand, p
        print(f"    {cand}: added tokens differ from the GGUF vocabulary")
    return None, None


def projector(d):
    for e in d["kv"]:
        if e["key"] in ("clip.projector_type", "clip.vision.projector_type"):
            return coverage.kv_value(e)
    return None


def port(a):
    models, rows = manifest(), rr.load_corpus()
    main_f, mmproj_f = pick_gguf(a.repo, a.quant)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(os.getcwd(), "out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    url = lambda f: f"https://huggingface.co/{a.repo}/resolve/main/{f}"  # noqa: E731

    print(f"[1] header of {main_f}" + (f" + {mmproj_f}" if mmproj_f else ""))
    main_name = os.path.basename(main_f)
    dumps = {main_name: gguf_stub.dump(url(main_f), BLOBS)}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_stub.dump(url(mmproj_f), BLOBS)
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, [coverage.closure(V) for _, V in coverage.fleet_units().values()])
    print(f"    {arch}: {100 * s['have']:.0f}% of kernels already published, {100 * s['regen']:.0f}% re-specialized, "
          f"{100 * s['new']:.0f}% new {s['new_units']}")

    kit_name = kit_for(arch, rows, models)
    fresh, warns = run_inspect(dumps, main_name, kit_name, work)
    if fresh is None:
        sys.exit(f"[2] inspect_gguf.py failed: {warns}")
    kit = os.path.join(work, "kit")
    cfg, flags, applied = rr.review(fresh, rows, rr.keys_of_header(dumps[main_name]))
    print(f"[2] kit {kit_name or 'starter'} inspect + rules {applied}; flags {flags}; kit warnings {warns}")
    if flags or warns or s["new_units"]:
        sys.exit("    -> needs an LLM, stopping")

    added = added_tokens(os.path.join(work, main_name))
    if not a.tokenizer:
        src, a.tokenizer = find_tokenizer(a.repo, dumps[main_name], added)
        if src:
            print(f"[3] tokenizer.json from {src}")
    if a.tokenizer:
        hf = [{"content": t["content"], "id": t["id"]} for t in json.load(open(a.tokenizer, encoding="utf-8"))["added_tokens"]]
        if hf != added:
            sys.exit(f"[3] {a.tokenizer}: added tokens differ from the GGUF vocabulary ({len(hf)} vs {len(added)})")
        shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        print(f"[3] tokenizer.json: its {len(added)} added tokens match the GGUF vocabulary")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        print(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary (serving needs a full tokenizer.json)")

    sib = max((k for k, v in rows.items() if v[0] == arch),
              key=lambda k: sum(rows[k][2].get(g) == cfg.get(g) for g in ("hidden", "layers", "heads", "kv_heads", "ffn", "vocab")))
    pcfg = rows[sib][2]
    if mmproj_f and pcfg.get("vision"):
        sib_mm = next(n for n in models[sib]["files"] if "mmproj" in n.lower())
        if projector(gguf_stub.load(os.path.join(FLEET, models[sib]["files"][sib_mm]["dump"]))) == \
                projector(dumps[os.path.basename(mmproj_f)]):
            cfg["vision"] = dict(pcfg["vision"], mmproj=os.path.basename(mmproj_f))
    b = {k: v for k, v in models[sib]["build"].items() if k != "draft_depth"}
    cfg["model_id"] = model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
    print(f"[4] packaging from {sib}: vision={'yes' if 'vision' in cfg else 'no'}, presets {b}, no drafter")

    rc, o = sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"]
               + build_args({"build": b, "model_id": model_id}, slug=slug), work, build_env())
    if rc:
        sys.exit("[5] build.py failed: " + o.strip()[-600:])
    got, base = l0set(os.path.join(work, "pkg", "program")), l0set(os.path.join(HUB, sib, "program"))
    pub = {}
    for p in os.listdir(HUB):
        if os.path.isdir(os.path.join(HUB, p, "program")):
            for h in l0set(os.path.join(HUB, p, "program")):
                pub.setdefault(h, p)
    in_pub = [h for h in got if h in pub]
    novel = sorted(got[h][0] for h in got if h not in pub)
    lines = sum(v[1] for v in got.values())
    print(f"[5] built {len(got)} kernels/programs: {sum(h in base for h in got)} identical to {sib}, {len(in_pub)} identical "
          f"to some published package ({100 * sum(got[h][1] for h in in_pub) / max(1, lines):.0f}% of lines); "
          f"{len(novel)} never published: {novel[:12]}")
    if a.weights:
        dst = os.path.join(work, "pkg", "parameter", main_name)
        if os.path.getsize(a.weights) != dumps[main_name]["size"]:
            sys.exit(f"--weights {a.weights}: size differs from the header's file")
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(a.weights, dst)
        except OSError:
            shutil.copy(a.weights, dst)
        print(f"    weights: {dst}")
    print(f"    package: {os.path.join(work, 'pkg')}")


# -------------------------------------------------------------------------------------------------------- evaluate
def rebuild(slug, m, mode, out):
    """Rebuild a published model from its header with the kit. mode own: its own published config (the control);
    learned: inspect_gguf.py + the review learned from the OTHER published models. -> (slug, mode, result, seconds)."""
    t0 = time.time()
    work = os.path.join(out, "_work", f"{slug}.{mode}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        for name, f in m["files"].items():
            write_stub(gguf_stub.load(os.path.join(FLEET, f["dump"])), os.path.join(work, name))
        shutil.copy(os.path.join(FLEET, slug, "tokenizer_min.json"), work)
        kit = kit_dir(m.get("kit"), work)
        pcfg = json.load(open(os.path.join(FLEET, slug, "llm_config.json"), encoding="utf-8"))
        rc, o = sh([sys.executable, os.path.join(kit, "inspect_gguf.py"), os.path.basename(pcfg["gguf"]), "fresh.json"], work)
        if rc:
            return slug, mode, {"error": "inspect: " + o.strip().splitlines()[-1][-200:]}, time.time() - t0
        fresh = json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8"))
        warns = [ln for ln in o.splitlines() if ln.startswith(("WARNING", "chat FAIL"))]
        if mode == "own":
            cfg = {**fresh, **pcfg}
        else:
            cfg, flags, _ = rr.review(fresh, rr.load_corpus(), rr.header_keys(slug), exclude=slug)
            flags += [("kit", [w[:100]]) for w in warns] + ([] if cfg.get("chat") else [("chat", ["no chat block derived"])])
        for k in ("vision", "draft", "drafter", "assistant", "model_id"):   # the package's own build inputs
            if k in pcfg:
                cfg[k] = pcfg[k]
        json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
        rc, o = sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"] + build_args(m, slug=slug), work, build_env())
        if rc:
            err = {"error": "build: " + o.strip().splitlines()[-1][-200:]}
            if mode == "learned":
                err["flags"] = flags
            return slug, mode, err, time.time() - t0
        got, want = l0set(os.path.join(work, "pkg", "program")), l0set(os.path.join(HUB, slug, "program"))
        res = {"identical": set(got) == set(want), "hashes": sorted(got), "want": len(want), "hit": len(set(got) & set(want)),
               "missing": sorted({want[h][0] for h in set(want) - set(got)})[:12]}
        if mode == "learned":
            res["flags"] = flags
            res["diff_keys"] = sorted(k for k in (set(pcfg) | set(cfg)) - rr.SKIP if pcfg.get(k) != cfg.get(k))
        return slug, mode, res, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return slug, mode, {"error": repr(e)[:300]}, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate(a):
    models = manifest()
    slugs = [s for s in a.slugs.split(",") if s] or sorted(models)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    results, t0 = {}, time.time()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(rebuild, s, models[s], mode, out) for s in slugs for mode in ("own", "learned")]
        for f in cf.as_completed(futs):
            s, mode, r, dt = f.result()
            r["seconds"] = round(dt, 1)
            results.setdefault(s, {})[mode] = r
            state = r.get("error", "")[:120] or ("IDENTICAL" if r["identical"] else f"differs, {r['hit']}/{r['want']} kernels")
            print(f"{mode:8} {s:50} {state}  {dt:.0f}s", flush=True)
    shutil.rmtree(os.path.join(out, "_work"), ignore_errors=True)
    F = coverage.fleet_units()
    for s, r in results.items():   # the same stop as `port`: kernels no other published model has
        lr = r.get("learned", {})
        if s in F and "flags" in lr:
            new = coverage.score(F[s][1], [coverage.closure(V) for k, (_, V) in F.items() if k != s])["new_units"]
            lr["flags"] += [("new op", new)] if new else []
    tot = collections.Counter()
    print()
    for s in sorted(results):
        own, lr = results[s].get("own", {}), results[s].get("learned", {})
        if "error" in lr and lr.get("flags"):
            verdict = f"FLAGGED, the kit could not build it ({lr['error'][7:90]}); flags {lr['flags']}"
        elif "error" in own or "error" in lr:
            verdict = "ERROR"
        elif lr["identical"]:
            verdict = "IDENTICAL to published"
        elif lr["hashes"] == own["hashes"]:
            verdict = "= control (the published package predates a kit change)"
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("triage")
    t.add_argument("spec", nargs="+")
    p = sub.add_parser("port")
    p.add_argument("repo")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--out", default=None, help="output directory (default out/<repo>-loom)")
    p.add_argument("--tokenizer", default=None, help="full HF tokenizer.json (default: found from the GGUF's base model)")
    p.add_argument("--weights", default=None, help="the real GGUF: placed in pkg/parameter/ instead of the header stub")
    e = sub.add_parser("evaluate")
    e.add_argument("--slugs", default="")
    e.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    e.add_argument("--out", default="evaluate_out")
    sub.add_parser("corpus")
    a = ap.parse_args()
    if a.cmd == "triage":
        for spec in a.spec:
            triage(spec)
            print()
    elif a.cmd == "port":
        port(a)
    elif a.cmd == "evaluate":
        evaluate(a)
    else:
        print(f"{len(rr.build_corpus())} published models harvested into corpus.json")


if __name__ == "__main__":
    main()
