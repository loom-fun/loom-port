"""`regress`: port a list of models and compare the packages with an earlier run, file by file.

  python -m loom_next regress run MODELS.json --out DIR [--jobs N]   port every model of MODELS.json into DIR/runs/,
                                                                      write DIR/results.json (status and hashes per model)
  python -m loom_next regress compare BASE_DIR NEW_DIR               which models changed status or package files

MODELS.json: {"quant": "Q4_K_M", "models": [{"rank", "repo"}, ...]} (tests/models300.json: the 300 loom-draft models).
A package's hash covers every file under pkg/ and the port's cfg.json, with what names the build (the work dir's path,
llm_config.json "generator": the commit and checkout state) left out, so two runs of the same generator compare equal.
The parameter stubs are compared by size (their bytes are the GGUF header, which the run did not change).
"""
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _text(path, work):
    with open(path, "rb") as f:
        data = f.read()
    for w in {work, work.replace("\\", "/"), json.dumps(work)[1:-1]}:
        data = data.replace(w.encode(), b"<WORK>")
    return data


def package_hashes(work):
    """{relative path: sha256} of a port's package and cfg.json, normalized as the module doc says."""
    pkg, files = os.path.join(work, "pkg"), {}
    for root, _, fs in os.walk(pkg):
        for f in fs:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, pkg).replace(os.sep, "/")
            if rel.startswith("parameter/"):
                files[rel] = f"size:{os.path.getsize(p)}"
                continue
            data = _text(p, work)
            if rel == "llm_config.json":
                cfg = json.loads(data)
                cfg.pop("generator", None)
                data = json.dumps(cfg, sort_keys=True).encode()
            files[rel] = hashlib.sha256(data).hexdigest()
    cfg = os.path.join(work, "cfg.json")
    if os.path.exists(cfg):
        files["../cfg.json"] = hashlib.sha256(_text(cfg, work)).hexdigest()
    return files


def one(m, quant, out, timeout):
    name = f"{m['rank']:03d}-{m['repo'].replace('/', '-')}"
    work, log = os.path.join(out, "runs", name), os.path.join(out, "logs", name + ".log")
    cmd = [sys.executable, "-m", "loom_next", "port", m["repo"], "--quant", quant, "--out", work]
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        try:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                                env=dict(os.environ, PYTHONUTF8="1")).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    text = open(log, encoding="utf-8", errors="replace").read()
    ok = rc == 0 and os.path.isdir(os.path.join(work, "pkg"))
    files = package_hashes(work) if ok else {}
    shutil.rmtree(os.path.join(work, "kit"), ignore_errors=True)
    for f in os.listdir(work) if os.path.isdir(work) else []:
        if f.endswith(".gguf"):
            os.remove(os.path.join(work, f))
    status = "ok" if ok else ("needs_llm" if "needs an LLM" in text else ("timeout" if rc == "timeout" else "failed"))
    tail = [ln for ln in text.strip().splitlines() if ln.strip()][-1:] or [""]
    return {"rank": m["rank"], "repo": m["repo"], "status": status, "seconds": round(time.time() - t0, 1),
            "last_line": tail[0][:300], "files": files}


def run(a):
    spec = json.load(open(a.models, encoding="utf-8"))
    models = spec["models"]
    if a.ranks:
        keep = {int(r) for r in a.ranks.split(",")}
        models = [m for m in models if m["rank"] in keep]
    out = os.path.abspath(a.out)
    shutil.rmtree(out, ignore_errors=True)
    for d in ("runs", "logs"):
        os.makedirs(os.path.join(out, d))
    results, t0 = {}, time.time()
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, m, spec.get("quant", "Q4_K_M"), out, a.timeout) for m in models]
        for i, fu in enumerate(cf.as_completed(futs), 1):
            r = fu.result()
            results[str(r["rank"])] = r
            print(f"[{i}/{len(models)}] {time.time() - t0:6.0f}s {r['status']:9} {r['seconds']:6.1f}s #{r['rank']} {r['repo']}"
                  + ("" if r["status"] == "ok" else f"  {r['last_line'][:140]}"), flush=True)
    counts = {}
    for r in results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    secs = sorted(r["seconds"] for r in results.values())
    summary = {"models": len(models), "counts": counts, "wall_seconds": round(time.time() - t0, 1), "jobs": a.jobs,
               "median_seconds": secs[len(secs) // 2] if secs else None}
    json.dump({"summary": summary, "results": results}, open(os.path.join(out, "results.json"), "w"), indent=0)
    print(json.dumps(summary))


def compare(a):
    base = json.load(open(os.path.join(a.base, "results.json")))["results"]
    new = json.load(open(os.path.join(a.new, "results.json")))["results"]
    same, changed = 0, []
    for k in sorted(set(base) | set(new), key=int):
        b, n = base.get(k), new.get(k)
        if not b or not n:
            changed.append(f"#{k}: only in {'new' if n else 'base'}")
        elif b["status"] != n["status"]:
            changed.append(f"#{k} {b['repo']}: {b['status']} -> {n['status']}  {n['last_line'][:120]}")
        else:
            diff = sorted(f for f in set(b["files"]) | set(n["files"]) if b["files"].get(f) != n["files"].get(f))
            if diff:
                changed.append(f"#{k} {b['repo']}: {len(diff)} files differ: {diff[:8]}")
            else:
                same += 1
    for c in changed:
        print(c)
    print(f"identical: {same}/{len(set(base) | set(new))}; changed: {len(changed)}")
    return 1 if changed else 0


QUARK = {"repo": "amd/Qwen3.8-27B-Quark-AWQ-MXFP4", "revision": "93245f7c00f1a8964b66a97c6e02e2fd09080be4",
         "slug": "amd-Qwen3.8-27B-Quark-AWQ-MXFP4-loom", "model_id": "qwen3.8-27b-mxfp4", "draft": ["--draft", "mtp", "--draft-depth", "3"]}


def quark(a):
    """The published safetensors package (hub/<slug>): inspect_safetensors.py on the checkpoint's headers, build.py with its slug
    (its choices: MXFP4 fp8 GEMMs, the gfx12 key-split flash twin, the gated delta-net fold, the pieced heads) -> identical kernels?"""
    from huggingface_hub import hf_hub_download
    from . import loom_ir, workspace
    from .corpus import HUB
    q = QUARK
    work = os.path.abspath(a.out)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    kit = workspace.make(work)
    rc, o = workspace.sh([sys.executable, os.path.join(kit, "inspect_safetensors.py"), q["repo"], "cfg.json", "--revision",
                          q["revision"]], work)
    if rc:
        sys.exit("inspect_safetensors.py failed: " + o.strip()[-400:])
    shutil.copy(hf_hub_download(q["repo"], "tokenizer.json", revision=q["revision"]), os.path.join(work, "tokenizer.json"))
    rc, o = workspace.sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg", "--tokenizer", "tokenizer.json",
                          "--slug", q["slug"], "--model-id", q["model_id"]] + q["draft"], work, workspace.env())
    if rc:
        sys.exit("build.py failed: " + o.strip()[-600:])
    got, want = loom_ir.l0set(os.path.join(work, "pkg", "program")), loom_ir.l0set(os.path.join(HUB, q["slug"], "program"))
    missing = sorted({want[h][0] for h in set(want) - set(got)})
    print(f"{q['slug']}: {len(set(got) & set(want))}/{len(want)} published kernels and programs, {len(set(got) - set(want))} not published"
          + (f"; missing {missing[:10]}" if missing else ""))
    return 0 if set(got) == set(want) else 1


def main(a):
    if a.regress_cmd == "run":
        run(a)
    elif a.regress_cmd == "quark":
        sys.exit(quark(a))
    else:
        sys.exit(compare(a))
