"""`record WORK`: add a port validated on hardware to the validated models (loom_next/support.json), so coverage counts its
kernels and `evaluate` rebuilds it.

WORK is a `port` output (port.json, the header stubs, pkg/), built with the real weights. The evidence is the two logs of
that package's hardware run, and both must pass:
  --kernel-tests LOG   run_kernel_tests.sh's output, ending "N/N passed" (numpy references from the real GGUF)
  --gates LOG          loom-benchmark gates.sh's output, with "GATES PASS level=..." (golden, agent, ... vs llama.cpp)
The model's test payload goes to corpus/headers/<slug>/: its header dumps (read from WORK's stubs), the package's
llm_config.json, tokenizer_min.json (the added tokens, all the generator reads) and expected.json.gz.
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

from . import corpus, coverage, gguf_header, support

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def evidence(kernel_log, gates_log):
    k = open(kernel_log, encoding="utf-8", errors="replace").read()
    m = re.findall(r"(\d+)/(\d+) passed", k)
    if not m or m[-1][0] != m[-1][1] or m[-1][1] == "0":
        sys.exit(f"{kernel_log}: the kernel tests did not all pass ({'/'.join(m[-1]) if m else 'no result'})")
    g = open(gates_log, encoding="utf-8", errors="replace").read()
    gm = re.search(r"^GATES (PASS|FAIL) level=(\w+).*?(\{.*\})", g, re.M)
    if not gm or gm.group(1) != "PASS":
        sys.exit(f"{gates_log}: the gates did not pass ({gm.group(0)[:200] if gm else 'no GATES line'})")
    return {"kernel_tests": f"{m[-1][0]}/{m[-1][1]} passed", "gates": f"PASS level={gm.group(2)} {gm.group(3)}"}


def record(a):
    work = os.path.abspath(a.work)
    p = json.load(open(os.path.join(work, "port.json"), encoding="utf-8"))
    ev = evidence(a.kernel_tests, a.gates)
    slug = a.slug or p["repo"].replace("/", "-") + "-loom"
    d = support.load()
    if d["models"].get(slug, {}).get("source") == "loom-fun":
        sys.exit(f"{slug} is published: nothing to record")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and os.path.exists(os.path.join(ROOT, "COMMIT")):   # a copy of the tree without .git
        commit = open(os.path.join(ROOT, "COMMIT"), encoding="utf-8").read().strip()

    pkg, dst = os.path.join(work, "pkg"), os.path.join(corpus.HEADERS, slug)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.join(dst, "gguf"))
    rev = p.get("revision", "main")
    files = {}
    for name, path in p["files"].items():
        dump = gguf_header.dump(os.path.join(work, name), corpus.BLOBS)
        gguf_header.save(dump, os.path.join(dst, "gguf", name + ".json.gz"))
        files[name] = {"origin": "checkpoint", "repo": p["repo"], "path": path, "size": dump["size"],
                       "header": f"{slug}/gguf/{name}.json.gz", **({"revision": rev} if rev != "main" else {})}
    for df in p.get("drafter_files", []):
        name = os.path.basename(df["file"])
        dump = gguf_header.dump(os.path.join(work, name), corpus.BLOBS)
        gguf_header.save(dump, os.path.join(dst, "gguf", name + ".json.gz"))
        files[name] = {"origin": "drafter", "repo": df["repo"], "path": df["file"], "size": dump["size"],
                       "header": f"{slug}/gguf/{name}.json.gz", **({"revision": df["revision"]} if "revision" in df else {})}
    shutil.copy(os.path.join(pkg, "llm_config.json"), dst)
    added = json.load(open(os.path.join(work, "tokenizer_min.json"), encoding="utf-8")).get("added_tokens", [])
    json.dump({"added_tokens": [{"content": t["content"], "id": t["id"]} for t in added]},
              open(os.path.join(dst, "tokenizer_min.json"), "w"), separators=(",", ":"))
    corpus.save_expected(slug, pkg)
    presets = json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8"))["presets"]
    build = {k: p["build"][k] for k in ("context", "pool") if k in p["build"]}
    build["prefill"] = (next(iter(presets.values())).get("execution") or {}).get("prefill_capacity")

    arch, U = coverage.units(gguf_header.load(os.path.join(dst, "gguf", p["main"] + ".json.gz")))
    support.add(d, slug, {"source": "loom-next", "arch": arch, "model_id": p["model_id"], "overlay": p.get("kit"),
                          "build": build, "files": files,
                          "evidence": dict(ev, loom_next=commit, device=a.device, date=datetime.date.today().isoformat(),
                                           repo=p["repo"], **({"revision": rev} if rev != "main" else {}))}, U)
    support.save(d)
    print(f"recorded {slug}: {ev['kernel_tests']}, gates {ev['gates'][:60]}; test payload in {dst}")
