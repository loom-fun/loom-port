"""`record WORK`: add a port validated on hardware to corpus/validated.json, so coverage counts its kernels.

WORK is a `port` output (port.json, cfg.json), built with the real weights. The evidence is the two logs of that
package's hardware run, and both must pass:
  --kernel-tests LOG   run_kernel_tests.sh's output, ending "N/N passed" (numpy references from the real GGUF)
  --gates LOG          loom-benchmark gates.sh's output, with "GATES PASS level=..." (golden, agent, ... vs llama.cpp)
"""
import datetime
import json
import os
import re
import subprocess
import sys

from . import corpus, gguf_header, hf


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
    cfg = json.load(open(os.path.join(work, "cfg.json"), encoding="utf-8"))
    ev = evidence(a.kernel_tests, a.gates)
    slug = p["repo"].replace("/", "-") + "-loom"
    if slug in corpus.models():
        sys.exit(f"{slug} is published: nothing to record")
    hd = os.path.join(corpus.HEADERS, slug)
    os.makedirs(os.path.join(hd, "gguf"), exist_ok=True)
    files = {}
    for name, path in p["files"].items():
        d = gguf_header.dump(hf.url(p["repo"], path))
        rel = f"{slug}/gguf/{name}.json.gz"
        gguf_header.save(d, os.path.join(corpus.HEADERS, rel))
        files[name] = {"origin": "checkpoint", "repo": p["repo"], "path": path, "size": d["size"], "header": rel}
    json.dump(cfg, open(os.path.join(hd, "llm_config.json"), "w", encoding="utf-8"), indent=1)
    tok = json.load(open(os.path.join(work, "tokenizer_min.json"), encoding="utf-8"))
    json.dump({"added_tokens": [{"content": t["content"], "id": t["id"]} for t in tok["added_tokens"]]},
              open(os.path.join(hd, "tokenizer_min.json"), "w", encoding="utf-8"), separators=(",", ":"))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=corpus.ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and os.path.exists(os.path.join(corpus.ROOT, "COMMIT")):   # a copy of the tree without .git
        commit = open(os.path.join(corpus.ROOT, "COMMIT"), encoding="utf-8").read().strip()
    val = dict(corpus.validated())
    val[slug] = {"model_id": cfg.get("model_id") or p["model_id"], "arch": p["arch"], "overlay": p["overlay"], "build": p["build"],
                 "files": files, "validation": dict(ev, loom_next=commit, device=a.device,
                                                     date=datetime.date.today().isoformat())}
    json.dump(dict(sorted(val.items())), open(corpus.VALIDATED, "w", encoding="utf-8"), indent=1)
    print(f"recorded {slug}: {ev['kernel_tests']}, gates {ev['gates'][:60]}")
