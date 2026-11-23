"""`record WORK`: add a port validated on hardware to loom_next/support.json, so coverage counts its kernels.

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

from . import coverage, gguf_header, hf, support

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
    slug = p["repo"].replace("/", "-") + "-loom"
    d = support.load()
    if d["models"].get(slug, {}).get("source") == "loom-fun":
        sys.exit(f"{slug} is published: nothing to record")
    rev = p.get("revision", "main")
    arch, U = coverage.units(gguf_header.dump(hf.url(p["repo"], p["files"][p["main"]], rev), gguf_header.CACHE))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and os.path.exists(os.path.join(ROOT, "COMMIT")):   # a copy of the tree without .git
        commit = open(os.path.join(ROOT, "COMMIT"), encoding="utf-8").read().strip()
    support.add(d, slug, arch, U, "loom-next", dict(ev, loom_next=commit, device=a.device,
                                                    date=datetime.date.today().isoformat(), repo=p["repo"],
                                                    **({"revision": rev} if rev != "main" else {})))
    support.save(d)
    print(f"recorded {slug}: {ev['kernel_tests']}, gates {ev['gates'][:60]}")
