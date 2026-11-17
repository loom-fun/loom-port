"""Harvest every published loom-fun package (hub/<slug>, weights-free mirror) into a block index.

  python build_index.py [HUB_DIR] [-o index.pkl]

Per block: package, file, kind, name, target, line count, L0/L1/L2 hashes, constants, callees.
Per package: llm_config.json, model.json, info.json (gates, perf) when present.
"""
import json
import os
import pickle
import sys
import time

from loomir import parse

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.path.join(HERE, "..", "hub")
OUT = sys.argv[sys.argv.index("-o") + 1] if "-o" in sys.argv else os.path.join(HERE, "index.pkl")


def jload(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def main():
    t0 = time.time()
    pkgs, blocks = {}, []
    for slug in sorted(os.listdir(HUB)):
        d = os.path.join(HUB, slug)
        if not os.path.isdir(d):
            continue
        cfg = jload(os.path.join(d, "llm_config.json")) or {}
        info = jload(os.path.join(d, "info.json")) or {}
        pkgs[slug] = {"cfg": cfg, "model": jload(os.path.join(d, "model.json")), "info": info,
                      "files": []}
        for root, _, files in os.walk(d):
            for f in files:
                if not f.endswith(".loom") or ".cache" in root:
                    continue
                p = os.path.join(root, f)
                rel = os.path.relpath(p, d).replace("\\", "/")
                pkgs[slug]["files"].append(rel)
                for b in parse(open(p, encoding="utf-8", errors="replace").read(), rel):
                    blocks.append({"pkg": slug, "file": rel, "kind": b.kind, "name": b.name, "target": b.target,
                                   "lines": b.lines, "l0": b.l0, "l1": b.l1, "l2": b.l2, "consts": b.consts,
                                   "callees": b.callees})
    pickle.dump({"pkgs": pkgs, "blocks": blocks}, open(OUT, "wb"))
    print(f"{len(pkgs)} packages, {len(blocks)} blocks, {sum(b['lines'] for b in blocks):,} lines in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
