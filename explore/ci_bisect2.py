"""Bisect for the first wheel that opens this GPU, using the 3B package's model.json without pool_capacity (the programs
unchanged), and report whether that wheel still accepts the 0.1.0-format programs."""
import json
import os
import shutil

import ci_sdk

rows = json.load(open(os.path.join(ci_sdk.HERE, "ci_artifacts.json")))
probe = os.path.join(ci_sdk.HERE, "new_out", "bartowski-Qwen2.5-3B-Instruct-GGUF-loom", "pkg", "model_020probe.json")
lo, hi = 36, next(i for i, r in enumerate(rows) if r["b"] == "v0.2.0")
seen = {}


def classify(i):
    if i not in seen:
        d = ci_sdk.install(rows[i]["id"])
        seen[i] = ci_sdk.serve(d, probe, 8190)
        if seen[i][0] == "too_old":
            shutil.rmtree(d, ignore_errors=True)
    print(f"[{i}] {rows[i]['t']} {rows[i]['sha'][:12]} -> {seen[i][0]} {seen[i][1][:160]}", flush=True)
    return seen[i][0]


while hi - lo > 1:
    mid = (lo + hi) // 2
    if classify(mid) == "too_old":
        lo = mid
    else:
        hi = mid
classify(hi)
print(f"first wheel that opens the GPU: [{hi}] {rows[hi]['id']} {rows[hi]['t']} {rows[hi]['sha']}")
