"""Bisect ci_artifacts.json for the first main-branch wheel that opens this GPU; report whether it runs 0.1.0 packages."""
import json
import os
import shutil

import ci_sdk

rows = json.load(open(os.path.join(ci_sdk.HERE, "ci_artifacts.json")))
hi = next(i for i, r in enumerate(rows) if r["b"] == "v0.2.0")
lo = 0
seen = {}


def classify(i):
    if i not in seen:
        r = ci_sdk.probe(rows[i]["id"])
        seen[i] = r
        if r[0] == "too_old":   # keep only the wheels that matter
            shutil.rmtree(os.path.join(ci_sdk.ROOT, f"ci-{rows[i]['id']}"), ignore_errors=True)
    print(f"[{i}] {rows[i]['t']} {rows[i]['sha'][:12]} -> {seen[i]}", flush=True)
    return seen[i]


while hi - lo > 1:
    mid = (lo + hi) // 2
    if classify(mid)[0] == "too_old":
        lo = mid
    else:
        hi = mid
print(f"first wheel that opens the GPU: [{hi}] {rows[hi]} -> {classify(hi)}")
