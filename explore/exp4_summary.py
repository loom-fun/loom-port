"""Summarize exp4_out/results.json: per model, which config source reproduces the published programs."""
import collections
import json

r = json.load(open("exp4_out/results.json"))
modes = ["own", "inspect", "sibling"]
tot = collections.Counter()
print(f"{'package':50} " + " ".join(f"{m:>8}" for m in modes) + "  sibling ref | reviewed keys the sibling got wrong")
for s in sorted(r):
    row = []
    for m in modes:
        x = r[s].get(m, {})
        if "error" in x:
            row.append("ERR".rjust(8))
            continue
        row.append(("IDENT" if x["identical"] else f"{100 * x['lines_hit'] / max(1, x['lines']):.0f}%").rjust(8))
        tot[m, "ident"] += x["identical"]
        tot[m, "lines"] += x["lines_hit"]
        tot[m, "all"] += x["lines"]
        tot[m, "k"] += x["hit"]
        tot[m, "kall"] += x["want"]
    sib = r[s].get("sibling", {})
    keys = [k for k in sib.get("diff_keys", []) if k not in ("chat", "reference", "name", "gguf")]
    print(f"{s[:50]:50} " + " ".join(row) + f"  {sib.get('ref')} | {','.join(keys)}"[:220])
for m in modes:
    print(f"{m:8} identical {tot[m, 'ident']:2} of {len(r)}   kernels {100 * tot[m, 'k'] / tot[m, 'kall']:.0f}%   lines {100 * tot[m, 'lines'] / tot[m, 'all']:.0f}%")
for s in r:
    for m, v in r[s].items():
        if "error" in v:
            print("ERR", m, s, v["error"][:160])
