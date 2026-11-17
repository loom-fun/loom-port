"""Summarize an exp4_generator.py results.json: per model, which config source reproduces the published programs.

  python exp4_summary.py [RESULTS=exp4_out/results.json]

With both "own" (the control) and another mode in the file, a model also counts as reproduced when the control
itself differs from the published package (kit drift since publication) and that mode's build matches the
control's on every recorded statistic (kernels built, kernels and lines matched, kernels missing).
"""
import collections
import json
import sys

r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "exp4_out/results.json"))
modes = [m for m in ("own", "inspect", "sibling", "learned") if any(m in v for v in r.values())]
tot = collections.Counter()


def same_as_control(v, m):
    own, x = v.get("own", {}), v.get(m, {})
    if m == "own" or "error" in own or "error" in x:
        return False
    stats = lambda d: (d["got"], d["hit"], d["lines_hit"], d["lines"], sorted(d["missing"]))  # noqa: E731
    return x["identical"] or (not own["identical"] and stats(x) == stats(own))


print(f"{'package':50} " + " ".join(f"{m:>8}" for m in modes) + "  sibling ref | reviewed keys the sibling got wrong")
for s in sorted(r):
    row = []
    for m in modes:
        x = r[s].get(m, {})
        if not x:
            row.append("-".rjust(8))
            continue
        if "error" in x:
            row.append("ERR".rjust(8))
            continue
        ctl = same_as_control(r[s], m)
        row.append(("IDENT" if x["identical"] else "=CTL" if ctl else f"{100 * x['lines_hit'] / max(1, x['lines']):.0f}%").rjust(8))
        tot[m, "ident"] += x["identical"]
        tot[m, "ctl"] += ctl
        tot[m, "lines"] += x["lines_hit"]
        tot[m, "all"] += x["lines"]
        tot[m, "k"] += x["hit"]
        tot[m, "kall"] += x["want"]
    sib = r[s].get("sibling", {})
    keys = [k for k in sib.get("diff_keys", []) if k not in ("chat", "reference", "name", "gguf")]
    print(f"{s[:50]:50} " + " ".join(row) + f"  {sib.get('ref')} | {','.join(keys)}"[:220])
for m in modes:
    ctl = f"   reproduces the control {tot[m, 'ctl']:2} of {len(r)}" if "own" in modes and m != "own" else ""
    print(f"{m:8} identical {tot[m, 'ident']:2} of {len(r)}{ctl}   kernels {100 * tot[m, 'k'] / max(1, tot[m, 'kall']):.0f}%"
          f"   lines {100 * tot[m, 'lines'] / max(1, tot[m, 'all']):.0f}%")
for s in r:
    for m, v in r[s].items():
        if "error" in v:
            print("ERR", m, s, v["error"][:160])
