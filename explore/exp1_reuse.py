"""Experiment 1: how much of each published model already exists elsewhere in the org (leave-one-out).

For every package T, the corpus is the other 50 packages. A block of T is covered at
  L0 raw / L1 alpha (identical modulo SSA names) / L2 shape (identical modulo numbers) / FAM (same kernel family name)
when some other package has a block with the same key. Reported per package, by block count and by IR lines,
for kernels (kernel.def + command.program) and for all code blocks.
"""
import collections
import pickle
import sys

IX = pickle.load(open("index.pkl", "rb"))
from loomir import family  # noqa: E402

CODE = {"kernel.def", "func.def", "template.def", "command.program"}
KERN = {"kernel.def", "command.program"}


def key(b, lvl):
    return b["l0"] if lvl == "L0" else b["l1"] if lvl == "L1" else b["l2"] if lvl == "L2" else (b["kind"], family(b["name"]))


def main(kinds=KERN):
    by_pkg = collections.defaultdict(list)
    for b in IX["blocks"]:
        if b["kind"] in kinds:
            by_pkg[b["pkg"]].append(b)
    levels = ["L0", "L1", "L2", "FAM"]
    owners = {lvl: collections.defaultdict(set) for lvl in levels}
    for p, bs in by_pkg.items():
        for b in bs:
            for lvl in levels:
                owners[lvl][key(b, lvl)].add(p)
    rows = []
    for p, bs in sorted(by_pkg.items()):
        # unique blocks of the package (llm.loom and gen/flash2.loom can repeat one)
        uniq = {b["l0"]: b for b in bs}.values()
        n, lines = len(uniq), sum(b["lines"] for b in uniq)
        r = {"pkg": p, "arch": IX["pkgs"][p]["cfg"].get("arch"), "n": n, "lines": lines}
        for lvl in levels:
            cov = [b for b in uniq if owners[lvl][key(b, lvl)] - {p}]
            r[lvl] = 100 * len(cov) / n
            r[lvl + "_lines"] = 100 * sum(b["lines"] for b in cov) / lines
        rows.append(r)
    print(f"{'package':52} {'arch':10} {'blocks':>6} {'L0':>5} {'L1':>5} {'L2':>5} {'FAM':>5}   (% of blocks; lines in [])")
    for r in rows:
        print(f"{r['pkg'][:52]:52} {str(r['arch'])[:10]:10} {r['n']:6} " + " ".join(
            f"{r[l]:5.0f}" for l in levels) + "   [" + " ".join(f"{r[l + '_lines']:3.0f}" for l in levels) + "]")
    import statistics as st
    print("median            " + " ".join(f"{l}={st.median(r[l] for r in rows):.0f}%" for l in levels))
    print("median by lines   " + " ".join(f"{l}={st.median(r[l + '_lines'] for r in rows):.0f}%" for l in levels))
    # corpus-level dedup
    allb = [b for bs in by_pkg.values() for b in bs]
    for lvl in levels:
        print(f"distinct {lvl}: {len({key(b, lvl) for b in allb}):6} of {len(allb)} block instances")
    return rows


if __name__ == "__main__":
    main(CODE if "--all" in sys.argv else KERN)
