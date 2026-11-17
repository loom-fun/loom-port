"""Experiment 2: re-specialize donor kernels for a held-out model with no LLM (leave-one-out).

For every kernel instance x of a held-out package T (kernel.def + command.program):
  exact    : an identical block (L0) exists in another package             -> copy it
  solved   : same template (L2) elsewhere, and every number of x is predicted by formulas learned on the
             other packages' instances (holes.py)                            -> generate it from data
  unsolved : same template elsewhere, but some number is mispredicted      -> needs a human/LLM (or more data)
  family   : only the kernel family exists elsewhere (different structure)  -> needs generator/LLM work
  novel    : nothing like it                                                -> needs real porting

  python exp2_respecialize.py [--kinds all] [--show PKG]
"""
import collections
import pickle
import sys
import time

from holes import Features, Solver, instance_features
from loomir import family

IX = pickle.load(open("index.pkl", "rb"))
KINDS = {"kernel.def", "command.program"} if "--kinds" not in sys.argv else {"kernel.def", "command.program", "func.def", "template.def"}
SHOW = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None


def main():
    t0 = time.time()
    cfgs = {p: v["cfg"] for p, v in IX["pkgs"].items()}
    blocks = [b for b in IX["blocks"] if b["kind"] in KINDS]
    # one instance per (pkg, l0): the same block in two files of a package counts once
    uniq = {}
    for b in blocks:
        uniq.setdefault((b["pkg"], b["l0"]), b)
    inst = list(uniq.values())
    l0_owners = collections.defaultdict(set)
    fam_owners = collections.defaultdict(set)
    by_t = collections.defaultdict(list)
    for b in inst:
        l0_owners[b["l0"]].add(b["pkg"])
        fam_owners[(b["kind"], family(b["name"]))].add(b["pkg"])
        by_t[b["l2"]].append(b)
    verdict = {}          # (pkg, l0) -> category
    why = {}
    holes_total = collections.Counter()
    for t, xs in by_t.items():
        pkgs_in_t = {x["pkg"] for x in xs}
        need = [x for x in xs if not (l0_owners[x["l0"]] - {x["pkg"]})]
        for x in xs:
            if l0_owners[x["l0"]] - {x["pkg"]}:
                verdict[(x["pkg"], x["l0"])] = "exact"
        if not need:
            continue
        if len(pkgs_in_t) == 1:
            for x in need:
                verdict[(x["pkg"], x["l0"])] = None
            continue
        F = Features([instance_features(cfgs[x["pkg"]], x["name"]) for x in xs])
        S = Solver(F)
        nh = len(xs[0]["consts"])
        for target in {x["pkg"] for x in need}:
            others = [i for i, x in enumerate(xs) if x["pkg"] != target]
            mine = [i for i, x in enumerate(xs) if x["pkg"] == target and (x["pkg"], x["l0"]) not in verdict]
            fits = {}
            ok = {i: True for i in mine}
            bad = {i: [] for i in mine}
            for h in range(nh):
                vals = {i: xs[i]["consts"][h] for i in others}
                if len(set(vals.values())) == 1 and all(xs[i]["consts"][h] == next(iter(vals.values())) for i in mine):
                    continue          # constant everywhere, target agrees
                fit = S.fit(vals)
                for i in mine:
                    p = S.predict(fit, i, xs[i]["consts"][h])
                    if p is None or float(p) != float(xs[i]["consts"][h]):
                        ok[i] = False
                        if len(bad[i]) < 4:
                            bad[i].append((h, xs[i]["consts"][h], p, F.name(fit[0]) if fit[0] is not None else "const"))
                    else:
                        holes_total["solved_varying"] += 1
            for i in mine:
                verdict[(target, xs[i]["l0"])] = "solved" if ok[i] else "unsolved"
                if not ok[i]:
                    why[(target, xs[i]["l0"])] = bad[i]
    # classify the rest
    rows = collections.defaultdict(lambda: collections.Counter())
    lines = collections.defaultdict(lambda: collections.Counter())
    detail = collections.defaultdict(list)
    for (p, l0), b in uniq.items():
        v = verdict.get((p, l0))
        if v is None:
            v = "family" if fam_owners[(b["kind"], family(b["name"]))] - {p} else "novel"
        rows[p][v] += 1
        lines[p][v] += b["lines"]
        detail[p].append((v, b["name"], b["lines"], why.get((p, l0))))
    cats = ["exact", "solved", "unsolved", "family", "novel"]
    print(f"{'package':50} {'n':>4} " + " ".join(f"{c:>8}" for c in cats) + "   no-LLM (exact+solved)")
    tot, totl = collections.Counter(), collections.Counter()
    for p in sorted(rows):
        n = sum(rows[p].values())
        nl = sum(lines[p].values())
        tot.update(rows[p]); totl.update(lines[p])
        auto = 100 * (rows[p]["exact"] + rows[p]["solved"]) / n
        autol = 100 * (lines[p]["exact"] + lines[p]["solved"]) / nl
        print(f"{p[:50]:50} {n:4} " + " ".join(f"{100 * rows[p][c] / n:7.0f}%" for c in cats) + f"   {auto:4.0f}% of kernels, {autol:4.0f}% of lines")
    n, nl = sum(tot.values()), sum(totl.values())
    print(f"{'ALL':50} {n:4} " + " ".join(f"{100 * tot[c] / n:7.0f}%" for c in cats) +
          f"   {100 * (tot['exact'] + tot['solved']) / n:4.0f}% of kernels, {100 * (totl['exact'] + totl['solved']) / nl:4.0f}% of lines")
    print(f"varying holes predicted correctly: {holes_total['solved_varying']}; {time.time() - t0:.0f}s")
    if SHOW:
        for v, name, nlines, w in sorted(detail[SHOW]):
            if v != "exact":
                print(f"  {v:9} {name} ({nlines} lines) {w or ''}")
    pickle.dump({"verdict": dict(verdict), "why": why}, open("exp2.pkl", "wb"))


if __name__ == "__main__":
    main()
