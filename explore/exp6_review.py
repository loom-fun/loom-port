"""Experiment 6: learn the reviewer. Every published llm_config.json is inspect_gguf.py's output plus a human/LLM review.

For each package: run inspect_gguf.py on the header stub (CPU, seconds) and diff it with the published config. The diffs
are a dataset of review corrections. A correction generalizes when the same (arch, key) gets the same value in every
published model of that arch, or the value is a pure function of the GGUF (same inspect value -> same reviewed value).

Leave-one-out: predict each model's reviewed keys from the OTHER models' corrections, then rebuild with exp4 --modes learned.

  python exp6_review.py            writes review_rules.json + exp6.json
"""
import collections
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.path.join(HERE, "..", "loom-skills")
FLEET = os.path.join(SK, "fleet")
sys.path.insert(0, FLEET)
import gguf_stub  # noqa: E402
from exp4_generator import kit_dir  # noqa: E402
from stub import write_stub_sparse  # noqa: E402

SKIP = {"generator", "reference", "resolved", "tensors", "gguf", "name", "model_id", "draft", "drafter", "vision", "assistant"}


def inspect(slug, m):
    work = tempfile.mkdtemp(prefix="insp-")
    try:
        for name, f in m["files"].items():
            write_stub_sparse(gguf_stub.load(os.path.join(FLEET, f["dump"])), os.path.join(work, name))
        kit = kit_dir(m.get("kit"), work)
        pcfg = json.load(open(os.path.join(FLEET, slug, "llm_config.json"), encoding="utf-8"))
        p = subprocess.run([sys.executable, os.path.join(kit, "inspect_gguf.py"), os.path.basename(pcfg["gguf"]), "fresh.json"],
                           cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            return slug, None, pcfg
        return slug, json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8")), pcfg
    finally:
        shutil.rmtree(work, ignore_errors=True)


def corrections(fresh, pcfg):
    out = {}
    for k in set(pcfg) - SKIP:
        if k == "chat":
            continue
        if fresh is None or fresh.get(k) != pcfg[k]:
            out[k] = {"inspect": None if fresh is None else fresh.get(k), "reviewed": pcfg[k]}
    return out


_HK = {}


def header_keys(slug):
    """The GGUF metadata keys of a package's main file, arch prefix stripped (what the header says the model needs)."""
    if slug not in _HK:
        m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"][slug]
        f = os.path.join(FLEET, sorted(m["files"].items())[0][1]["dump"])
        _HK[slug] = frozenset(e["key"].split(".", 1)[1] if "." in e["key"] else e["key"]
                              for e in gguf_stub.load(f)["kv"]
                              if not e["key"].startswith(("general.", "tokenizer.", "quantize.", "imatrix."))
                              and ".imatrix." not in e["key"])
    return _HK[slug]


def related(cfg_key, header_key):
    """Header key groups a config key is about: mrope <- rope.*, sliding_window <- attention.sliding_window, ..."""
    toks = header_key.replace("_", ".").split(".")
    return any(len(t) > 2 and t in cfg_key for t in toks)


def learn(rows, exclude=None, min_support=2):
    """(arch, key) -> (reviewed value, support, header keys seen), for keys a reviewer corrected in some model of the arch
    and at least min_support models agree on (keys inspect already gets right are never overridden)."""
    by, corrected = collections.defaultdict(list), set()
    for slug, (arch, fresh, pcfg) in rows.items():
        if slug == exclude or fresh is None:
            continue
        for k in set(pcfg) - SKIP - {"chat"}:
            by[(arch, k)].append((json.dumps(pcfg[k], sort_keys=True), slug))
            if fresh.get(k) != pcfg[k]:
                corrected.add((arch, k))
    rules = {}
    for ak, vals in by.items():
        if ak in corrected and len({v for v, _ in vals}) == 1 and len(vals) >= min_support:
            rules[ak] = (json.loads(vals[0][0]), len(vals), frozenset().union(*(header_keys(s) for _, s in vals)))
    return rules


def implied(rows, exclude=None, min_support=2):
    """header key -> reviewed keys that every corpus model carrying the header key needed (and inspect did not emit)."""
    need = {}
    for slug, (arch, fresh, pcfg) in rows.items():
        if slug == exclude or fresh is None:
            continue
        fixed = {k for k in set(pcfg) - SKIP - {"chat"} if fresh.get(k) != pcfg[k] and fresh.get(k) is None}
        for h in header_keys(slug):
            need.setdefault(h, []).append(fixed)
    out = {}
    for h, fs in need.items():
        c = collections.Counter(k for f in fs for k in f)
        ks = {k for k, n in c.items() if n >= min_support and n >= 0.8 * len(fs)}
        if ks:
            out[h] = ks
    return out


def learn_chat(rows, exclude=None):
    """derived chat block (json) -> reviewed chat blocks of the corpus models whose template derived to it."""
    out = collections.defaultdict(set)
    for slug, (arch, fresh, pcfg) in rows.items():
        if slug != exclude and fresh is not None and fresh.get("chat") and pcfg.get("chat"):
            out[json.dumps(fresh["chat"], sort_keys=True)].add(json.dumps(pcfg["chat"], sort_keys=True))
    return out


def apply_chat(cfg, chat_rules):
    """-> flag or None. Same derived block as reviewed models: take their review; reviewers disagreed: flag."""
    rv = chat_rules.get(json.dumps(cfg.get("chat"), sort_keys=True))
    if rv and len(rv) == 1:
        cfg["chat"] = json.loads(next(iter(rv)))
    elif rv:
        return ("chat", [f"{len(rv)} different reviews of this derived block"])
    return None


def apply_rules(fresh, rules, hkeys=None, imp=None, chat_rules=None):
    """-> (cfg, flags). A rule whose supporting models never saw one of the target's header keys is not applied: the
    target has something the corpus's reviewers never handled, so that key goes to review instead."""
    cfg, flags = dict(fresh), []
    for (a, k), (v, _, seen) in rules.items():
        if a != fresh.get("arch"):
            continue
        new = sorted(h for h in hkeys - seen if related(k, h)) if hkeys is not None else []
        if new:
            flags.append((k, new))
        else:
            cfg[k] = v
    for h, ks in (imp or {}).items():
        if hkeys is not None and h in hkeys:
            flags += [(k, [h]) for k in sorted(ks) if cfg.get(k) is None and k not in {f for f, _ in flags}]
    if chat_rules is not None:
        f = apply_chat(cfg, chat_rules)
        if f:
            flags.append(f)
    return cfg, flags


def main():
    m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    cache = os.path.join(HERE, "exp6_inspect.json")
    if os.path.exists(cache):
        rows = {s: tuple(v) for s, v in json.load(open(cache, encoding="utf-8")).items()}
    else:
        rows = {}
        with cf.ThreadPoolExecutor(8) as ex:
            for slug, fresh, pcfg in ex.map(lambda s: inspect(s, m[s]), sorted(m)):
                rows[slug] = (pcfg.get("arch"), fresh, pcfg)
        json.dump(rows, open(cache, "w", encoding="utf-8"))
    keyfix = collections.Counter()
    per = {}
    for slug, (arch, fresh, pcfg) in rows.items():
        c = corrections(fresh, pcfg)
        per[slug] = c
        keyfix.update(c.keys())
    print("keys the review changed (models):", ", ".join(f"{k}={n}" for k, n in keyfix.most_common(25)))
    # leave-one-out: how many of a model's corrections are predicted by the other models' arch rules
    tot = collections.Counter()
    learned, verdict = {}, {}
    for slug, (arch, fresh, pcfg) in rows.items():
        rules = learn(rows, exclude=slug)
        pred = {k: v for (a, k), (v, n, _) in rules.items() if a == arch}
        c = per[slug]
        ok = [k for k in c if k in pred and pred[k] == pcfg[k]]
        wrong = [k for k in c if k in pred and pred[k] != pcfg[k]]
        tot["corr"] += len(c)
        tot["ok"] += len(ok)
        tot["wrong"] += len(wrong)
        tot["all_fixed"] += (len(ok) == len(c))
        got, flags = apply_rules(fresh, rules, header_keys(slug), implied(rows, exclude=slug), learn_chat(rows, exclude=slug))
        d = sorted(k for k in (set(pcfg) | set(got)) - SKIP if got.get(k) != pcfg.get(k))
        tot["cfg_exact"] += not d
        tot["flagged"] += bool(flags)
        tot["silent_wrong"] += bool(d) and not flags
        verdict[slug] = {"diff": d, "flags": flags}
        learned[slug] = {k: pred[k] for k in c if k in pred}
        if c and len(ok) != len(c):
            print(f"  {slug[:46]:46} {arch:10} corrections {len(c):2}: predicted {len(ok)}, wrong {wrong}, unseen {[k for k in c if k not in pred]}"[:230])
    print(f"corrections {tot['corr']}, predicted by per-arch rules {tot['ok']} ({100 * tot['ok'] / max(1, tot['corr']):.0f}%), "
          f"mispredicted {tot['wrong']}; models fully corrected: {tot['all_fixed']}/{len(rows)}; "
          f"whole config (chat included) == published: {tot['cfg_exact']}/{len(rows)}; "
          f"flagged for review: {tot['flagged']}; differs WITHOUT a flag: {tot['silent_wrong']}")
    for s, v in sorted(verdict.items()):
        if v["diff"] or v["flags"]:
            print(f"  {'FLAG ' if v['flags'] else 'MISS '} {s[:46]:46} differs {v['diff']}  flags {v['flags']}"[:220])
    json.dump({"per_model": per, "learned": learned, "verdict": verdict}, open(os.path.join(HERE, "exp6.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
