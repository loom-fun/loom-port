"""Learn the reviewer. Every published llm_config.json is the kit's inspect_gguf.py output plus a human/LLM review.

corpus.json holds, per published package, (arch, inspect_gguf.py output on its header, published llm_config.json).
Their differences are a dataset of review corrections; this module turns them into rules and decides, for a new
header, which rules apply and what must go to a reviewer instead:
  correction rules : (arch, key) -> value, for keys a reviewer corrected, supported by >= 2 models that all agree
  chat rules       : derived chat block -> reviewed chat block
  novelty gate     : a rule is not applied when the target has a related header key none of its supporting models had
  implication gate : header key H that >= 80% of the corpus models carrying it needed reviewed key K for -> flag K
"""
import collections
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tempfile

from kit import CORPUS, FLEET, gguf_stub, kit_dir, write_stub

SKIP = {"generator", "reference", "resolved", "tensors", "gguf", "name", "model_id", "draft", "drafter", "vision", "assistant"}
HEADER_SKIP = ("general.", "tokenizer.", "quantize.", "imatrix.")


def inspect(slug, m):
    """-> (slug, inspect_gguf.py output on the package's header stubs or None, published llm_config.json)."""
    work = tempfile.mkdtemp(prefix="insp-")
    try:
        for name, f in m["files"].items():
            write_stub(gguf_stub.load(os.path.join(FLEET, f["dump"])), os.path.join(work, name))
        kit = kit_dir(m.get("kit"), work)
        pcfg = json.load(open(os.path.join(FLEET, slug, "llm_config.json"), encoding="utf-8"))
        p = subprocess.run([sys.executable, os.path.join(kit, "inspect_gguf.py"), os.path.basename(pcfg["gguf"]), "fresh.json"],
                           cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if p.returncode:
            return slug, None, pcfg
        return slug, json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8")), pcfg
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build_corpus():
    """Re-harvest corpus.json from the fleet's header dumps (the kit's inspect_gguf.py on every published model)."""
    m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    rows = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for slug, fresh, pcfg in ex.map(lambda s: inspect(s, m[s]), sorted(m)):
            rows[slug] = (pcfg.get("arch"), fresh, pcfg)
    json.dump(rows, open(CORPUS, "w", encoding="utf-8"))
    return rows


def load_corpus():
    return {s: tuple(v) for s, v in json.load(open(CORPUS, encoding="utf-8")).items()}


def corrections(fresh, pcfg):
    out = {}
    for k in set(pcfg) - SKIP:
        if k == "chat":
            continue
        if fresh is None or fresh.get(k) != pcfg[k]:
            out[k] = {"inspect": None if fresh is None else fresh.get(k), "reviewed": pcfg[k]}
    return out


def keys_of_header(d):
    """The GGUF metadata keys of a header dump, arch prefix stripped (what the header says the model needs)."""
    return frozenset(e["key"].split(".", 1)[1] if "." in e["key"] else e["key"] for e in d["kv"]
                     if not e["key"].startswith(HEADER_SKIP) and ".imatrix." not in e["key"])


_HK = {}


def header_keys(slug):
    if slug not in _HK:
        m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"][slug]
        _HK[slug] = keys_of_header(gguf_stub.load(os.path.join(FLEET, sorted(m["files"].items())[0][1]["dump"])))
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


def review(fresh, rows, hkeys, exclude=None):
    """The full no-LLM review of one model: -> (cfg, flags, applied rule keys)."""
    rules = learn(rows, exclude=exclude)
    cfg, flags = apply_rules(fresh, rules, hkeys, implied(rows, exclude=exclude), learn_chat(rows, exclude=exclude))
    applied = sorted(k for (a, k), _ in rules.items() if a == fresh.get("arch") and k not in {f for f, _ in flags})
    return cfg, flags, applied
