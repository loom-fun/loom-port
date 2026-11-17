"""Experiment 3: "N % of kernels already available" from a GGUF header alone (no generation, no LLM, seconds).

A model is decomposed into requirement units read straight from the GGUF header:
  mv:FMT:K:N        a 2-D weight (matvec/GEMM)        exact -> (FMT,K) seen -> FMT seen -> new
  moe:FMT:K:N:E     a 3-D expert weight               same tiers
  role:NAME         a tensor role (blk.N. stripped): every role is an op the program must implement
  meta:KEY[=VAL]    a structural metadata key of the architecture (sliding window, softcap, ssm.*, gating func ...)
  arch:ARCH         the architecture string itself
Each unit is scored against the units of every published (ported) model. Tiers:
  have   : the exact unit exists in a published model                  -> its kernel can be copied
  regen  : the op exists with other numbers (same role / FMT,K)         -> the kit re-specializes it, no LLM
  new    : never seen                                                   -> real porting work (LLM)

  python exp3_signatures.py                       leave-one-out over the fleet, + correlation with exp1
  python exp3_signatures.py ORG/REPO[:FILE] ...   a GGUF that is not ported (header read by HTTP range requests)
"""
import base64
import collections
import gzip
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLEET = os.path.join(HERE, "..", "loom-skills", "fleet")
sys.path.insert(0, FLEET)
import gguf_stub  # noqa: E402

GGML = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1", 10: "q2_k", 11: "q3_k",
        12: "q4_k", 13: "q5_k", 14: "q6_k", 15: "q8_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s",
        20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64",
        29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4"}
SCAL = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# metadata keys that are sizes, not structure (their values are covered by the mv/moe shapes)
SIZEY = re.compile(r"(block_count|context_length|embedding_length|feed_forward_length|head_count(_kv)?|key_length|"
                   r"value_length|vocab_size|expert_feed_forward_length|expert_shared_feed_forward_length|"
                   r"layer_norm_rms_epsilon|layer_norm_epsilon|rope\.freq_base|rope\.dimension_count|freq_base_swa|"
                   r"original_context_length|nextn_predict_layers)$")


def kv_value(e):
    t = e["type"]
    if "blob" in e:
        return None
    raw = base64.b64decode(e["raw"])
    if t in SCAL:
        return struct.unpack(SCAL[t], raw[:struct.calcsize(SCAL[t])])[0]
    if t == 8:
        n = struct.unpack("<Q", raw[:8])[0]
        return raw[8:8 + n].decode("utf-8", "replace")
    if t == 9:
        et, n = struct.unpack("<IQ", raw[:12])
        if et in SCAL:
            sz = struct.calcsize(SCAL[et])
            return [struct.unpack(SCAL[et], raw[12 + i * sz:12 + (i + 1) * sz])[0] for i in range(min(n, 4096))]
        return None
    return None


def load(src):
    if src.endswith(".json.gz"):
        return gguf_stub.load(src)
    return gguf_stub.dump(src)


def units(d):
    kv = {e["key"]: e for e in d["kv"]}
    arch = kv_value(kv["general.architecture"])
    U = collections.Counter()
    U[f"arch:{arch}"] += 1
    for k, e in kv.items():
        if not k.startswith(arch + "."):
            continue
        sub = k[len(arch) + 1:]
        if SIZEY.search(sub):
            continue
        v = kv_value(e)
        if isinstance(v, (str, bool)):
            U[f"meta:{sub}={v}"] += 1
        elif isinstance(v, list):
            # per-layer patterns (head_count_kv per layer, swa pattern): structure is "has a per-layer pattern"
            U[f"meta:{sub}[]"] += 1
        else:
            U[f"meta:{sub}"] += 1
    for name, shape, typ, _ in d["tensors"]:
        role = re.sub(r"^blk\.\d+\.", "blk.", name)
        fmt = GGML.get(typ, f"t{typ}")
        U[f"role:{role}"] += 1
        if len(shape) == 2 and min(shape) > 1:
            U[f"mv:{fmt}:{shape[0]}:{shape[1]}"] += 1
        elif len(shape) == 3:
            U[f"moe:{fmt}:{shape[0]}:{shape[1]}:{shape[2]}"] += 1
    return arch, U


def relax(u):
    """The op behind a unit, numbers dropped: what the generator re-specializes."""
    k = u.split(":")
    if k[0] == "mv":
        return [f"mvK:{k[1]}:{k[2]}", f"fmt:{k[1]}"]
    if k[0] == "moe":
        return [f"moeK:{k[1]}:{k[2]}", f"moefmt:{k[1]}"]
    if k[0] == "meta" and "=" in u:
        return ["metakey:" + u.split("=")[0][5:]]
    return []


def closure(U):
    s = set(U)
    for u in U:
        s.update(relax(u))
    return s


def score(U, corpus):
    """corpus: list of unit sets (closures) of ported models."""
    have, regen, new = [], [], []
    pool = set().union(*corpus) if corpus else set()
    for u, n in U.items():
        if u in pool:
            have.append((u, n))
        elif any(r in pool for r in relax(u)):
            regen.append((u, n))
        else:
            new.append((u, n))
    # weight: every tensor role/shape counts once per distinct unit (not per layer), arch + meta count once
    t = len(U)
    return {"have": len(have) / t, "regen": len(regen) / t, "new": len(new) / t, "new_units": [u for u, _ in new],
            "regen_units": [u for u, _ in regen]}


def fleet():
    m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    out = {}
    for slug, e in m.items():
        main = [f for f in e["files"].values() if "mmproj" not in f["path"].lower() and f.get("origin") == "checkpoint"]
        if not main:
            continue
        out[slug] = units(load(os.path.join(FLEET, main[0]["dump"])))
    return out


def banner(name, arch, s, same_arch):
    pct = 100 * s["have"]
    print(f"{name}: {arch} - {pct:.0f}% of the model's kernels already published, {100 * s['regen']:.0f}% re-specializable "
          f"by the kit, {100 * s['new']:.0f}% new" + ("" if same_arch else "  (architecture never ported)"))
    if s["new_units"]:
        print("   new: " + ", ".join(s["new_units"][:14]) + (" ..." if len(s["new_units"]) > 14 else ""))


def main(argv):
    F = fleet()
    if argv:
        corpus = [closure(U) for _, U in F.values()]
        archs = {a for a, _ in F.values()}
        from huggingface_hub import HfApi
        for spec in argv:
            repo, _, fn = spec.partition(":")
            try:
                if not fn:
                    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf") and "mmproj" not in f.lower()]
                    fn = next((f for f in files if "Q4_K_M" in f and "-of-" not in f or "Q4_K_M" in f and "00001-of" in f), files[0])
                url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
                arch, U = units(load(url))
            except Exception as e:  # noqa: BLE001
                print(f"{spec}: header read failed: {e!r}"[:200])
                continue
            banner(f"{repo}/{fn}", arch, score(U, corpus), arch in archs)
        return
    import statistics
    rows = []
    for slug, (arch, U) in sorted(F.items()):
        corpus = [closure(V) for s2, (_, V) in F.items() if s2 != slug]
        s = score(U, corpus)
        rows.append((slug, arch, s))
    try:
        import exp1_reuse
        e1 = {r["pkg"]: r for r in exp1_reuse.main.__wrapped__()} if hasattr(exp1_reuse.main, "__wrapped__") else None
    except Exception:  # noqa: BLE001
        e1 = None
    print(f"{'package':50} {'arch':11} {'have':>5} {'regen':>5} {'new':>5}  new units")
    for slug, arch, s in rows:
        print(f"{slug[:50]:50} {arch[:11]:11} {100 * s['have']:4.0f}% {100 * s['regen']:4.0f}% {100 * s['new']:4.0f}%  "
              + ", ".join(s["new_units"][:5]))
    print("median have %.0f%%, regen %.0f%%, new %.0f%%" % tuple(100 * statistics.median(s[k] for _, _, s in rows) for k in ("have", "regen", "new")))
    json.dump({slug: {"arch": a, **s} for slug, a, s in rows}, open(os.path.join(HERE, "exp3.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
