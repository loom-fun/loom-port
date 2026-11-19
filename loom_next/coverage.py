""""N % of kernels already published", from a GGUF header alone (no generation, no LLM, seconds).

A model is decomposed into requirement units read straight from the GGUF header:
  mv:FMT:K:N        a 2-D weight (matvec/GEMM)
  moe:FMT:K:N:E     a 3-D expert weight
  role:NAME         a tensor role (blk.N. stripped): every role is an op the program must implement
  meta:KEY[=VAL]    a structural metadata key of the architecture (sliding window, softcap, ssm.*, gating func ...)
  arch:ARCH         the architecture string itself
Each unit is scored against the units of every published model:
  have   : the exact unit exists in a published model                  -> the kit emits an already published kernel
  regen  : the op exists with other numbers (same FMT, or FMT and K)   -> the kit re-specializes it, no LLM
  new    : never seen                                                   -> real porting work (LLM)
"""
import base64
import collections
import re
import struct

from . import corpus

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
# metadata llama.cpp reads but no graph uses (hparams.rope_finetuned)
UNUSED = re.compile(r"rope\.scaling\.finetuned$")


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


def units(d):
    kv = {e["key"]: e for e in d["kv"]}
    arch = kv_value(kv["general.architecture"])
    U = collections.Counter()
    U[f"arch:{arch}"] += 1
    for k, e in kv.items():
        if not k.startswith(arch + "."):
            continue
        sub = k[len(arch) + 1:]
        if SIZEY.search(sub) or UNUSED.search(sub):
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
    """corpus: list of unit sets (closures) of published models. Every distinct unit counts once (not once per layer)."""
    have, regen, new = [], [], []
    pool = set().union(*corpus) if corpus else set()
    for u in U:
        if u in pool:
            have.append(u)
        elif any(r in pool for r in relax(u)):
            regen.append(u)
        else:
            new.append(u)
    t = len(U)
    return {"have": len(have) / t, "regen": len(regen) / t, "new": len(new) / t, "new_units": new, "regen_units": regen}


def corpus_units(validated=True):
    """slug -> (arch, units) of every published model's main GGUF, and of every model validated on hardware by
    loom-next (corpus/validated.json) unless validated=False."""
    entries = dict(corpus.models(), **(corpus.validated() if validated else {}))
    return {slug: units(corpus.header(f)) for slug, m in entries.items() if (f := corpus.main_file(m))}


def published_closures(exclude=None, validated=True):
    return [closure(V) for k, (_, V) in corpus_units(validated).items() if k != exclude]
