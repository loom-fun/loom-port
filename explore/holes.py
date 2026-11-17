"""Hole solver: learn where each number in a kernel template comes from, then re-specialize it for a new config.

A template (L2 hash) has instances in several packages; hole i takes value v_p in package p. Each package has a
numeric feature vector F_p flattened from its llm_config.json (hidden, ffn, heads, head_dim, vocab, moe.experts,
gdn.*, ...). A hole's provenance is the simplest formula over F that reproduces every known instance:

  const | F_x | a*F_x | F_x +- 1 | F_x*F_y | a*F_x*F_y | F_x*F_y - 1

(a from powers of two and GGUF block-byte ratios). Predicting a target is evaluating the formula on its config.
No LLM, no GPU: pure data.
"""
import itertools
import math

import numpy as np

SCALES = sorted({2.0 ** k for k in range(-8, 9)} | {144 / 256, 210 / 256, 176 / 256, 34 / 32, 18 / 32, 136 / 256,
                                                     110 / 256, 4 / 3, 3, 6, 12, 24, 48, 96, 3 / 2, 3 / 4})


def flatten(cfg, prefix="", out=None, depth=0):
    out = {} if out is None else out
    for k, v in (cfg or {}).items():
        if k in ("chat", "reference", "generator", "resolved", "tensors", "draft", "drafter", "vision", "assistant"):
            continue
        name = prefix + k
        if isinstance(v, bool):
            out[name] = float(v)
        elif isinstance(v, (int, float)) and v is not None:
            out[name] = float(v)
        elif isinstance(v, dict) and depth < 2:
            flatten(v, name + ".", out, depth + 1)
        elif isinstance(v, list):
            out[name + "#len"] = float(len(v))
    return out


def derived(f):
    g = dict(f)
    if f.get("heads") and f.get("head_dim"):
        g["q_width"] = f["heads"] * f["head_dim"]
    if f.get("kv_heads") and f.get("head_dim"):
        g["kv_width"] = f["kv_heads"] * f["head_dim"]
    return g


def instance_features(cfg, name):
    """Config features plus the digits of the kernel's own name (k1024 -> name#0=1024): a call site's shape."""
    import re
    f = derived(flatten(cfg))
    for i, d in enumerate(re.findall(r"\d+", re.sub(r"^sel\d+_", "", name or ""))):
        f[f"name#{i}"] = float(d)
    return f


class Features:
    """Formula matrix over a list of rows (instances): column j is formula j evaluated on every row."""

    def __init__(self, rows):
        self.pkgs = list(range(len(rows)))
        feats = rows
        keys = sorted({k for f in feats for k in f})
        # keep features present in most packages (others are NaN where missing)
        X = np.array([[f.get(k, np.nan) for k in keys] for f in feats], dtype=np.float64)
        # drop features that are NaN on every row or constant 0
        keep = ~np.all(np.isnan(X) | (X == 0), axis=0)
        X, keys = X[:, keep], [k for k, m in zip(keys, keep) if m]
        self.keys = keys
        S = np.array(SCALES)
        lin = (X[:, :, None] * S[None, None, :]).reshape(len(X), -1)
        lin_names = [(k, a) for k in keys for a in SCALES]
        iu, ju = np.triu_indices(len(keys))
        P = X[:, iu] * X[:, ju]
        PS = np.array([1.0, 2.0, 4.0, 0.5, 144 / 256, 210 / 256, 176 / 256, 34 / 32])
        prod = (P[:, :, None] * PS[None, None, :]).reshape(len(X), -1)
        pm1 = P - 1
        pp1 = np.concatenate([X - 1, X + 1], axis=1)
        self.M = np.concatenate([lin, prod, pm1, pp1], axis=1)
        self._lin, self._prod, self._pm1 = lin.shape[1], prod.shape[1], pm1.shape[1]
        self._iu, self._ju, self._lin_names, self._PS = iu, ju, lin_names, PS
        self.cx = np.concatenate([
            np.array([1 if a == 1 else 2 for _, a in lin_names]),
            np.array([3 if a == 1 else 4 for _ in range(len(iu)) for a in PS]),
            np.full(len(iu), 4), np.full(2 * len(keys), 2)])
        self.row = {p: i for i, p in enumerate(self.pkgs)}

    def name(self, j):
        if j < self._lin:
            k, a = self._lin_names[j]
            return k if a == 1 else f"{a:g}*{k}"
        j -= self._lin
        if j < self._prod:
            q, s = divmod(j, len(self._PS))
            a = self._PS[s]
            ki, kj = self.keys[self._iu[q]], self.keys[self._ju[q]]
            return f"{ki}*{kj}" if a == 1 else f"{a:g}*{ki}*{kj}"
        j -= self._prod
        if j < self._pm1:
            return f"{self.keys[self._iu[j]]}*{self.keys[self._ju[j]]}-1"
        j -= self._pm1
        n = len(self.keys)
        return f"{self.keys[j % n]}{'-1' if j < n else '+1'}"


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def const_cost(v):
    if v is None:
        return 0
    if abs(v) <= 64 or (v > 0 and float(v).is_integer() and (int(v) & (int(v) - 1)) == 0 and v <= 4096):
        return 0
    return 5


class Solver:
    def __init__(self, F):
        self.F = F
        self.cache = {}

    def fit(self, values_by_pkg):
        """values_by_pkg: {row: str}. Returns (formula_name|None, const|None, cost)."""
        vals = list(values_by_pkg.values())
        if len(set(vals)) == 1:
            v = num(vals[0])
            c0 = const_cost(v)
            if c0 == 0 or v is None:
                return None, vals[0], 0
        else:
            c0 = math.inf
        vs = np.array([num(x) if num(x) is not None else np.nan for x in vals])
        if np.isnan(vs).any():
            return (None, vals[0], c0) if c0 < math.inf else (None, None, math.inf)
        rows = [self.F.row[p] for p in values_by_pkg]
        sub = self.F.M[rows]
        tol = np.maximum(1e-9, np.abs(vs) * 1e-6)[:, None]
        ok = np.all(np.abs(sub - vs[:, None]) <= tol, axis=0)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return (None, vals[0], c0) if c0 < math.inf else (None, None, math.inf)
        best = idx[np.argmin(self.F.cx[idx])]
        if self.F.cx[best] < c0:
            return int(best), None, int(self.F.cx[best])
        return None, vals[0], c0

    def predict(self, fit, pkg, like):
        j, const, _ = fit
        if j is None:
            return const
        v = self.F.M[self.F.row[pkg], j]
        if np.isnan(v):
            return None
        return fmt_like(v, like)


def fmt_like(v, like):
    if "." in like or "e" in like.lower():
        return repr(float(v)) if not float(v).is_integer() else f"{v:.1f}" if "e" not in like.lower() else repr(float(v))
    if abs(v - round(v)) > 1e-6:
        return None
    return str(int(round(v)))
