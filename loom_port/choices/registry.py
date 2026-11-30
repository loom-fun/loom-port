"""The device registry: device families (device/<family>/family.json) and devices (device/<family>/<device>/device.json).
Standard library only, path-relative (this file's directory is the choices root). dual_target.py builds its target header and
twin suffixes from it.

  families()      {name: family dict}, in "order"
  devices()       {key: device dict}, each with "family" and "path"
  dual_target()   the rows dual_target.py needs: base + twin families, header text, twin suffix
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
_CACHE = {}


def _load(*parts):
    path = os.path.join(ROOT, *parts)
    if path not in _CACHE:
        with open(path, encoding="utf-8") as f:
            _CACHE[path] = json.load(f)
    return _CACHE[path]


def _subdirs(*parts):
    base = os.path.join(ROOT, *parts)
    return sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and not d.startswith((".", "__")))


def families():
    out = {}
    for fam in _subdirs("device"):
        if os.path.exists(os.path.join(ROOT, "device", fam, "family.json")):
            out[fam] = dict(_load("device", fam, "family.json"))
    return dict(sorted(out.items(), key=lambda kv: (kv[1].get("order", 99), kv[0])))


def devices():
    """{key: device dict}, in family order, then the device's "order" (default 0), then its name; each dict has "family" and "path" (relative to the choices root)."""
    out = {}
    for fam in families():
        rows = []
        for d in _subdirs("device", fam):
            p = os.path.join("device", fam, d, "device.json")
            if os.path.exists(os.path.join(ROOT, p)):
                dev = dict(_load(*p.split(os.sep)))
                dev["path"] = os.path.dirname(p)
                rows.append(dev)
        for dev in sorted(rows, key=lambda x: (x.get("order", 0), x["device"])):
            out[dev["device"]] = dev
    return out


def dual_target():
    """What the dual-target post-pass needs: the base family (its kernels keep their text), the twin families, the header text and the
    suffix of a twin kernel. Only families with "dual_target": true take part, in "order"."""
    fams = [f for f in families().values() if f.get("dual_target")]
    base = next(f for f in fams if f.get("base"))
    twins = [f for f in fams if not f.get("base")]
    header = "target.decl @device\n" + "".join(f"amdgpu.target<{f['gfx_generic']}> @{f['target_symbol']}\n" for f in fams) + "\n"
    return {"base": base["target_symbol"], "twins": [f["target_symbol"] for f in twins], "suffix": twins[0]["twin_suffix"], "header": header}


if __name__ == "__main__":
    for fam, f in families().items():
        print(f"family {fam:6} {f['status']:10} {f.get('gfx_generic')}  twin {f.get('twin_suffix')!r}  devices {f['devices']}")
    for key, d in devices().items():
        print(f"device {key:14} {d['gfx']}  family {d['family']}")
