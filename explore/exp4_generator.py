"""Experiment 4: single-shot ports through the kit generator, with the reviewed config coming from the org (leave-one-out).

For a held-out model T (its GGUF only as a header dump), three builds with the current kit, CPU only:
  own      : inspect_gguf(T) + T's own published llm_config.json      (control: must reproduce the published package)
  inspect  : inspect_gguf(T) alone                                      (what the starter knows without any review)
  sibling  : inspect_gguf(T) + the best *other* same-arch package's reviewed keys (find_reference.py apply rules)
  learned  : inspect_gguf(T) + the per-arch review corrections learned from the other packages (exp6_review.py)
The programs are compared with the published ones block by block (L0 hashes): "identical" = every kernel the
same; otherwise the share of T's published kernels the build reproduced.

  python exp4_generator.py [--slugs A,B] [--modes own,inspect,sibling] [--jobs N]
"""
import argparse
import concurrent.futures as cf
import json
import os
import pickle
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.path.join(HERE, "..", "loom-skills")
FLEET = os.path.join(SK, "fleet")
PORT = os.path.join(SK, "skills", "loom-port-llm")
sys.path.insert(0, FLEET)
sys.path.insert(0, PORT)
import gguf_stub  # noqa: E402
from build_fleet import build_args, normalize  # noqa: E402
import find_reference as fr  # noqa: E402
from stub import write_stub_sparse  # noqa: E402
from loomir import parse  # noqa: E402

HUB = os.path.join(HERE, "..", "hub")


def sh(cmd, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def kit_dir(example, work):
    """reference/apply_example.sh without bash: the starter + the example's files + its starter.patch."""
    kit = os.path.join(work, "kit")
    shutil.copytree(os.path.join(PORT, "starter"), kit)
    if not example:
        return kit
    ex = os.path.join(PORT, "reference", example.removesuffix("-example") + "-example")
    for root, _, files in os.walk(ex):
        for f in files:
            if f in ("README.md", "cfg.json", "starter.patch"):
                continue
            src = os.path.join(root, f)
            dst = os.path.join(kit, os.path.relpath(src, ex))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
    patch = os.path.join(ex, "starter.patch")
    if os.path.exists(patch) and os.path.getsize(patch):
        rc, o = sh(["git", "apply", "-p1", "--whitespace=nowarn", patch], kit)
        if rc:   # GNU patch's fuzz, approximated: less context
            rc, o = sh(["git", "apply", "-p1", "-C1", "--recount", "--ignore-whitespace", "--whitespace=nowarn", patch], kit)
        if rc and shutil.which("wsl"):   # GNU patch itself
            w = lambda p: "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")  # noqa: E731
            rc, o = sh(["wsl", "patch", "-p1", "--forward", "--no-backup-if-mismatch", "-s", "-d", w(os.path.abspath(kit)),
                        "-i", w(os.path.abspath(patch))], kit)
        if rc:
            raise RuntimeError("starter.patch: " + o[-300:])
    return kit


def l0set(d):
    s = {}
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(".loom") and "parameter" not in root:
                for b in parse(normalize(open(os.path.join(root, f), encoding="utf-8").read())):
                    if b.kind in ("kernel.def", "command.program", "func.def", "template.def"):
                        s[b.l0] = (b.name, b.lines)
    return s


def sibling_cfg(slug, manifest, fresh):
    """find_reference.py's ranking and apply rules, with the org = every other published package (local mirror)."""
    t = fr.cfg_profile(fresh)
    best = None
    for other in manifest:
        if other == slug:
            continue
        rc = json.load(open(os.path.join(HUB, other, "llm_config.json"), encoding="utf-8"))
        if rc.get("arch") != fresh.get("arch"):
            continue
        sc, why = fr.score(t, fr.cfg_profile(rc), rc)
        if not best or sc > best[0]:
            best = (sc, other, rc, why)
    if not best:
        return fresh, None
    cfg = dict(fresh)
    for k, v in best[2].items():
        if k in fr.OWN or k in ("chat", "reference", "generator", "resolved", "model_id"):
            continue
        if k not in cfg:
            cfg[k] = v
    if not cfg.get("chat") and best[2].get("chat"):
        cfg["chat"] = best[2]["chat"]
    rv = best[2].get("extra_eos_ids") or []
    if rv and cfg.get("eos_id") == best[2].get("eos_id") and cfg.get("vocab") == best[2].get("vocab"):
        cfg["extra_eos_ids"] = sorted(set(cfg.get("extra_eos_ids") or []) | set(rv))
    return cfg, best[1]


def build(slug, m, mode, out):
    t0 = time.time()
    work = os.path.join(out, "_work", f"{slug}.{mode}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        for name, f in m["files"].items():
            write_stub_sparse(gguf_stub.load(os.path.join(FLEET, f["dump"])), os.path.join(work, name))
        shutil.copy(os.path.join(FLEET, slug, "tokenizer_min.json"), work)
        kit = kit_dir(m.get("kit"), work)
        pcfg = json.load(open(os.path.join(FLEET, slug, "llm_config.json"), encoding="utf-8"))
        rc, o = sh([sys.executable, os.path.join(kit, "inspect_gguf.py"), os.path.basename(pcfg["gguf"]), "fresh.json"], work)
        if rc:
            return slug, mode, {"error": "inspect: " + o.strip().splitlines()[-1][-200:]}, time.time() - t0
        fresh = json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8"))
        ref = None
        if mode == "own":
            cfg = {**fresh, **pcfg}
        elif mode == "inspect":
            cfg = fresh
        elif mode == "learned":
            from exp6_review import apply_rules, header_keys, learn, learn_chat
            rows = {s: tuple(v) for s, v in json.load(open(os.path.join(HERE, "exp6_inspect.json"), encoding="utf-8")).items()}
            cfg, _ = apply_rules(fresh, learn(rows, exclude=slug), header_keys(slug), None, learn_chat(rows, exclude=slug))
        else:
            cfg, ref = sibling_cfg(slug, json.load(open(os.path.join(FLEET, "manifest.json")))["models"], fresh)
        # keys naming the package's own build inputs (vision projector / drafter files) stay the model's own
        for k in ("vision", "draft", "drafter", "assistant", "model_id"):
            if k in pcfg and mode != "inspect":
                cfg[k] = pcfg[k]
        json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
        env = dict(os.environ, LOOM_RDNA4="1", LOOM_KB_ROOT=os.path.abspath(os.path.join(SK, "skills", "loom-kb")))
        rc, o = sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"] + build_args(m, slug=slug), work, env)
        if rc:
            return slug, mode, {"error": "build: " + o.strip().splitlines()[-1][-200:], "ref": ref}, time.time() - t0
        got, want = l0set(os.path.join(work, "pkg", "program")), l0set(os.path.join(HUB, slug, "program"))
        hit = set(got) & set(want)
        res = {"ref": ref, "identical": set(got) == set(want), "want": len(want), "got": len(got), "hit": len(hit),
               "lines_hit": sum(want[h][1] for h in hit), "lines": sum(v[1] for v in want.values()),
               "missing": sorted({want[h][0] for h in set(want) - hit})[:12],
               "diff_keys": sorted(k for k in set(pcfg) | set(cfg) if k not in ("generator", "reference", "resolved", "tensors")
                                   and pcfg.get(k) != cfg.get(k))[:20]}
        return slug, mode, res, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return slug, mode, {"error": repr(e)[:300]}, time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slugs", default="")
    ap.add_argument("--modes", default="own,inspect,sibling")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--out", default=os.path.join(HERE, "exp4_out"))
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    manifest = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    slugs = [s for s in a.slugs.split(",") if s] or sorted(manifest)
    os.makedirs(a.out, exist_ok=True)
    results = {}
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(build, s, manifest[s], mode, a.out) for s in slugs for mode in a.modes.split(",")]
        for f in cf.as_completed(futs):
            s, mode, r, dt = f.result()
            results.setdefault(s, {})[mode] = r
            if "error" in r:
                print(f"{mode:8} {s:50} ERROR {r['error'][:160]}", flush=True)
            else:
                print(f"{mode:8} {s:50} {'IDENTICAL' if r['identical'] else 'differs  '} kernels {r['hit']}/{r['want']} "
                      f"lines {100 * r['lines_hit'] / max(1, r['lines']):.0f}%  ref={r['ref']}  {dt:.0f}s", flush=True)
    json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
