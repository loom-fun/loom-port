"""Control for build_new.py: the published base package rebuilt from its own reviewed config, drafter removed (the same
packaging build_new.py uses), so its diff with the new model's build shows only what the new model itself changes.

  python exp7_control.py BASE_SLUG NEW_WORK_DIR
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp3_signatures as e3  # noqa: E402
from exp4_generator import FLEET, kit_dir, l0set, sh  # noqa: E402
from build_fleet import build_args  # noqa: E402
from stub import write_stub_sparse  # noqa: E402


def tensor_types(d):
    return {n: e3.GGML.get(t, t) for n, _, t, _ in d["tensors"]}


def main(slug, new_work):
    m = json.load(open(os.path.join(FLEET, "manifest.json")))["models"][slug]
    work = os.path.join(HERE, "new_out", "_control_" + slug)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    dumps = {n: e3.gguf_stub.load(os.path.join(FLEET, f["dump"])) for n, f in m["files"].items()}
    for n, d in dumps.items():
        write_stub_sparse(d, os.path.join(work, n))
    shutil.copy(os.path.join(FLEET, slug, "tokenizer_min.json"), work)
    kit = kit_dir(m.get("kit"), work)
    pcfg = json.load(open(os.path.join(FLEET, slug, "llm_config.json"), encoding="utf-8"))
    rc, o = sh([sys.executable, os.path.join(kit, "inspect_gguf.py"), os.path.basename(pcfg["gguf"]), "fresh.json"], work)
    cfg = {**json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8")), **pcfg}
    cfg.pop("drafter", None)
    json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
    b = {k: v for k, v in m["build"].items() if k != "draft_depth"}
    env = dict(os.environ, LOOM_RDNA4="1", LOOM_KB_ROOT=os.path.abspath(os.path.join(HERE, "..", "loom-skills", "skills", "loom-kb")))
    rc, o = sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"] + build_args({"build": b, "model_id": m["model_id"]}, slug=slug), work, env)
    if rc:
        sys.exit("control build failed: " + o[-500:])
    ctl, new = l0set(os.path.join(work, "pkg", "program")), l0set(os.path.join(new_work, "pkg", "program"))
    only_new = sorted(new[h][0] for h in set(new) - set(ctl))
    only_ctl = sorted(ctl[h][0] for h in set(ctl) - set(new))
    print(f"control (base, own reviewed config, no drafter): {len(ctl)} blocks; new model: {len(new)}; identical {len(set(ctl) & set(new))}")
    print(f"  only in new    ({len(only_new)}): {only_new}")
    print(f"  only in control({len(only_ctl)}): {only_ctl}")
    main_base = next(n for n in dumps if "mmproj" not in n.lower())
    new_main = next(f for f in os.listdir(new_work) if f.endswith(".gguf") and "mmproj" not in f.lower())
    tb = tensor_types(dumps[main_base])
    tn = {n: e3.GGML.get(t, t) for n, _, t, _ in e3.gguf_stub.dump(os.path.join(new_work, new_main))["tensors"]}
    diff = {}
    for n in set(tb) | set(tn):
        if tb.get(n) != tn.get(n):
            role = n.split(".", 2)[-1] if n.startswith("blk.") else n
            diff.setdefault((role, tb.get(n), tn.get(n)), 0)
            diff[(role, tb.get(n), tn.get(n))] += 1
    print(f"  tensor quant types that differ (role, base -> new: count): {sorted(diff.items())[:20]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
