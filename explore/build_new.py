"""Single-shot, no-LLM port of a GGUF that loom-fun never published, from header reads only (no weights downloaded).

  python build_new.py ORG/REPO [--quant Q4_K_M] [--out DIR]

1 header dumps of the main GGUF (+ mmproj) by HTTP range reads
2 kit inspect_gguf.py + every review rule learned from the 51 published packages (exp6); any flag aborts
3 tokenizer_min.json (the added tokens the programs read) from the GGUF vocabulary
4 packaging from the closest published sibling of the arch: build presets, vision block if the projector type matches;
  its drafter is NOT copied (a drafter is tuned to the base weights)
5 kit build.py, then every generated kernel checked against the published ones (L0 hash)
"""
import argparse
import collections
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp3_signatures as e3  # noqa: E402
import exp6_review as e6  # noqa: E402
from exp4_generator import HUB, kit_dir, l0set, sh  # noqa: E402
from stub import write_stub_sparse  # noqa: E402

FLEET = e6.FLEET
gguf_stub = e3.gguf_stub
BLOBS = os.path.join(HERE, "blobs")


def added_tokens(stub_path):
    """tokenizer.json's added_tokens as the programs use them: control + user-defined tokens of the GGUF vocabulary."""
    import gguf
    r = gguf.GGUFReader(stub_path)
    f = r.fields
    toks, types = f["tokenizer.ggml.tokens"], f["tokenizer.ggml.token_type"]
    out = []
    for i, (ti, yi) in enumerate(zip(toks.data, types.data)):
        if int(types.parts[yi][0]) in (3, 4):
            out.append({"content": bytes(toks.parts[ti]).decode("utf-8", "replace"), "id": i})
    return out


def tokenizer_candidates(repo, d):
    """HF repos that may hold the full tokenizer.json: the GGUF's general.base_model.* repos, then the repo without -GGUF."""
    kv = {e["key"]: e3.kv_value(e) for e in d["kv"] if e["key"].startswith("general.base_model.")}
    out = []
    for i in range(int(kv.get("general.base_model.count", 0) or 0)):
        url = kv.get(f"general.base_model.{i}.repo_url") or ""
        if "huggingface.co/" in url:
            out.append(url.split("huggingface.co/", 1)[1].strip("/"))
    out.append(repo.removesuffix("-GGUF").removesuffix("-gguf"))
    return list(dict.fromkeys(out))


def find_tokenizer(repo, d, added):
    """The first candidate tokenizer.json whose added tokens equal the GGUF vocabulary's (gated or missing repos skipped)."""
    from huggingface_hub import hf_hub_download
    for cand in tokenizer_candidates(repo, d):
        try:
            p = hf_hub_download(cand, "tokenizer.json")
        except Exception as ex:  # noqa: BLE001
            print(f"    {cand}: no tokenizer.json ({type(ex).__name__})")
            continue
        hf = [{"content": t["content"], "id": t["id"]} for t in json.load(open(p, encoding="utf-8"))["added_tokens"]]
        if hf == added:
            return cand, p
        print(f"    {cand}: added tokens differ from the GGUF vocabulary ({len(hf)} vs {len(added)})")
    return None, None


def projector(d):
    for e in d["kv"]:
        if e["key"] in ("clip.projector_type", "clip.vision.projector_type"):
            return e3.kv_value(e)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokenizer", default=None, help="full HF tokenizer.json (serving needs it; the build alone does not)")
    ap.add_argument("--weights", default=None, help="the real GGUF: placed in pkg/parameter/ instead of the header stub")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(a.repo) if f.endswith(".gguf")]
    main_f = next(f for f in files if a.quant in f and "mmproj" not in f.lower())
    mmproj_f = next((f for f in files if "mmproj" in f.lower() and "f16" in f.lower()), None) or \
        next((f for f in files if "mmproj" in f.lower()), None)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(HERE, "new_out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    url = lambda f: f"https://huggingface.co/{a.repo}/resolve/main/{f}"  # noqa: E731

    print(f"[1] header of {main_f}" + (f" + {mmproj_f}" if mmproj_f else ""))
    dumps = {os.path.basename(main_f): gguf_stub.dump(url(main_f), BLOBS)}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_stub.dump(url(mmproj_f), BLOBS)
    for n, d in dumps.items():
        write_stub_sparse(d, os.path.join(work, n), BLOBS)
    main_name = os.path.basename(main_f)
    arch, U = e3.units(dumps[main_name])
    F = e3.fleet()
    s = e3.score(U, [e3.closure(V) for _, V in F.values()])
    print(f"    {arch}: {100 * s['have']:.0f}% of kernels already published, {100 * s['regen']:.0f}% re-specialized, "
          f"{100 * s['new']:.0f}% new {s['new_units']}")

    manifest = json.load(open(os.path.join(FLEET, "manifest.json")))["models"]
    rows = {k: tuple(v) for k, v in json.load(open(os.path.join(HERE, "exp6_inspect.json"), encoding="utf-8")).items()}
    kit_name = collections.Counter(manifest[k].get("kit") for k, v in rows.items() if v[0] == arch).most_common(1)
    kit_name = kit_name[0][0] if kit_name else None
    kit = kit_dir(kit_name, work)
    rc, o = sh([sys.executable, os.path.join(kit, "inspect_gguf.py"), main_name, "fresh.json"], work)
    if rc:
        sys.exit("[2] inspect_gguf.py failed: " + o.strip().splitlines()[-1])
    warns = [ln for ln in o.splitlines() if ln.startswith(("WARNING", "chat FAIL"))]
    fresh = json.load(open(os.path.join(work, "fresh.json"), encoding="utf-8"))
    hkeys = frozenset(e["key"].split(".", 1)[1] for e in dumps[main_name]["kv"] if "." in e["key"]
                      and not e["key"].startswith(("general.", "tokenizer.", "quantize.", "imatrix.")))
    rules = e6.learn(rows)
    cfg, flags = e6.apply_rules(fresh, rules, hkeys, e6.implied(rows), e6.learn_chat(rows))
    applied = sorted(k for (ar, k), _ in rules.items() if ar == arch and k not in {f for f, _ in flags})
    print(f"[2] kit {kit_name or 'starter'} inspect + rules {applied}; flags {flags}; kit warnings {warns}")
    if flags or warns or s["new_units"]:
        sys.exit("    -> needs an LLM, stopping")

    added = added_tokens(os.path.join(work, main_name))
    if not a.tokenizer:
        src, a.tokenizer = find_tokenizer(a.repo, dumps[main_name], added)
        if src:
            print(f"[3] tokenizer.json from {src}")
    if a.tokenizer:
        hf = [{"content": t["content"], "id": t["id"]} for t in json.load(open(a.tokenizer, encoding="utf-8"))["added_tokens"]]
        if hf != added:
            sys.exit(f"[3] {a.tokenizer}: added tokens differ from the GGUF vocabulary ({len(hf)} vs {len(added)}): not this model's")
        shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        print(f"[3] tokenizer.json {a.tokenizer}: its {len(added)} added tokens match the GGUF vocabulary")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        print(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary")

    sib = max((k for k, v in rows.items() if v[0] == arch),
              key=lambda k: sum(rows[k][2].get(g) == cfg.get(g) for g in ("hidden", "layers", "heads", "kv_heads", "ffn", "vocab")))
    pcfg = rows[sib][2]
    if mmproj_f and pcfg.get("vision"):
        sib_mm = next(n for n in manifest[sib]["files"] if "mmproj" in n.lower())
        if projector(gguf_stub.load(os.path.join(FLEET, manifest[sib]["files"][sib_mm]["dump"]))) == \
                projector(dumps[os.path.basename(mmproj_f)]):
            cfg["vision"] = dict(pcfg["vision"], mmproj=os.path.basename(mmproj_f))
    b = {k: v for k, v in manifest[sib]["build"].items() if k != "draft_depth"}
    model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    cfg["model_id"] = model_id
    json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
    print(f"[4] packaging from {sib}: vision={'yes' if 'vision' in cfg else 'no'}, presets {b}, no drafter")

    from build_fleet import build_args
    env = dict(os.environ, LOOM_RDNA4="1", LOOM_KB_ROOT=os.path.abspath(os.path.join(e6.SK, "skills", "loom-kb")))
    rc, o = sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"]
               + build_args({"build": b, "model_id": model_id}, slug=slug), work, env)
    if rc:
        sys.exit("[5] build.py failed: " + o.strip()[-600:])
    got = l0set(os.path.join(work, "pkg", "program"))
    base = l0set(os.path.join(HUB, sib, "program"))
    pub = {}
    for p in os.listdir(HUB):
        if os.path.isdir(os.path.join(HUB, p, "program")):
            for h, v in l0set(os.path.join(HUB, p, "program")).items():
                pub.setdefault(h, p)
    in_base = [h for h in got if h in base]
    in_pub = [h for h in got if h in pub]
    novel = sorted(got[h][0] for h in got if h not in pub)
    lines = sum(v[1] for v in got.values())
    print(f"[5] built {len(got)} kernels/programs: {len(in_base)} identical to {sib}, {len(in_pub)} identical to some "
          f"published package ({100 * sum(got[h][1] for h in in_pub) / max(1, lines):.0f}% of lines); "
          f"{len(novel)} never published: {novel[:12]}")
    missing = sorted(base[h][0] for h in base if h not in got)
    print(f"    in {sib} but not here: {len(missing)} {missing[:12]}")
    if a.weights:
        dst = os.path.join(work, "pkg", "parameter", main_name)
        if os.path.getsize(a.weights) != dumps[main_name]["size"]:
            sys.exit(f"--weights {a.weights}: size differs from the header's file")
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(a.weights, dst)
        except OSError:
            shutil.copy(a.weights, dst)
        print(f"    weights: {dst}")
    print(f"    package: {os.path.join(work, 'pkg')}")


if __name__ == "__main__":
    main()
