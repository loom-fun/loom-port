"""`port ORG/REPO`: build the Loom package of a Hugging Face GGUF with the learned review, no LLM. Stops when unsure."""
import json
import os
import shutil
import sys

from . import corpus, coverage, gguf_header, hf, loom_ir, review, workspace
from .triage import inspect_dumps, overlay_for


def added_tokens(stub_path):
    """tokenizer.json's added_tokens as the programs use them: control + user-defined tokens of the GGUF vocabulary."""
    import gguf
    f = gguf.GGUFReader(stub_path).fields
    toks, types = f["tokenizer.ggml.tokens"], f["tokenizer.ggml.token_type"]
    return [{"content": bytes(toks.parts[ti]).decode("utf-8", "replace"), "id": i}
            for i, (ti, yi) in enumerate(zip(toks.data, types.data)) if int(types.parts[yi][0]) in (3, 4)]


def projector(d):
    for e in d["kv"]:
        if e["key"] in ("clip.projector_type", "clip.vision.projector_type"):
            return coverage.kv_value(e)
    return None


def port(a):
    models, rows = corpus.models(), review.load_corpus()
    main_f, mmproj_f = hf.pick_gguf(a.repo, a.quant)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(os.getcwd(), "out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    print(f"[1] header of {main_f}" + (f" + {mmproj_f}" if mmproj_f else ""))
    main_name = os.path.basename(main_f)
    dumps = {main_name: gguf_header.dump(hf.url(a.repo, main_f))}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_header.dump(hf.url(a.repo, mmproj_f))
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, coverage.published_closures())
    print(f"    {arch}: {100 * s['have']:.0f}% of kernels already published, {100 * s['regen']:.0f}% re-specialized, "
          f"{100 * s['new']:.0f}% new {s['new_units']}")

    overlay = overlay_for(arch, rows)
    fresh, warns = inspect_dumps(dumps, main_name, overlay, work)
    if fresh is None:
        sys.exit(f"[2] inspect_gguf.py failed: {warns}")
    kit = os.path.join(work, "kit")
    cfg, flags, applied = review.review(fresh, rows, review.keys_of_header(dumps[main_name]))
    print(f"[2] overlay {overlay or 'none'} inspect + rules {applied}; flags {flags}; generator warnings {warns}")
    if flags or warns or s["new_units"]:
        sys.exit("    -> needs an LLM, stopping")

    added = added_tokens(os.path.join(work, main_name))
    if not a.tokenizer:
        src, a.tokenizer = hf.find_tokenizer(a.repo, dumps[main_name], added)
        if src:
            print(f"[3] tokenizer.json from {src}")
    if a.tokenizer:
        hf_added = [{"content": t["content"], "id": t["id"]} for t in json.load(open(a.tokenizer, encoding="utf-8"))["added_tokens"]]
        if hf_added != added:
            sys.exit(f"[3] {a.tokenizer}: added tokens differ from the GGUF vocabulary ({len(hf_added)} vs {len(added)})")
        shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        print(f"[3] tokenizer.json: its {len(added)} added tokens match the GGUF vocabulary")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        print(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary (serving needs a full tokenizer.json)")

    sib = max((k for k, v in rows.items() if v[0] == arch),
              key=lambda k: sum(rows[k][2].get(g) == cfg.get(g) for g in ("hidden", "layers", "heads", "kv_heads", "ffn", "vocab")))
    pcfg = rows[sib][2]
    if mmproj_f and pcfg.get("vision"):
        sib_mm = next(n for n in models[sib]["files"] if "mmproj" in n.lower())
        if projector(corpus.header(models[sib]["files"][sib_mm])) == projector(dumps[os.path.basename(mmproj_f)]):
            cfg["vision"] = dict(pcfg["vision"], mmproj=os.path.basename(mmproj_f))
    b = {k: v for k, v in models[sib]["build"].items() if k != "draft_depth"}
    cfg["model_id"] = model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    print(f"[4] packaging from {sib}: vision={'yes' if 'vision' in cfg else 'no'}, presets {b}, no drafter")

    rc, o = workspace.build(kit, work, cfg, corpus.build_args({"build": b, "model_id": model_id}, slug=slug))
    if rc:
        sys.exit("[5] build.py failed: " + o.strip()[-600:])
    got, base = loom_ir.l0set(os.path.join(work, "pkg", "program")), loom_ir.l0set(corpus.programs(sib))
    pub = loom_ir.published_l0()
    in_pub = [h for h in got if h in pub]
    novel = sorted(got[h][0] for h in got if h not in pub)
    lines = sum(v[1] for v in got.values())
    print(f"[5] built {len(got)} kernels/programs: {sum(h in base for h in got)} identical to {sib}, {len(in_pub)} identical "
          f"to some published package ({100 * sum(got[h][1] for h in in_pub) / max(1, lines):.0f}% of lines); "
          f"{len(novel)} never published: {novel[:12]}")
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
