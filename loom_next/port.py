"""`port ORG/REPO`: build the Loom package of a Hugging Face GGUF with the generator alone, no LLM. Stops when unsure."""
import json
import os
import re
import shutil
import sys

from . import corpus, coverage, gguf_header, hf, loom_ir, workspace
from .triage import inspect_dumps, stops


def added_tokens(stub_path, kinds=(3, 4)):
    """tokenizer.json's added_tokens as the programs use them: control + user-defined tokens of the GGUF vocabulary
    (kinds: GGUF token types; 2 adds the unknown token, which SentencePiece tokenizer.json files list too)."""
    import gguf
    f = gguf.GGUFReader(stub_path).fields
    toks, types = f["tokenizer.ggml.tokens"], f["tokenizer.ggml.token_type"]
    return [{"content": bytes(toks.parts[ti]).decode("utf-8", "replace"), "id": i}
            for i, (ti, yi) in enumerate(zip(toks.data, types.data)) if int(types.parts[yi][0]) in kinds]


def gguf_vocab(stub_path):
    """(tokens, merges) of the GGUF vocabulary; merges is None for vocabularies without BPE merges."""
    import gguf
    fields = gguf.GGUFReader(stub_path).fields
    def strings(f):
        return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
    merges = fields.get("tokenizer.ggml.merges")
    return strings(fields["tokenizer.ggml.tokens"]), strings(merges) if merges else None


def projector(d):
    for e in d["kv"]:
        if e["key"] in ("clip.projector_type", "clip.vision.projector_type"):
            return coverage.kv_value(e)
    return None


def port(a):
    models = corpus.models()
    main_f, mmproj_f = hf.pick_gguf(a.repo, a.quant)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(os.getcwd(), "out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    split = hf.parts(main_f)
    print(f"[1] header of {main_f}" + (f" (+ {len(split) - 1} more parts)" if len(split) > 1 else "")
          + (f" + {mmproj_f}" if mmproj_f else ""))
    main_name = os.path.basename(main_f)
    dumps = {os.path.basename(p): gguf_header.dump(hf.url(a.repo, p)) for p in split}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_header.dump(hf.url(a.repo, mmproj_f))
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, coverage.published_closures())
    print(f"    {arch}: {100 * s['have']:.0f}% of kernels already published, {100 * s['regen']:.0f}% re-specialized, "
          f"{100 * s['new']:.0f}% new {s['new_units']}")

    overlay = workspace.OVERLAY_OF.get(arch)
    cfg, warns = inspect_dumps(dumps, main_name, overlay, work)
    if cfg is None:
        if s["new_units"]:   # never published: the generator can't read it, and port would stop for these anyway
            print(f"[2] inspect_gguf.py can't read this model ({warns[-1][-150:] if warns else 'no output'})"
                  + "".join(f"\n    stop: port op {u}" for u in s["new_units"]))
            sys.exit("    -> needs an LLM, stopping")
        sys.exit(f"[2] inspect_gguf.py failed: {warns}")
    kit = os.path.join(work, "kit")
    todo = stops(cfg, warns, s["new_units"])
    print(f"[2] config from inspect_gguf.py (overlay {overlay or 'none'})" + "".join(f"\n    stop: {t[:150]}" for t in todo))
    if todo and not a.unvalidated:
        sys.exit("    -> needs an LLM, stopping")
    if todo:
        print("    --unvalidated: building anyway; validate the package on hardware, then `record` it")

    added = added_tokens(os.path.join(work, main_name))
    accepted = [added, added_tokens(os.path.join(work, main_name), (2, 3, 4))]
    tokens, merges = gguf_vocab(os.path.join(work, main_name))
    if not a.tokenizer:
        src, a.tokenizer = hf.find_tokenizer(a.repo, dumps[main_name], accepted, tokens, merges)
        if src:
            print(f"[3] tokenizer.json from {src}")
    if a.tokenizer:
        missing = hf.added_missing(json.load(open(a.tokenizer, encoding="utf-8")), accepted, tokens)
        if missing:
            sys.exit(f"[3] {a.tokenizer}: {len(missing)} GGUF control tokens are not added tokens (first: {missing[0]['content']!r})")
        shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        print("[3] tokenizer.json: the GGUF's control tokens within its ids are added tokens")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        print(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary (serving needs a full tokenizer.json)")

    # packaging (build settings, vision) from the most similar model: published of this arch, else validated of this arch,
    # else published of the same overlay family, else any published model
    val = corpus.validated()
    entries = dict(models, **val)
    for pool in ([k for k, m in models.items() if m["arch"] == arch], [k for k, m in val.items() if m["arch"] == arch],
                 [k for k, m in models.items() if overlay and m.get("overlay") == overlay], list(models)):
        if pool:
            break
    same = {k: corpus.published_config(k) for k in pool}
    sib = max(same, key=lambda k: sum(same[k].get(g) == cfg.get(g) for g in ("hidden", "layers", "heads", "kv_heads", "ffn", "vocab")))
    pcfg = same[sib]
    models = entries
    if mmproj_f and pcfg.get("vision") and any("mmproj" in n.lower() for n in models[sib]["files"]):
        sib_mm = next(n for n in models[sib]["files"] if "mmproj" in n.lower())
        if projector(corpus.header(models[sib]["files"][sib_mm])) == projector(dumps[os.path.basename(mmproj_f)]):
            cfg["vision"] = dict(pcfg["vision"], mmproj=os.path.basename(mmproj_f))
    b = {k: v for k, v in models[sib]["build"].items() if k != "draft_depth"}
    native = cfg.get("context_length")
    if native and b.get("context") and b["context"] > native:   # no longer than this model's own context (llama.cpp's default)
        b["context"] = native
        b["max_tokens"] = min(b.get("max_tokens") or native, native)
        b.pop("pool", None)   # build.py sizes the KV pool for this context
    cfg["model_id"] = model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    print(f"[4] packaging from {sib}: vision={'yes' if 'vision' in cfg else 'no'}, presets {b}, no drafter")

    rc, o = workspace.build(kit, work, cfg, corpus.build_args({"build": b, "model_id": model_id}, slug=slug))
    if rc:
        errs = [ln for ln in o.splitlines() if re.match(r"\w+(Error|Exception|Interrupt)\b", ln)]
        sys.exit("[5] build.py failed: " + (f"{errs[0]}\n" if errs else "") + o.strip()[-600:])
    json.dump({"repo": a.repo, "files": {os.path.basename(p): p for p in split + ([mmproj_f] if mmproj_f else [])},
               "main": main_name, "arch": arch, "overlay": overlay, "model_id": model_id, "build": b, "packaging_from": sib,
               "stops": todo}, open(os.path.join(work, "port.json"), "w", encoding="utf-8"), indent=1)
    got = loom_ir.l0set(os.path.join(work, "pkg", "program"))
    base = loom_ir.l0set(corpus.programs(sib)) if os.path.isdir(corpus.programs(sib)) else {}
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
