"""`port ORG/REPO`: build the Loom package of a Hugging Face GGUF with the generator alone, no LLM. Stops when unsure.

Every input is the model's own (its GGUF and mmproj headers, its tokenizer) or the generator's (loom_port/generator,
catalogs/, choices/, support.json, drafters.json): no published package is read. The build settings are build.py's
defaults for the model at the default device's memory budget (choices/device/.../device.json build_memory_gib), and
the drafter is the one drafters.json records for the GGUF repo (else build.py's default)."""
import json
import os
import re
import shutil
import sys

from . import coverage, drafters, gguf_header, gguf_tokenizer, hf, loom_ir, serving, support, workspace
from .triage import inspect_dumps, stops


def _header(src):
    """A gguf_file.GGUF: src itself, or the parsed header of the GGUF (or header-only stub) at path src."""
    return gguf_header.gguf_file.read(src) if isinstance(src, str) else src


def added_tokens(src, kinds=(3, 4)):
    """tokenizer.json's added_tokens as the programs use them: control + user-defined tokens of the GGUF vocabulary
    (kinds: GGUF token types; 2 adds the unknown token, which SentencePiece tokenizer.json files list too).
    src: a GGUF path or a parsed header (gguf_file.GGUF)."""
    g = _header(src)
    toks, types = g.strings("tokenizer.ggml.tokens", "replace"), g.get("tokenizer.ggml.token_type")
    return [{"content": t, "id": i} for i, (t, y) in enumerate(zip(toks, types)) if y in kinds]


def gguf_vocab(src):
    """(tokens, merges) of the GGUF vocabulary; merges is None for vocabularies without BPE merges."""
    g = _header(src)
    merges = g.strings("tokenizer.ggml.merges", "replace") if "tokenizer.ggml.merges" in g else None
    return g.strings("tokenizer.ggml.tokens", "replace"), merges


def build_args(model_id, slug=None):
    """build.py's command line: tokenizer_min.json in the work dir; context, pool and prefill are build.py's defaults."""
    return (["--slug", slug] if slug else []) + ["--tokenizer", "tokenizer_min.json", "--model-id", model_id,
                                                 "--memory-gib", "auto"]


def sizing(out):
    """build.py's "context N tokens (native M), KV pool P positions" line -> {"context", "pool"}."""
    m = re.search(r"context (\d+) tokens \(native \d+\), KV pool (\d+)", out)
    return {"context": int(m.group(1)), "pool": int(m.group(2))} if m else {}


def compare_validated(got):
    """'N identical to some validated package' when corpus/ (their expected kernels) is there: a report, never an input."""
    from . import corpus
    if not os.path.isdir(corpus.HEADERS):
        return ""
    known = corpus.validated_l0()
    same = [h for h in got if h in known]
    novel = sorted(got[h][0] for h in got if h not in known)
    lines = sum(v[1] for v in got.values())
    return (f"; {len(same)} identical to some validated package ({100 * sum(got[h][1] for h in same) / max(1, lines):.0f}% "
            f"of lines), {len(novel)} never validated: {novel[:12]}")


def tokenizer(repo, d, header, accepted, tokens, merges, work):
    """The tokenizer.json port builds with: generated from the GGUF (gguf_tokenizer), cross-checked against the HF one
    hf.find_tokenizer finds, gguf_tokenizer.pick deciding (with a warning) when they disagree; the HF one when the GGUF's
    can't be generated. -> its path, or None when there is neither."""
    gen, why, gaps = gguf_tokenizer.generate(header)
    src, path = hf.find_tokenizer(repo, d, accepted, tokens, merges)
    hf_tok = json.load(open(path, encoding="utf-8")) if path else None
    rules = f"llama.cpp {gguf_tokenizer.table()['commit'][:7]}"

    def write(tok):
        out = os.path.join(work, "tokenizer_min.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(tok, f, ensure_ascii=False, separators=(",", ":"))
        return out
    if gen is None:
        if src:
            print(f"[3] tokenizer.json from {src} (not generated from the GGUF: {why})")
        else:
            print(f"[3] no tokenizer.json: not generated from the GGUF ({why}) and none found on Hugging Face")
        return path
    if hf_tok is None:
        tok, note, warn = gen, "no Hugging Face tokenizer.json to cross-check", None
        if gaps:
            warn = f"the GGUF has no {', '.join(gaps)}: llama.cpp's default is used"
        if gguf_tokenizer.lookahead(gen):
            warn = "the generated regex has a lookahead (?=...), which loom-serve does not parse"
    else:
        tok, which, note, warn = gguf_tokenizer.pick(gen, gaps, hf_tok, src)
        if which == "hf":
            print(f"[3] tokenizer.json from {src}, not the GGUF's ({rules})\n    warning: {warn}")
            return path if tok is hf_tok else write(tok)
    out = write(tok)
    print(f"[3] tokenizer.json generated from the GGUF ({rules})" + (f": {note}" if note else "")
          + (f"\n    warning: {warn}" if warn else ""))
    return out


def port(a):
    serving.device(getattr(a, "gpu", None))
    rev = serving.commit(a.repo, a.revision)   # the headers read and the origins the card records are of one commit
    revs = {a.repo: rev}
    drafter = drafters.lookup(a.repo)
    main_f, mmproj_f = hf.pick_gguf(a.repo, a.quant or (drafter or {}).get("quant") or "Q4_K_M", rev)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(os.getcwd(), "out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)

    split = hf.parts(main_f)
    print(f"[1] header of {main_f}" + (f" (+ {len(split) - 1} more parts)" if len(split) > 1 else "")
          + (f" + {mmproj_f}" if mmproj_f else ""))
    main_name = os.path.basename(main_f)
    dumps = {os.path.basename(p): gguf_header.dump(hf.url(a.repo, p, rev), gguf_header.CACHE) for p in split}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_header.dump(hf.url(a.repo, mmproj_f, rev), gguf_header.CACHE)
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, support.pool())
    print(f"    {arch}: {100 * s['have']:.0f}% of kernels already validated, {100 * s['regen']:.0f}% re-specialized, "
          f"{100 * s['new']:.0f}% new {s['new_units']}")

    kit = workspace.kit_of(arch)
    header = gguf_header.parsed(dumps[main_name], gguf_header.CACHE)
    if "messages" not in (header.get("tokenizer.chat_template") or ""):
        src, tpl = hf.base_chat_template(a.repo)
        if tpl:
            with open(os.path.join(work, "base_chat_template.jinja"), "w", encoding="utf-8") as f:
                f.write(tpl)
            print(f"[2] the GGUF's chat template reads no messages: {src}'s is the fallback")
    cfg, warns = inspect_dumps(dumps, main_name, work)
    if cfg is None:
        if s["new_units"]:   # never validated: the generator can't read it, and port would stop for these anyway
            print(f"[2] inspect_gguf.py can't read this model ({warns[-1][-150:] if warns else 'no output'})"
                  + "".join(f"\n    stop: port op {u}" for u in s["new_units"]))
            sys.exit("    -> needs an LLM, stopping")
        sys.exit(f"[2] inspect_gguf.py failed: {warns}")
    todo = stops(cfg, warns, s["new_units"])
    print(f"[2] config from inspect_gguf.py (kit {kit or 'none'})" + "".join(f"\n    stop: {t[:150]}" for t in todo))
    if todo and not a.unvalidated:
        sys.exit("    -> needs an LLM, stopping")
    if todo:
        print("    --unvalidated: building anyway; validate the package on hardware, then `record` it")

    added = added_tokens(header)
    accepted = [added, added_tokens(header, (2, 3, 4))]
    tokens, merges = gguf_vocab(header)
    if not a.tokenizer:
        a.tokenizer = tokenizer(a.repo, dumps[main_name], header, accepted, tokens, merges, work)
    if a.tokenizer:
        missing = hf.added_missing(json.load(open(a.tokenizer, encoding="utf-8")), accepted, tokens)
        if missing:
            sys.exit(f"[3] {a.tokenizer}: {len(missing)} GGUF control tokens are not added tokens (first: {missing[0]['content']!r})")
        if os.path.abspath(a.tokenizer) != os.path.join(work, "tokenizer_min.json"):
            shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        print("[3] tokenizer.json: the GGUF's control tokens within its ids are added tokens")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        print(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary (serving needs a full tokenizer.json)")

    if mmproj_f:
        cfg, note = workspace.vision(work, cfg, a.repo, os.path.basename(mmproj_f))
        print(f"[4] vision: {'yes, ' if 'vision' in cfg else 'no, '}{note}")
    cfg["model_id"] = model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    drafter_files = drafters.files(drafter) if drafter else []
    for repo, _ in drafter_files:
        revs.setdefault(repo, serving.commit(repo, "main"))
    drev = revs.get   # a drafter shipped in the GGUF repo: at its pinned revision
    if drafter:
        for repo, f in drafter_files:
            gguf_header.write_stub(gguf_header.dump(hf.url(repo, f, drev(repo)), gguf_header.CACHE), os.path.join(work, f), gguf_header.CACHE)
        cfg = drafters.apply(cfg, drafter)
        print(f"[4] drafter: {drafters.describe(drafter)} (measured for {drafter['slug']})")
    else:
        print(f"[4] drafter: build.py's default ({'the GGUF MTP block' if cfg.get('mtp') else 'none'}), none measured for {a.repo}")
    print(f"[4] build settings: build.py's defaults at the {workspace.build_memory_gib()} GiB budget")

    rc, o = workspace.build(work, cfg, build_args(model_id, slug=slug))
    if rc:
        errs = [ln for ln in o.splitlines() if re.match(r"\w+(Error|Exception|Interrupt)\b", ln)]
        sys.exit("[5] build.py failed: " + (f"{errs[0]}\n" if errs else "") + o.strip()[-600:])
    b = sizing(o)
    json.dump({"repo": a.repo, "revision": rev, "files": {os.path.basename(p): p for p in split + ([mmproj_f] if mmproj_f else [])},
               "main": main_name, "arch": arch, "kit": kit, "model_id": model_id,
               "drafter_files": [{"repo": repo, "file": f, **({"revision": drev(repo)} if drev(repo) != "main" else {})}
                                 for repo, f in drafter_files],
               "build": dict(b, memory_gib=workspace.build_memory_gib()), "stops": todo},
              open(os.path.join(work, "port.json"), "w", encoding="utf-8"), indent=1)
    pkg = os.path.join(work, "pkg")
    got = loom_ir.l0set(os.path.join(pkg, "program"))
    print(f"[5] built {len(got)} kernels/programs, context {b.get('context')}, KV pool {b.get('pool')}{compare_validated(got)}")
    where = {os.path.basename(p): (a.repo, p) for p in split + ([mmproj_f] if mmproj_f else [])}
    where.update({os.path.basename(f): (repo, f) for repo, f in drafter_files})
    params = serving.pin(pkg, where, revs, a.repo)
    if a.weights:
        dst = os.path.join(work, "pkg", "parameter", main_name)
        if os.path.getsize(a.weights) != dumps[main_name]["size"]:
            sys.exit(f"--weights {a.weights}: size differs from the header's file")
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(os.path.realpath(a.weights), dst)   # an HF cache snapshot is a relative symlink: link its blob
        except OSError:
            shutil.copy(a.weights, dst)
        print(f"    weights: {dst}")
    print(f"    package: {pkg}")
    serve_hint(a, work, params, main_name)


def serve_hint(a, work, params, main_name):
    """[6]: the one command line that serves the package on the --gpu (default Strix Halo), or why there is none."""
    key, name = serving.device(getattr(a, "gpu", None))
    with open(os.path.join(work, "pkg", "info.json"), encoding="utf-8") as f:
        qs = (json.load(f)["devices"].get(key) or {}).get("quick_start")
    if not qs:
        print(f"[6] not served on {name}: the model was not sized for it, or does not fit")
        return
    if not os.path.exists(os.path.join(work, "pkg", "tokenizer.json")):
        print("[6] not served: the package has no tokenizer.json (pass --tokenizer)")
        return
    ready = bool(a.weights) and set(params) == {main_name}
    size = sum(params.values()) / 1e9
    print(f"[6] serve it on {name}" + ("" if getattr(a, "gpu", None) else " (--gpu picks another GPU)")
          + ' with Loom 0.2.0 (pip install "hrx-loom[hf]==0.2.0")'
          + ("" if ready else f"; the first run fetches the weights ({size:.1f} GB, or reuses the Hugging Face cache's)")
          + ":\n")
    here = os.path.join(os.getcwd(), "")
    work = os.path.relpath(work) if work.startswith(here) else work   # shorter, and no spaces from the user's folder
    print(serving.command(os.path.join(work, "pkg"), os.path.join(work, serving.INSTALL), qs, ready))
