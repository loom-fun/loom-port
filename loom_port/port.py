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

from . import coverage, drafters, gguf_header, gguf_tokenizer, hf, loom_ir, serving, support, ui, workspace
from .triage import inspect_dumps, stops

UI = ui.Plain()   # port() picks the real one: a terminal's, or the plain [n] lines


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


def validated_share(got):
    """{"same", "pct", "novel"}: how many of GOT are identical to some validated package, their share of the lines, and the
    names of the others; None without corpus/ (their expected kernels). A report, never an input."""
    from . import corpus
    if not os.path.isdir(corpus.HEADERS):
        return None
    known = corpus.validated_l0()
    same = [h for h in got if h in known]
    lines = sum(v[1] for v in got.values())
    return {"same": len(same), "pct": 100 * sum(got[h][1] for h in same) / max(1, lines),
            "novel": sorted(got[h][0] for h in got if h not in known)}


def compare_validated(got):
    """'N identical to some validated package' when corpus/ is there."""
    v = validated_share(got)
    if v is None:
        return ""
    return (f"; {v['same']} identical to some validated package ({v['pct']:.0f}% "
            f"of lines), {len(v['novel'])} never validated: {v['novel'][:12]}")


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
            UI.info(f"[3] tokenizer.json from {src} (not generated from the GGUF: {why})")
            UI.tag(f"from {src}")
        else:
            UI.info(f"[3] no tokenizer.json: not generated from the GGUF ({why}) and none found on Hugging Face")
            UI.note("no tokenizer.json: not generated from the GGUF and none found on Hugging Face", warn=True)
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
            UI.info(f"[3] tokenizer.json from {src}, not the GGUF's ({rules})\n    warning: {warn}")
            UI.tag(f"from {src}")
            UI.note(warn[:160], warn=True)
            return path if tok is hf_tok else write(tok)
    out = write(tok)
    UI.info(f"[3] tokenizer.json generated from the GGUF ({rules})" + (f": {note}" if note else "")
            + (f"\n    warning: {warn}" if warn else ""))
    UI.tag("generated from the GGUF")
    if note:
        UI.note(note)
    if warn:
        UI.note(warn[:160], warn=True)
    return out


def port(a):
    global UI
    UI = ui.make()
    UI.begin(a.repo)
    ui.run(UI, lambda: _port(a))


def _port(a):
    UI.step("Finding the GGUF")
    serving.device(getattr(a, "gpu", None))
    rev = serving.commit(a.repo, a.revision)   # the headers read and the origins the card records are of one commit
    revs = {a.repo: rev}
    drafter = drafters.lookup(a.repo)
    main_f, mmproj_f = hf.pick_gguf(a.repo, a.quant or (drafter or {}).get("quant") or "Q4_K_M", rev)
    slug = a.repo.replace("/", "-") + "-loom"
    work = os.path.abspath(a.out or os.path.join(os.getcwd(), "out", slug))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    UI.attach(os.path.join(work, "port.log"))

    split = hf.parts(main_f)
    UI.info(f"[1] header of {main_f}" + (f" (+ {len(split) - 1} more parts)" if len(split) > 1 else "")
            + (f" + {mmproj_f}" if mmproj_f else ""))
    UI.ok(os.path.basename(main_f) + (f" (+{len(split) - 1} parts)" if len(split) > 1 else "")
          + (" + vision projector" if mmproj_f else ""))
    UI.step("Reading the header")
    main_name = os.path.basename(main_f)
    dumps = {os.path.basename(p): gguf_header.dump(hf.url(a.repo, p, rev), gguf_header.CACHE) for p in split}
    if mmproj_f:
        dumps[os.path.basename(mmproj_f)] = gguf_header.dump(hf.url(a.repo, mmproj_f, rev), gguf_header.CACHE)
    arch, U = coverage.units(dumps[main_name])
    s = coverage.score(U, support.pool())
    UI.info(f"    {arch}: {100 * s['have']:.0f}% of kernels already validated, {100 * s['regen']:.0f}% re-specialized, "
            f"{100 * s['new']:.0f}% new {s['new_units']}")
    UI.ok(f"{arch} architecture, {dumps[main_name]['size'] / 1e9:.1f} GB of weights")
    UI.coverage(s)

    UI.step("Model config")
    kit = workspace.kit_of(arch)
    header = gguf_header.parsed(dumps[main_name], gguf_header.CACHE)
    if "messages" not in (header.get("tokenizer.chat_template") or ""):
        src, tpl = hf.base_chat_template(a.repo)
        if tpl:
            with open(os.path.join(work, "base_chat_template.jinja"), "w", encoding="utf-8") as f:
                f.write(tpl)
            UI.info(f"[2] the GGUF's chat template reads no messages: {src}'s is the fallback")
            UI.note(f"the GGUF's chat template reads no messages: using {src}'s")
    cfg, warns = inspect_dumps(dumps, main_name, work)
    if cfg is None:
        if s["new_units"]:   # never validated: the generator can't read it, and port would stop for these anyway
            UI.info(f"[2] inspect_gguf.py can't read this model ({warns[-1][-150:] if warns else 'no output'})"
                    + "".join(f"\n    stop: port op {u}" for u in s["new_units"]))
            UI.fail("    -> needs an LLM, stopping", "Needs an LLM-assisted port: the generator can't read this model "
                    "and it has never-validated ops", [f"port op {u}" for u in s["new_units"]])
        UI.fail(f"[2] inspect_gguf.py failed: {warns}", "The generator can't read this model's config")
    todo = stops(cfg, warns, s["new_units"])
    UI.info(f"[2] config from inspect_gguf.py (kit {kit or 'none'})" + "".join(f"\n    stop: {t[:150]}" for t in todo))
    if todo and not a.unvalidated:
        UI.fail("    -> needs an LLM, stopping",
                "Needs an LLM-assisted port: the generator can't be trusted with these yet", [t[:150] for t in todo])
    UI.tag(("nothing needs review" if not todo else f"{len(todo)} item(s) need review")
           + (f", kit {kit}" if kit else ""))
    if todo:
        UI.info("    --unvalidated: building anyway; validate the package on hardware, then `record` it")
        UI.note(f"--unvalidated: building despite {len(todo)} stop(s); validate on hardware, then `record` it", warn=True)

    UI.step("Tokenizer")
    added = added_tokens(header)
    accepted = [added, added_tokens(header, (2, 3, 4))]
    tokens, merges = gguf_vocab(header)
    if not a.tokenizer:
        a.tokenizer = tokenizer(a.repo, dumps[main_name], header, accepted, tokens, merges, work)
    else:
        UI.tag(f"from {a.tokenizer}")
    if a.tokenizer:
        missing = hf.added_missing(json.load(open(a.tokenizer, encoding="utf-8")), accepted, tokens)
        if missing:
            UI.fail(f"[3] {a.tokenizer}: {len(missing)} GGUF control tokens are not added tokens (first: {missing[0]['content']!r})",
                    f"{len(missing)} of the GGUF's control tokens are not added tokens of the tokenizer "
                    f"(first: {missing[0]['content']!r})")
        if os.path.abspath(a.tokenizer) != os.path.join(work, "tokenizer_min.json"):
            shutil.copy(a.tokenizer, os.path.join(work, "tokenizer_min.json"))
        UI.info("[3] tokenizer.json: the GGUF's control tokens within its ids are added tokens")
    else:
        json.dump({"added_tokens": added}, open(os.path.join(work, "tokenizer_min.json"), "w"), separators=(",", ":"))
        UI.info(f"[3] tokenizer_min.json: {len(added)} added tokens from the GGUF vocabulary (serving needs a full tokenizer.json)")

    if mmproj_f:
        UI.step("Vision")
        cfg, note = workspace.vision(work, cfg, a.repo, os.path.basename(mmproj_f))
        UI.info(f"[4] vision: {'yes, ' if 'vision' in cfg else 'no, '}{note}")
        UI.tag(f"{'yes' if 'vision' in cfg else 'no'}, {note}"[:90])
    UI.step("Build settings")
    cfg["model_id"] = model_id = a.repo.split("/")[-1].lower().removesuffix("-gguf")
    drafter_files = drafters.files(drafter) if drafter else []
    for repo, _ in drafter_files:
        revs.setdefault(repo, serving.commit(repo, "main"))
    drev = revs.get   # a drafter shipped in the GGUF repo: at its pinned revision
    if drafter:
        for repo, f in drafter_files:
            gguf_header.write_stub(gguf_header.dump(hf.url(repo, f, drev(repo)), gguf_header.CACHE), os.path.join(work, f), gguf_header.CACHE)
        cfg = drafters.apply(cfg, drafter)
        UI.info(f"[4] drafter: {drafters.describe(drafter)} (measured for {drafter['slug']})")
        spec = f"drafter {drafters.describe(drafter)}"
    else:
        default = "the GGUF MTP block" if cfg.get("mtp") else "none"
        UI.info(f"[4] drafter: build.py's default ({default}), none measured for {a.repo}")
        spec = "MTP drafter (the GGUF's)" if cfg.get("mtp") else "no drafter"
    UI.info(f"[4] build settings: build.py's defaults at the {workspace.build_memory_gib()} GiB budget")
    UI.ok(f"{spec}, {workspace.build_memory_gib()} GiB memory budget")

    UI.step("Building the package")
    rc, o = workspace.build(work, cfg, build_args(model_id, slug=slug))
    if rc:
        errs = [ln for ln in o.splitlines() if re.match(r"\w+(Error|Exception|Interrupt)\b", ln)]
        UI.detail(o)
        UI.fail("[5] build.py failed: " + (f"{errs[0]}\n" if errs else "") + o.strip()[-600:],
                "build.py failed" + (f": {errs[0][:200]}" if errs else ""))
    b = sizing(o)
    json.dump({"repo": a.repo, "revision": rev, "files": {os.path.basename(p): p for p in split + ([mmproj_f] if mmproj_f else [])},
               "main": main_name, "arch": arch, "kit": kit, "model_id": model_id,
               "drafter_files": [{"repo": repo, "file": f, **({"revision": drev(repo)} if drev(repo) != "main" else {})}
                                 for repo, f in drafter_files],
               "build": dict(b, memory_gib=workspace.build_memory_gib()), "stops": todo},
              open(os.path.join(work, "port.json"), "w", encoding="utf-8"), indent=1)
    pkg = os.path.join(work, "pkg")
    got = loom_ir.l0set(os.path.join(pkg, "program"))
    UI.info(f"[5] built {len(got)} kernels/programs, context {b.get('context')}, KV pool {b.get('pool')}{compare_validated(got)}")
    UI.tag(f"{len(got)} kernels/programs" + (f", {b['context']:,} context, {b['pool']:,} KV pool" if b else ""))
    v = validated_share(got)
    if v:
        UI.note(f"{v['same']} identical to a validated package ({v['pct']:.0f}% of lines), "
                f"{len(v['novel'])} never validated (listed in the log)" if v["novel"] else
                f"all identical to validated packages")

    UI.step("Pinning the weights")
    where = {os.path.basename(p): (a.repo, p) for p in split + ([mmproj_f] if mmproj_f else [])}
    where.update({os.path.basename(f): (repo, f) for repo, f in drafter_files})
    params = serving.pin(pkg, where, revs, a.repo)
    UI.tag(f"{sum(params.values()) / 1e9:.1f} GB in {len(params)} file{'s' if len(params) != 1 else ''}, at commit {rev[:7]}")
    if a.weights:
        dst = os.path.join(work, "pkg", "parameter", main_name)
        if os.path.getsize(a.weights) != dumps[main_name]["size"]:
            UI.fail(f"--weights {a.weights}: size differs from the header's file")
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.link(os.path.realpath(a.weights), dst)   # an HF cache snapshot is a relative symlink: link its blob
        except OSError:
            shutil.copy(a.weights, dst)
        UI.info(f"    weights: {dst}")
        UI.note(f"weights linked from {a.weights}")
    UI.info(f"    package: {pkg}")
    UI.ok()
    serve_hint(a, work, params, main_name)


def serve_hint(a, work, params, main_name):
    """[6]: the one command line that serves the package on the --gpu (default Strix Halo), or why there is none."""
    key, name = serving.device(getattr(a, "gpu", None))
    title = a.repo.split("/")[-1].removesuffix("-GGUF").removesuffix("-gguf")
    pkg = os.path.join(work, "pkg")
    with open(os.path.join(work, "pkg", "info.json"), encoding="utf-8") as f:
        qs = (json.load(f)["devices"].get(key) or {}).get("quick_start")
    if not qs:
        UI.info(f"[6] not served on {name}: the model was not sized for it, or does not fit")
        UI.done(title, pkg, f"Not served on {name}: the model was not sized for it, or does not fit")
        return
    if not os.path.exists(os.path.join(work, "pkg", "tokenizer.json")):
        UI.info("[6] not served: the package has no tokenizer.json (pass --tokenizer)")
        UI.done(title, pkg, "Not served: the package has no tokenizer.json (pass --tokenizer)")
        return
    ready = bool(a.weights) and set(params) == {main_name}
    size = sum(params.values()) / 1e9
    UI.info(f"[6] serve it on {name}" + ("" if getattr(a, "gpu", None) else " (--gpu picks another GPU)")
            + ' with Loom 0.2.0 (pip install "hrx-loom[hf]==0.2.0")'
            + ("" if ready else f"; the first run fetches the weights ({size:.1f} GB, or reuses the Hugging Face cache's)")
            + ":\n")
    here = os.path.join(os.getcwd(), "")
    work = os.path.relpath(work) if work.startswith(here) else work   # shorter, and no spaces from the user's folder
    rel_pkg, inst = os.path.join(work, "pkg"), os.path.join(work, serving.INSTALL)
    UI.info(serving.command(rel_pkg, inst, qs, ready))
    UI.done(title, pkg, {"gpu": name, "other_gpu": not getattr(a, "gpu", None), "size": size, "ready": ready,
                         "cmds": serving.commands(rel_pkg, inst, qs, ready)})
