#!/usr/bin/env python3
"""Refresh loom_port/targets.json from loom-skills' rank_models.py: one entry per model, chat LLMs only.

  rank_models.py --top 800 --max-gb 80 --pages 13 --trending-pages 4 -o ranked.json      (loom-skills skills/loom-fleet/scripts;
                                                                         the Hub refuses skip > 3000, so 13 pages is the most)
  targets_refresh.py check ranked.json -o checked.json        every entry's verdict (reads GGUF headers and Hub metadata)
  targets_refresh.py build ranked.json checked.json [-n 500] [-o loom_port/targets.json]
                                                             the first N that pass, in rank order, with what changed

check, per entry in rank order:
  duplicates   a later entry whose Q4_K_M repo, model name (without -GGUF/-BF16/... and letter case), or Q4_K_M file
               (SHA256: mirrors keep the original file) an earlier one has. Of two entries with one file, the source model
               keeps the earlier rank over a repo that only hosts the file.
  exclusions   the Q4_K_M file has size 0 on the Hub; the header is unreadable or has no general.architecture or no chat
               template (or one that never reads the messages: a plain-text prompt format); a non-LLM or drafter
               architecture; or the model doesn't write chat replies:
                 - a classifier or decision model: a classifier/decision head or pooling in the GGUF, decision-model or
                   classification tags or pipelines on the source model or the GGUF repo, a classification problem_type
                 - a non-causal model: GGUF attention.causal = false, a diffusion architecture, an encoder-decoder or
                   masked-LM source architecture
               and REVIEWED_OUT, the review by hand rank_models.py asks for (repos that aren't the chat model they carry).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "loom_port", "generator"))
import chat_probe  # noqa: E402

VARIANT = re.compile(r"(-gguf|-bf16|-fp16|-qat.*|-mobile.*|-unquantized)$", re.I)
NON_LLM_ARCH = {"t5", "t5encoder", "bert", "nomic-bert", "jina-bert-v2", "clip", "ltxv", "wan", "flux", "sd3", "sdxl", "cosmos",
                "lumina2", "kimodo-llm2vec", "mert2", "acestep-lm", "audiocpp", "controlvector", "gemma-embedding", "deberta",
                "seedvr", "clef"}
DRAFTER_ARCH = {"dflash", "eagle", "eagle3", "medusa"}
# not feature-extraction or reward-model: the Hub puts them on generative VLM/OCR models (AutoModel) and on chat models
# trained against a reward model; a real encoder or reward model shows in its architecture or GGUF head instead
DECISION_TAGS = {"decision-model", "typed-decisions", "classification", "text-classification", "token-classification",
                 "correctness-decision", "image-text-to-typed-output", "sentence-similarity", "fill-mask",
                 "zero-shot-classification"}
NONCHAT_PIPES = {"text-classification", "token-classification", "feature-extraction", "sentence-similarity", "fill-mask",
                 "zero-shot-classification", "text-ranking", "image-classification"}
GEN_PIPES = {"text-to-image", "image-to-image", "text-to-video", "image-to-video", "text-to-3d", "image-to-3d", "text-to-speech",
             "text-to-audio", "audio-to-audio", "automatic-speech-recognition"}
BAD_ARCH_CFG = re.compile(r"ForSequenceClassification|ForTokenClassification|ForMaskedLM|ForBlockDiffusion|Diffusion|"
                          r"EncoderDecoder|ForQuestionAnswering|^D1Model$|Encoder$|ForRewardModel", re.I)
REVIEW_TAGS = {"comfyui", "diffusers", "text-encoder", "decision", "embedding", "embeddings", "reranker", "rerank"}
REVIEWED_OUT = {
    "calcuis/pig-encoder": "a text encoder for image/video generators (llava_llama3_encoder), not a chat model",
    "koboldcpp/imgmodel": "an image-generation bundle; its Qwen3-VL GGUF is the text encoder of SeFi-Image",
    "DeepBeepMeep/3D": "a WanGP asset bundle (video/3D generation app), not a chat model repo",
    "twinkapp/mobileai": "an app's mirror of third-party GGUFs (a user's uncensored Gemma-3-1B finetune)",
}
# decision adapters on a chat model: it still writes natural-language replies
REVIEWED_IN = {"ibm-granite/granite-switch-4.1-8b": "a chat LLM with optional decision adapters (natural-language replies by default)"}


def name_key(model):
    return VARIANT.sub("", model.split("/", 1)[1]).lower().replace("_", "-")


def gguf_reasons(g):
    """Why the GGUF header g (gguf_file.GGUF) is not a convertible chat LLM ([] when it is)."""
    reasons = []
    if g.size == 0:
        reasons.append("0-byte file")
    arch = g.get("general.architecture")
    if not arch:
        reasons.append("no general.architecture")
    elif arch in DRAFTER_ARCH:
        reasons.append(f"drafter architecture {arch}")
    elif arch in NON_LLM_ARCH or "diffusion" in arch:
        reasons.append(f"non-LLM architecture {arch}")
    template = (g.get("tokenizer.chat_template", "", errors="replace") or "").strip()
    if not template:
        reasons.append(f"no chat template ({arch})")
    elif not chat_probe.reads_messages(template):
        reasons.append(f"no chat template: tokenizer.chat_template never reads the messages ({arch})")
    keys = list(g.keys())
    if any(k.endswith(".attention.causal") and g.get(k) is False for k in keys):
        reasons.append("non-causal (GGUF attention.causal = false)")
    head = [k for k in keys if re.search(r"\.(pooling_type|classifier\.|decision\.)", k) or k.startswith(("diffusion.", "classifier."))]
    head += sorted({t.name.split(".")[0] + "." for t in g.tensors if t.name.startswith(("cls.", "decision.", "classifier", "score."))})
    if head:
        reasons.append("classifier/decision head in GGUF: " + ", ".join(head[:3]))
    return reasons


def hub_reasons(api, model, q4_repo):
    """(reasons, flags) from the Hub metadata of the source model and the GGUF repo, and the source's config.json."""
    from huggingface_hub import hf_hub_download
    reasons, flags = [], []
    for repo in dict.fromkeys([model, q4_repo]):
        try:
            i = api.model_info(repo, expand=["pipeline_tag", "tags"])
            pipe, tags = i.pipeline_tag, set(i.tags or [])
        except Exception:  # noqa: BLE001
            pipe, tags = None, set()
        if tags & DECISION_TAGS:
            reasons.append(f"{repo} tagged {', '.join(sorted(tags & DECISION_TAGS))}")
        if pipe in NONCHAT_PIPES:
            reasons.append(f"{repo} pipeline {pipe}")
        if pipe in GEN_PIPES:
            flags.append(f"{repo} pipeline {pipe}")
        if tags & REVIEW_TAGS:
            flags.append(f"{repo} tags {sorted(tags & REVIEW_TAGS)}")
    try:
        cfg = json.load(open(hf_hub_download(model, "config.json"), encoding="utf-8"))
    except Exception:  # noqa: BLE001
        cfg = {}
    archs = cfg.get("architectures") or []
    if any(BAD_ARCH_CFG.search(a) for a in archs):
        reasons.append(f"source architecture {archs[0]}")
    if cfg.get("problem_type"):
        reasons.append(f"source problem_type {cfg['problem_type']}")
    if cfg.get("is_encoder_decoder"):
        reasons.append("source is encoder-decoder")
    return reasons, flags


def check_one(api, e):
    from loom_port import hf
    from loom_port.generator import gguf_file
    try:
        main, _ = hf.pick_gguf(e["q4_repo"], "Q4_K_M")
    except BaseException as ex:   # noqa: BLE001  pick_gguf sys.exit()s when the repo has no such file
        return {"reasons": [f"no Q4_K_M file ({str(ex)[:80]})"], "flags": []}
    try:
        g = gguf_file.read(hf.url(e["q4_repo"], main))
    except Exception as ex:  # noqa: BLE001
        return {"main": main, "reasons": [f"header unreadable: {type(ex).__name__}: {str(ex)[:100]}"], "flags": []}
    try:
        info = api.get_paths_info(e["q4_repo"], [main])[0]
        sha = info.lfs.sha256 if info.lfs else None
    except Exception:  # noqa: BLE001
        sha = None
    reasons = (["review: " + REVIEWED_OUT[e["model"]]] if e["model"] in REVIEWED_OUT else []) + gguf_reasons(g)
    more, flags = hub_reasons(api, e["model"], e["q4_repo"])
    reasons += more
    if re.search(r"encoder|embed|rerank|text.?enc", os.path.basename(main), re.I):
        flags.append(f"file name {os.path.basename(main)}")
    if e["model"] in REVIEWED_IN:
        flags += [f"kept by review ({REVIEWED_IN[e['model']]}): {r}" for r in reasons]
        reasons = []
    return {"main": main, "sha256": sha, "arch": g.get("general.architecture"), "reasons": reasons, "flags": flags}


def dedupe_names(rows):
    """Mark (in rank order) entries whose Q4_K_M repo or model name an earlier entry has."""
    seen_repo, seen_name = {}, {}
    for r in rows:
        k1, k2 = r["q4_repo"].lower(), name_key(r["model"])
        if k1 in seen_repo:
            r.update(duplicate_of=seen_repo[k1], dup_by="q4_repo")
        elif k2 in seen_name:
            r.update(duplicate_of=seen_name[k2], dup_by="name")
        else:
            seen_repo[k1] = seen_name[k2] = r["model"]


def dedupe_files(rows):
    """Mark passing entries whose Q4_K_M file (sha256) an earlier one has. A repo that only hosts the file (its model is the
    GGUF repo itself) gives its rank to the source model with the same file."""
    seen = {}
    for r in rows:
        if "duplicate_of" in r or r.get("reasons") or not r.get("sha256"):
            continue
        first = seen.get(r["sha256"])
        if first is None:
            seen[r["sha256"]] = r
        elif first["model"] == first["q4_repo"] and r["model"] != r["q4_repo"]:
            a, b = dict(first), dict(r)
            first.clear()
            first.update(b, rank=a["rank"], rate=a.get("rate"))
            r.clear()
            r.update(a, rank=b["rank"], rate=b.get("rate"), duplicate_of=b["model"], dup_by="sha256")
        else:
            r.update(duplicate_of=first["model"], dup_by="sha256")


def cmd_check(a):
    from huggingface_hub import HfApi
    api = HfApi()
    rows = [{k: m.get(k) for k in ("rank", "model", "q4_repo", "arch", "params_b", "q4_gb", "rate", "derived_from")}
            for m in json.load(open(a.ranked, encoding="utf-8"))["models"]]
    dedupe_names(rows)
    todo = [r for r in rows if "duplicate_of" not in r]
    with cf.ThreadPoolExecutor(16) as ex:
        for r, res in zip(todo, ex.map(lambda e: check_one(api, e), todo)):
            r.update({k: v for k, v in res.items() if v is not None or k != "arch"})
    dedupe_files(rows)
    json.dump({"models": rows}, open(a.o, "w", encoding="utf-8"), indent=1)
    dup = sum("duplicate_of" in r for r in rows)
    bad = sum(bool(r.get("reasons")) for r in rows if "duplicate_of" not in r)
    print(f"{len(rows)} ranked: {dup} duplicates, {bad} excluded, {len(rows) - dup - bad} pass")
    for r in rows:
        if r.get("flags") and not r.get("reasons") and "duplicate_of" not in r:
            print(f"  review: #{r['rank']} {r['model']}: {r['flags']}")


def cmd_build(a):
    ranked = json.load(open(a.ranked, encoding="utf-8"))
    rows = json.load(open(a.checked, encoding="utf-8"))["models"]
    old = json.load(open(a.o, encoding="utf-8")) if os.path.exists(a.o) else {"models": []}
    by_repo = {m["q4_repo"].lower(): m for m in old["models"]}
    by_name = {}
    for m in old["models"]:
        by_name.setdefault(name_key(m["model"]), m)
    keep = [r for r in rows if not r.get("reasons") and "duplicate_of" not in r][:a.n]
    cut = keep[-1]["rank"]
    models = []
    for i, r in enumerate(keep, 1):
        m = {"rank": i, "model": r["model"], "q4_repo": r["q4_repo"], "arch": r.get("arch"), "params_b": r.get("params_b"),
             "q4_gb": r.get("q4_gb"), "ranked": r["rank"]}
        if r.get("derived_from"):
            m["derived_from"] = r["derived_from"]
        o = by_repo.get(r["q4_repo"].lower()) or by_name.get(name_key(r["model"]))
        if o:
            m["prev_rank"] = o["rank"]
        models.append(m)
    removed = [{"ranked": r["rank"], "model": r["model"], "q4_repo": r["q4_repo"], "reason": "; ".join(r["reasons"][:2])}
               for r in rows if r.get("reasons") and "duplicate_of" not in r and r["rank"] <= cut]
    dups = [{"ranked": r["rank"], "model": r["model"], "q4_repo": r["q4_repo"], "duplicate_of": r["duplicate_of"], "by": r["dup_by"]}
            for r in rows if "duplicate_of" in r and r["rank"] <= cut]
    out = {
        "about": "The target set: the popular Hugging Face models loom-port aims to cover, one entry per model. port is run on "
                 "each model's q4_repo (Q4_K_M) by .github/workflows/report.yml.",
        "generated": ranked["generated"], "max_gb": ranked["max_gb"],
        "selection": {
            "summary": f"The {len(models)} most-used chat LLMs on the Hugging Face Hub with a plain Q4_K_M GGUF that fits a 128 GB "
                       "machine, one entry per model, after excluding entries that are not convertible chat models (see exclusions).",
            "ranking": "loom-fun/loom-skills skills/loom-fleet/scripts/rank_models.py --top 800 --max-gb 80 --pages 13 "
                       "--trending-pages 4: GGUF downloads per day since the model's first GGUF (at most 30 days); LLM pipelines "
                       "only; first-party models (or an organization's product on another base); no abliterated/merge/distill/"
                       "base/embedding/... names. 'ranked' is the entry's rank there.",
            "size_limit": "the Q4_K_M (all its files) is at most 80 GB (1e9 bytes), so it fits a 128 GB machine",
            "duplicates": "a later entry is dropped when its Q4_K_M repo, its model name without -GGUF/-BF16/... suffixes, or its "
                          "Q4_K_M file's SHA256 matches an earlier one ('duplicates')",
            "exclusions": [
                "the Q4_K_M file loom-port converts (hf.pick_gguf, with every split part) has size 0 on the Hub",
                "its GGUF header has no general.architecture (or can't be read: big-endian)",
                "its GGUF header has no (or an empty) tokenizer.chat_template",
                "its architecture is a known non-LLM (encoders, image/video/audio generators: e.g. sdxl, cosmos, lumina2, "
                "kimodo-llm2vec) or a speculative-decoding drafter (dflash, eagle, eagle3, medusa)",
                "it doesn't write chat replies: a classifier or decision model (a classifier/decision head or pooling in the GGUF; "
                "decision-model/classification tags, pipelines or problem_type on the source model) or a non-causal model "
                "(GGUF attention.causal = false, a diffusion architecture, an encoder-decoder or masked-LM source)",
                "the review by hand: a repo that is not the chat model it carries (text encoders and asset bundles of "
                "image/video apps)"],
            "tool": ".github/scripts/targets_refresh.py",
        },
        "quant": "Q4_K_M", "models": models, "removed": removed, "duplicates": dups,
    }
    if old["models"] and not a.quiet:
        new_keys = {m["q4_repo"].lower() for m in models} | {name_key(m["model"]) for m in models}
        gone = [m for m in old["models"] if m["q4_repo"].lower() not in new_keys and name_key(m["model"]) not in new_keys]
        print(f"{len(models)} models (ranked 1-{cut}: {len(dups)} duplicates, {len(removed)} excluded); "
              f"{sum('prev_rank' in m for m in models)} were in the old list, {sum('prev_rank' not in m for m in models)} are new, "
              f"{len(gone)} old entries left")
    with open(a.o, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("ranked")
    c.add_argument("-o", required=True)
    b = sub.add_parser("build")
    b.add_argument("ranked")
    b.add_argument("checked")
    b.add_argument("-n", type=int, default=500)
    b.add_argument("-o", default=os.path.join(ROOT, "loom_port", "targets.json"))
    b.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    {"check": cmd_check, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
