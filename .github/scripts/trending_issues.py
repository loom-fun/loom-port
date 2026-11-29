#!/usr/bin/env python3
"""Open one issue per chat LLM that enters the top N of the Hugging Face trending list and loom-next doesn't support yet.

  trending_issues.py [--top 20] [--skills LOOM_SKILLS] [--dry-run]

  rank        the Hub's trending list (sort=trendingScore), the first N repos of every kind
  model       each repo maps to its source model through its base_model:quantized / adapter tags (a GGUF mirror or a LoRA
              is the model it was made from), so the trending repos of one model give one issue; a fine-tune is a model of
              its own (an instruct model is not its base, and a fine-tune can bring a new weight format)
  chat LLMs   the repo's pipeline, or the first one up its base_model chain when it has none, is one of rank_models.py's
              LLM pipelines
  supported   no issue for a model in the reference set (loom_next/support.json) or one the last coverage run ported
              (loom_next/targets.json without the not-ported models of docs/assets/report-data.js)
  repeated    every issue carries a `loom-trending: MODEL` marker; a model with an issue, open or closed, never gets
              another (matched on the model id and on its name without org, -GGUF/-BF16/... suffixes and letter case)
  in scope    the target set's criteria (loom_next/targets.json "selection"), only its popularity rank left out:
              rank_models.py's (loom-skills, --skills) name exclusions, LLM pipeline and provenance (the publisher's own model,
              or an organization's on another base), a plain (non-UD) Q4_K_M found in its repo order whose files are at most
              targets.json's max_gb, then targets_refresh.py check's exclusions on that GGUF. A model out of scope gets no
              issue and no marker, so it is looked at again the next night (a Q4_K_M uploaded since, for one)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
HUB = "https://huggingface.co"
LINEAGE = re.compile(r"^base_model:(quantized|adapter|finetune):(.+)$")
VARIANT = re.compile(r"(-gguf|-bf16|-fp16|-qat.*|-mobile.*|-unquantized)$", re.I)
LABEL = "new-model"
MARKER = re.compile(r"<!--\s*loom-trending:\s*(\S+)\s*-->")


def name_key(model):
    return VARIANT.sub("", model.split("/", 1)[-1]).lower().replace("_", "-")


def hub_get(path, **params):
    url = f"{HUB}/api/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(url, headers={"User-Agent": "loom-next-trending"})
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


_info = {}


def model_info(repo):
    if repo not in _info:
        try:
            _info[repo] = hub_get(f"models/{repo}", **{"expand[]": ["pipeline_tag", "tags", "createdAt", "cardData",
                                                                    "safetensors", "gguf"]})
        except Exception as ex:  # noqa: BLE001  a gated or deleted parent ends the walk
            print(f"  {repo}: {type(ex).__name__}: {ex}", file=sys.stderr)
            _info[repo] = {"id": repo}
    return _info[repo]


def parent(info, kinds):
    """The single model info was made from by one of kinds (None for a source model or a merge of several)."""
    ps = {m.group(2) for t in info.get("tags") or [] if (m := LINEAGE.match(t)) and m.group(1) in kinds}
    return ps.pop() if len(ps) == 1 else None


def walk(repo, kinds):
    """(model id, its info) at the top of repo's base_model chain through kinds."""
    seen, cur = {repo}, repo
    while (p := parent(model_info(cur), kinds)) and p not in seen and len(seen) < 6:
        seen.add(p)
        cur = p
    return cur, model_info(cur)


def pipeline(repo):
    """repo's pipeline, or the first one up its whole base_model chain (fine-tunes included) when it has none."""
    seen, cur = set(), repo
    while cur and cur not in seen and len(seen) < 6:
        seen.add(cur)
        info = model_info(cur)
        if info.get("pipeline_tag"):
            return info["pipeline_tag"]
        cur = parent(info, {"quantized", "adapter", "finetune"})
    return None


def criteria(skills):
    """(rank_models, targets_refresh): the modules that select the target set, loom-skills' one from the checkout skills."""
    d = os.path.join(skills, "skills", "loom-fleet", "scripts")
    if not os.path.exists(os.path.join(d, "rank_models.py")):
        sys.exit(f"no rank_models.py in {d}: --skills (or LOOM_SKILLS) is a loom-skills checkout")
    sys.path[:0] = [d, HERE]
    import rank_models
    import targets_refresh
    return rank_models, targets_refresh


def q4(rm, model, hits):
    """(repo, files, GB) of model's plain Q4_K_M the way rank_models.py's q4 finds it: ggml-org, unsloth, bartowski,
    lmstudio-community, the publisher's own GGUF repo, then the GGUF repos that quantize model (named after it)."""
    org, name = model.split("/", 1)
    base = rm.VARIANT.sub("", name)
    short = base.lower()[:12]
    quants = rm.get(f"{HUB}/api/models?" + urllib.parse.urlencode(
        [("filter", "gguf"), ("filter", f"base_model:quantized:{model}"), ("sort", "downloads"), ("limit", 50)])) or []
    counted = [r for r in [m["id"] for m in quants] + [h["id"] for h in hits if "gguf" in (h.get("tags") or [])]
               if short in r.lower().replace("_", "-")]
    cands = [f"{p}/{base}-GGUF" for p in rm.PREFER] + [f"bartowski/{org}_{base}-GGUF", f"{org}/{base}-GGUF"]
    for repo in dict.fromkeys(cands + counted):
        tree = rm.get(f"{HUB}/api/models/{repo}/tree/main?recursive=1")
        if not tree:
            continue
        files = [f for f in tree if f.get("type") == "file" and f["path"].endswith(".gguf")
                 and re.search(r"(?<!UD-)Q4_K_M", f["path"], re.I)
                 and not re.search(r"mmproj|dflash|mtp|draft", f["path"], re.I)]
        if files:
            return repo, sorted(f["path"] for f in files), round(sum(f["size"] for f in files) / 1e9, 1)
    return None, None, None


def params_b(info, hits):
    """The model's parameter count in billions (safetensors, else a GGUF's header total), or None."""
    for i in [info] + hits:
        if n := (i.get("safetensors") or {}).get("total") or (i.get("gguf") or {}).get("total"):
            return round(n / 1e9, 1)
    return None


def scope(rm, tr, api, max_gb, model, info, hits):
    """(entry, None) when model meets the target set's criteria, else (None, why not). entry: q4_repo, q4_gb, ..."""
    org, name = model.split("/", 1)
    if m := re.search(rm.EXCLUDE, name, re.I):
        return None, f"name matches rank_models.py's exclusions ({m.group(0)!r})"
    if info.get("pipeline_tag") not in rm.LLM_PIPES:
        return None, f"source pipeline {info['pipeline_tag']}"
    bm, derived = rm.base_of(info.get("cardData"), any_form=True), None
    if bm is not None and not ("/" in bm and bm.split("/")[0].lower() == org.lower()):
        if rm.get(f"{HUB}/api/organizations/{org}/overview") is None:
            return None, f"a user's derivative of {bm}, not an organization's model"
        derived = bm
    p = params_b(info, hits)
    if p and p * 4.85 / 8 > max_gb * 1.1:
        return None, f"{p}B parameters: a Q4_K_M is about {round(p * 4.85 / 8)} GB, over {max_gb:g} GB"
    repo, files, gb = q4(rm, model, hits)
    if not repo:
        return None, "no plain Q4_K_M GGUF on the Hub yet"
    if gb > max_gb:
        return None, f"Q4_K_M {repo} is {gb} GB, over {max_gb:g} GB"
    res = tr.check_one(api, {"model": model, "q4_repo": repo})
    if res["reasons"]:
        return None, f"excluded by targets_refresh.py check ({repo}): {'; '.join(res['reasons'][:2])}"
    return {"q4_repo": repo, "q4_files": files, "q4_gb": gb, "params_b": p, "arch": res.get("arch"),
            "derived_from": derived, "flags": res.get("flags") or []}, None


def supported():
    """{model id or name key: why} for the models loom-next already supports."""
    out = {}
    for name, m in json.load(open(os.path.join(ROOT, "loom_next", "support.json"), encoding="utf-8"))["models"].items():
        repos = {f["repo"] for f in m.get("files", {}).values() if f.get("repo")} | {m.get("evidence", {}).get("repo")}
        for r in filter(None, repos):
            out[r.lower()] = out[name_key(r)] = f"in the reference set ({name})"
    data = os.path.join(ROOT, "docs", "assets", "report-data.js")
    try:
        s = open(data, encoding="utf-8").read()
        cov = json.loads(s[s.index("{"):s.rindex("}") + 1])["coverage"]["data"]
        not_ported = {m["model"] for m in cov["not_ported_models"]}
    except Exception as ex:  # noqa: BLE001  no coverage data: only the reference set counts as supported
        print(f"no coverage data ({type(ex).__name__}: {ex}): only the reference set counts as supported", file=sys.stderr)
        return out
    for m in json.load(open(os.path.join(ROOT, "loom_next", "targets.json"), encoding="utf-8"))["models"]:
        if m["model"] not in not_ported:
            why = f"ported by the coverage run (target set rank {m['rank']})"
            for k in (m["model"].lower(), m["q4_repo"].lower(), name_key(m["model"])):
                out.setdefault(k, why)
    return out


def coverage_status(model):
    """What the target set and the last coverage run say about model, for the issue body."""
    try:
        targets = {name_key(m["model"]): m for m in
                   json.load(open(os.path.join(ROOT, "loom_next", "targets.json"), encoding="utf-8"))["models"]}
        s = open(os.path.join(ROOT, "docs", "assets", "report-data.js"), encoding="utf-8").read()
        np = {name_key(m["model"]): m for m in json.loads(s[s.index("{"):s.rindex("}") + 1])["coverage"]["data"]["not_ported_models"]}
    except Exception:  # noqa: BLE001
        return None
    k = name_key(model)
    if k in np:
        m = np[k]
        return (f"In the target set (rank {m['rank']}, `{m['repo']}`, arch `{m.get('arch')}`), not ported by the last "
                f"coverage run: **{m['reason']}**: {m.get('detail', '')}")
    if k not in targets:
        return "Not in the target set (`loom_next/targets.json`)."
    return None


def gh(*args):
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def issued(repo):
    """{model id or name key: issue number} of every issue with a marker, open or closed."""
    seen = {}
    lists = [["--label", LABEL], ["--search", '"loom-trending" in:body']]
    for extra in lists:
        try:
            out = gh("issue", "list", "--repo", repo, "--state", "all", "--limit", "1000", "--json", "number,body", *extra)
        except subprocess.CalledProcessError as ex:
            if extra[0] == "--label" and "not found" in (ex.stderr or ""):
                continue
            raise
        for i in json.loads(out):
            for m in MARKER.finditer(i.get("body") or ""):
                seen[m.group(1).lower()] = seen[name_key(m.group(1))] = i["number"]
    return seen


def body(model, info, hits, entry, max_gb, status):
    lines = [f"[`{model}`]({HUB}/{model}) is in the top of the Hugging Face trending list and loom-next doesn't support it yet.",
             "", "**Goal:** add support for this model: `loom-next port` builds a validated package for its Q4_K_M GGUF.", "",
             "| trending | repo | pipeline | trending score |", "|---:|---|---|---:|"]
    for h in hits:
        lines.append(f"| #{h['rank']} | [`{h['id']}`]({HUB}/{h['id']}) | {h.get('pipeline_tag') or ''} | {h.get('trendingScore', '')} |")
    lines += ["", f"- Source model: `{model}`, pipeline `{info.get('pipeline_tag')}`, created {(info.get('createdAt') or '?')[:10]}"]
    if base := parent(info, {"finetune"}):
        lines.append(f"- A fine-tune of [`{base}`]({HUB}/{base})")
    if entry["derived_from"]:
        lines.append(f"- Published by an organization on [`{entry['derived_from']}`]({HUB}/{entry['derived_from']})")
    ggufs = [h["id"] for h in hits if "gguf" in (h.get("tags") or [])]
    if ggufs:
        lines.append(f"- GGUF repos among the trending: {', '.join(f'`{g}`' for g in ggufs)}")
    lines.append(f"- Meets the target set's criteria (`loom_next/targets.json` \"selection\"): Q4_K_M "
                 f"[`{entry['q4_repo']}`]({HUB}/{entry['q4_repo']}) is {entry['q4_gb']} GB (at most {max_gb:g}), "
                 f"arch `{entry['arch']}`" + (f", {entry['params_b']}B parameters" if entry["params_b"] else ""))
    if entry["flags"]:
        lines.append(f"- For review (targets_refresh.py check): {'; '.join(entry['flags'])}")
    if status:
        lines.append(f"- {status}")
    lines += ["", "Start with:", "```", f"loom-next triage {entry['q4_repo']}", "```",
              "", "_Opened by `.github/workflows/trending.yml` (`.github/scripts/trending_issues.py`)._",
              f"<!-- loom-trending: {model} -->"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "loom-fun/loom-next"))
    ap.add_argument("--skills", default=os.environ.get("LOOM_SKILLS", "loom-skills"),
                    help="a loom-skills checkout (its rank_models.py selects the target set)")
    ap.add_argument("--dry-run", action="store_true", help="print the issues, open nothing")
    a = ap.parse_args()
    rm, tr = criteria(a.skills)
    from huggingface_hub import HfApi
    api = HfApi()
    max_gb = json.load(open(os.path.join(ROOT, "loom_next", "targets.json"), encoding="utf-8"))["max_gb"]

    trending = hub_get("models", sort="trendingScore", limit=a.top,
                       **{"expand[]": ["pipeline_tag", "tags", "trendingScore", "createdAt", "cardData", "safetensors",
                                       "gguf"]})[:a.top]
    models = {}
    for rank, t in enumerate(trending, 1):
        t["rank"] = rank
        _info.setdefault(t["id"], t)
        src, info = walk(t["id"], {"quantized", "adapter"})
        pipe = pipeline(t["id"])
        print(f"#{rank:>2} {t['id']}  ->  {src}  ({pipe})")
        if pipe not in rm.LLM_PIPES:
            continue
        models.setdefault(src, (info, []))[1].append(t)

    done = supported()
    try:
        have = issued(a.repo)
    except (subprocess.CalledProcessError, FileNotFoundError) as ex:
        if not a.dry_run:
            sys.exit(f"cannot list the issues of {a.repo}: {getattr(ex, 'stderr', '') or ex}")
        print(f"cannot list the issues of {a.repo} (dry run goes on): {getattr(ex, 'stderr', '') or ex}", file=sys.stderr)
        have = {}

    todo = []
    for src, (info, hits) in models.items():
        keys = [src.lower(), name_key(src)] + [k for h in hits for k in (h["id"].lower(), name_key(h["id"]))]
        if why := next((done[k] for k in keys if k in done), None):
            print(f"skip {src}: {why}")
        elif num := next((have[k] for k in keys if k in have), None):
            print(f"skip {src}: issue #{num}")
        else:
            entry, why = scope(rm, tr, api, max_gb, src, info, hits)
            if entry:
                todo.append((src, info, hits, entry))
                continue
            print(f"skip {src}: outside the target set's criteria: {why}")
            if os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                    f.write(f"- skipped `{src}`: {why}\n")
    print(f"{len(trending)} trending, {len(models)} chat LLMs, {len(todo)} new in scope")

    if todo and not a.dry_run:
        gh("label", "create", LABEL, "--repo", a.repo, "--color", "1d76db",
           "--description", "Support a model trending on Hugging Face", "--force")
    for src, info, hits, entry in todo:
        title = f"Support {src} (#{hits[0]['rank']} trending on Hugging Face)"
        text = body(src, info, hits, entry, max_gb, coverage_status(src))
        if a.dry_run:
            print(f"\n=== {title}\n{text}\n")
            continue
        url = gh("issue", "create", "--repo", a.repo, "--title", title, "--label", LABEL, "--body", text).strip()
        print(f"opened {url}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(f"- [{title}]({url})\n")


if __name__ == "__main__":
    main()
