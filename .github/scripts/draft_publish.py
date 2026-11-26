#!/usr/bin/env python3
"""Publish loom-draft from loom-next: the target set's models that port and the reference set, each tagged with its sets.

  draft_publish.py plan --coverage COVERAGE.json [--max-delete N]
                                                   manifest.json: the repos loom-draft should hold; prints what would change
  draft_publish.py build [--only A,B] [--jobs 10]  port / copy / rebuild, card, and compare with the live repo (no upload)
  draft_publish.py push --states new,programs [--only A,B] [--dry-run]
                                                   upload the prepared repos whose state is listed (one commit each); exits 1
                                                   if a wanted repo failed to build or upload
  draft_publish.py delete [--yes]                  delete the repos in neither set (a dry run without --yes)
  draft_publish.py retag                           set every repo's loom-target-set / loom-reference-set tags to its sets

The sets: loom-target-set is every model of loom_next/targets.json that report_coverage.py (COVERAGE.json) ported, named
<q4_repo without -GGUF, / as ->-loom; loom-reference-set is every model of loom_next/support.json, under its loom-fun name
(loom-next records drop -GGUF). A model in both carries both tags. A target that COVERAGE.json gives no verdict (a timeout,
an error before any stop line) keeps its repo as it is. .github/workflows/draft-sync.yml runs plan, build, push, retag and
delete after every merge to main.

Build states, against the live repo: new, programs (program/ differs: devlab-bench measures it again), package (other files
differ; a new card would drop the repo's measurements while its programs, so its bench, stay), revision (only the upstream
revisions), unchanged. Push new and programs. A reference model is its validated package: the loom-fun package at the
revision support.json pins (program/ rebuilt by evaluate's gate where the generator changed since), or a loom-next record
ported with its recorded settings and refused unless its kernels are the corpus's.

Needs HF_TOKEN with write access to the org. State lives in DIR ($LOOM_DRAFT_DIR, default ./draft): manifest.json,
results.json, work/, logs/, and srcp/ (a worktree of this checkout without corpus/: port must not read it, and the
generator stamps its commit). LOOM_SKILLS is a loom-skills checkout (the card tools: skills/loom-benchmark/scripts/card).
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download, snapshot_download

SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DIR = os.path.abspath(os.environ.get("LOOM_DRAFT_DIR") or "draft")
SRCP = os.path.join(DIR, "srcp")
CARD_DIR = os.path.join(os.environ.get("LOOM_SKILLS") or os.path.join(DIR, "loom-skills"), "skills", "loom-benchmark", "scripts", "card")
WORK, LOGS = os.path.join(DIR, "work"), os.path.join(DIR, "logs")
RESULTS, MANIFEST = os.path.join(DIR, "results.json"), os.path.join(DIR, "manifest.json")
ORG = "loom-draft"
R, T = "loom-reference-set", "loom-target-set"
GPUS = "strix-halo,radeon-r9700"
CARD_FILES = {"README.md", "REPORT.md", "info.json"}
LOOM_NEXT = ("generated with [loom-next](https://github.com/loom-fun/loom-next) (the generator alone, no LLM in "
             "the loop).")
PY = sys.executable
HF_AUTH = """import os, runpy, sys, urllib.request as u
class Auth(u.BaseHandler):
    def https_request(self, req):
        if req.host == "huggingface.co" and os.environ.get("HF_TOKEN"):
            req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
        return req
u.install_opener(u.build_opener(Auth()))
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
runpy.run_path(sys.argv[0], run_name="__main__")
"""
api = HfApi()
lock = threading.Lock()
sys.path.insert(0, SRC)
from loom_next import corpus, loom_ir, support  # noqa: E402


def draft_name(checkpoint):
    return re.sub(r"-GGUF$", "", checkpoint, flags=re.I).replace("/", "-") + "-loom"


def ref_name(slug, m):
    return slug if m["source"] == "loom-fun" else slug.replace("-GGUF-loom", "-loom")


# -------------------------------------------------------------------------------------------------------------- plan

def unsettled(r):
    """Not ported, with no verdict: a timeout, or a failure before any stop line (a download, the runner)."""
    return (not r["ported"] and r["reason"] != "tokenizer"
            and (r["status"] in ("timeout", "runner_error") or not r.get("stops", 1)))


def wanted(coverage, have=()):
    """{lower name: entry} of the repos loom-draft should hold. A target with no verdict that loom-draft already has is
    held: kept as it is (not built, not deleted) until a run decides it."""
    targets = {m["rank"]: m for m in json.load(open(os.path.join(SRC, "loom_next", "targets.json"), encoding="utf-8"))["models"]}
    out = {}
    for r in json.load(open(coverage, encoding="utf-8"))["models"]:
        m = targets[r["rank"]]
        n = draft_name(m["q4_repo"])
        if r["ported"] or (unsettled(r) and n.lower() in have):
            e = out.setdefault(n.lower(), {"name": n, "checkpoint": m["q4_repo"], "file": "Q4_K_M", "ranks": [], "tags": [T],
                                           "reference": None, "hold": True})
            e["ranks"].append(m["rank"])
            e["hold"] = e["hold"] and not r["ported"]
    for slug, m in support.load()["models"].items():
        n = ref_name(slug, m)
        e = out.setdefault(n.lower(), {"name": n, "ranks": [], "tags": []})
        e.update(reference=slug, source=m["source"], tags=[R] + [t for t in e["tags"] if t != R], hold=False)
    return out


def summary(text):
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")


def live():
    return {x.id.split("/")[1].lower(): (x.id.split("/")[1], set(x.tags or [])) for x in api.list_models(author=ORG, limit=5000)}


def cmd_plan(a):
    have = live()
    want = wanted(a.coverage, have)
    for k, e in want.items():
        e["exists"] = k in have
        if k in have:
            e["name"] = have[k][0]   # the existing repo's spelling
    os.makedirs(DIR, exist_ok=True)
    json.dump(sorted(want.values(), key=lambda e: e["name"].lower()), open(MANIFEST, "w"), indent=1)
    delete = sorted(have[k][0] for k in have if k not in want)
    create = sorted(e["name"] for e in want.values() if not e["exists"])
    retag = sorted((have[k][0], sorted(set(e["tags"]) - have[k][1]), sorted({R, T} & have[k][1] - set(e["tags"])))
                   for k, e in want.items() if k in have and {R, T} & have[k][1] != set(e["tags"]))
    held = sorted(e["name"] for e in want.values() if e.get("hold"))
    summary(f"## loom-draft plan\n\nloom-draft holds {len(have)} repos; the sets: {len(want)} "
            f"({sum(T in e['tags'] for e in want.values())} target, {sum(R in e['tags'] for e in want.values())} reference)\n\n"
            f"- delete {len(delete)}: {delete}\n- create {len(create)}: {create}\n"
            f"- retag {len(retag)} (add, remove): {retag}\n- held (no verdict this run, kept as is) {len(held)}: {held}")
    if a.max_delete is not None and len(delete) > a.max_delete:
        summary(f"\n**Refused:** {len(delete)} repos to delete, more than --max-delete {a.max_delete}. "
                "Check the coverage, then run again with a higher limit.")
        sys.exit(2)


def cmd_delete(a):
    want, have = {e["name"].lower() for e in json.load(open(MANIFEST))}, live()
    for k in sorted(set(have) - want):
        if a.yes:
            api.delete_repo(f"{ORG}/{have[k][0]}")
        print(("deleted " if a.yes else "would delete ") + have[k][0], flush=True)


def set_tags(repo, add, remove):
    """One commit: the README front matter's tags and info.json card.tags (the card's own files; program/ is untouched)."""
    s = open(hf_hub_download(repo, "README.md"), encoding="utf-8").read()
    head, sep, rest = s.partition("\n---\n")
    head = "\n".join(ln for ln in head.split("\n") if ln.strip() not in {f"- {t}" for t in remove})
    if add:
        if "\ntags:\n" in head + "\n":
            head = re.sub(r"(\ntags:\n(?:- .*\n?)*)", lambda g: g.group(1).rstrip("\n") + "\n" + "".join(f"- {t}\n" for t in add),
                          head + "\n", count=1).rstrip("\n")
        else:
            head += "\ntags:\n" + "\n".join(f"- {t}" for t in add)
    info = json.load(open(hf_hub_download(repo, "info.json"), encoding="utf-8"))
    c = info.setdefault("card", {})
    c["tags"] = [t for t in c.get("tags") or [] if t not in remove and t not in add] + list(add)
    ops = [CommitOperationAdd("README.md", (head + sep + rest).encode()),
           CommitOperationAdd("info.json", (json.dumps(info, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode())]
    return api.create_commit(repo, ops, commit_message="Tags: the target and reference sets").oid


def cmd_retag(a):
    want, have = {e["name"].lower(): e for e in json.load(open(MANIFEST))}, live()
    for k, e in sorted(want.items()):
        if k in have:
            add, remove = sorted(set(e["tags"]) - have[k][1]), sorted({R, T} & have[k][1] - set(e["tags"]))
            if add or remove:
                print(have[k][0], "+", add, "-", remove, set_tags(f"{ORG}/{have[k][0]}", add, remove), flush=True)
    have = live()
    bad = [have[k][0] for k in have if {R, T} & have[k][1] != set(want.get(k, {}).get("tags", []))]
    print(f"{len(have)} repos; tags differing from the sets: {bad}")


def ensure_srcp():
    if not os.path.isdir(SRCP):
        subprocess.run(["git", "-C", SRC, "worktree", "add", "--detach", SRCP, "HEAD"], check=True)
        shutil.rmtree(os.path.join(SRCP, "corpus"))


# ------------------------------------------------------------------------------------------------------------- build

def save(name, r):
    with lock:
        d = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
        d[name] = r
        json.dump(d, open(RESULTS, "w"), indent=1, sort_keys=True)


def lfs_meta(repo, rev, path):
    info = api.get_paths_info(repo, [path], revision=rev)[0]
    return info.size, info.lfs.sha256 if info.lfs else None


def prepare(work, out):
    """The package without weights: parameter origins at the revision port read (a repo it read at main: its current
    revision), model.json.lock from LFS metadata."""
    port = json.load(open(os.path.join(work, "port.json"), encoding="utf-8"))
    pkg = os.path.join(work, "pkg")
    shutil.rmtree(out, ignore_errors=True)
    for root, dirs, files in os.walk(pkg):
        rel = os.path.relpath(root, pkg)
        dirs[:] = [d for d in dirs if not (rel == "." and d == "parameter")]
        for f in files:
            if f.endswith(".gguf") or f.endswith(".pyc"):
                continue
            dst = os.path.join(out, rel, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(root, f), dst)
    where = {name: (port["repo"], path) for name, path in port["files"].items()}
    revs = {port["repo"]: port["revision"]} if port.get("revision", "main") != "main" else {}
    for d in port.get("drafter_files", []):
        where[d["file"]] = (d["repo"], d["file"])
        if d.get("revision"):
            revs[d["repo"]] = d["revision"]
    origins, files = {}, []
    card = json.load(open(os.path.join(out, "model.json"), encoding="utf-8"))
    for variant in card.get("variants", {}).values():
        for service in variant.get("services", {}).values():
            for pname, param in service.get("parameters", {}).items():
                for entry in param.get("files", []):
                    fname = os.path.basename(entry["path"])
                    repo, path = where[fname]
                    rev = revs.setdefault(repo, api.model_info(repo).sha)
                    name = "checkpoint" if repo == port["repo"] else ("drafter" if pname in ("draft", "drafter") else pname)
                    origins[name] = {"kind": "hf", "repository": repo, "revision": rev}
                    entry["origin"] = f"@{name}/{path}"
                    size, sha = lfs_meta(repo, rev, path)
                    files.append({"origin": entry["origin"], "size": size, "sha256": sha})
    card["origins"] = origins
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)
        f.write("\n")
    tok = os.path.join(out, "tokenizer.json")
    if os.path.exists(tok):
        data = open(tok, "rb").read()
        files.append({"origin": "tokenizer.json", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    lk = {"schema_version": 2, "scope": "assets",
          "origins": {n: {"requested": o, "resolved": {"revision": o["revision"]}} for n, o in origins.items()}, "files": files}
    with open(os.path.join(out, "model.json.lock"), "w", encoding="utf-8") as f:
        json.dump(lk, f, indent=2)
        f.write("\n")


def card_tool(script, *args):
    """A loom-skills card script, its urllib requests to huggingface.co sent with HF_TOKEN: anonymous ones share the
    runner's 500 API calls per 5 minutes, which a full build's cards exceed. A refused probe is retried."""
    for wait in (60, 180, 0):
        r = subprocess.run([PY, "-c", HF_AUTH, os.path.join(CARD_DIR, script), *args], capture_output=True, text=True)
        if not r.returncode:
            return
        if not wait or "cannot read https://huggingface.co/" not in r.stderr:
            raise RuntimeError(f"{script}: " + (r.stdout + r.stderr).strip()[-400:])
        time.sleep(wait)


def card(out, name, tags, quick_start):
    card_tool("make_info.py", "build", out, "--repo", f"{ORG}/{name}", "--gpus", GPUS,
              "--device-results", "none", "--report", "generated")
    p = os.path.join(out, "info.json")
    info = json.load(open(p, encoding="utf-8"))
    for gpu, qs in quick_start.items():
        if gpu in info.get("devices", {}) and qs:
            info["devices"][gpu].setdefault("quick_start", qs)
    info.setdefault("card", {})["tags"] = list(tags)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    card_tool("render_card.py", out)
    r = os.path.join(out, "README.md")
    s = re.sub(r"generated (on an .*? )?with the \[loom-skills\]\([^)]*\) workflow\.", LOOM_NEXT, open(r, encoding="utf-8").read(), count=1)
    open(r, "w", encoding="utf-8", newline="\n").write(s)


def finish(work, e):
    out = os.path.join(work, "publish")
    prepare(work, out)
    qs = {g: d.get("quick_start") for g, d in json.load(open(os.path.join(work, "pkg", "info.json"), encoding="utf-8"))["devices"].items()}
    card(out, e["name"], e["tags"], qs)
    shutil.rmtree(os.path.join(work, "pkg", "parameter"), ignore_errors=True)
    return out


def kernels_match(pkg, slug):
    exp = corpus.expected(slug)
    got = set(loom_ir.l0set(os.path.join(pkg, "program")))
    presets = json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8"))["presets"]
    return got == set(exp["kernels"]) and presets == exp["presets"]


def run_log(name, r):
    os.makedirs(LOGS, exist_ok=True)
    open(os.path.join(LOGS, name + ".log"), "w", encoding="utf-8").write(r.stdout + r.stderr)


def do_target(e):
    work = os.path.join(WORK, e["name"])
    shutil.rmtree(work, ignore_errors=True)
    r = subprocess.run([PY, "-m", "loom_next", "port", e["checkpoint"], "--quant", e["file"], "--out", work], cwd=SRCP,
                       capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    run_log(e["name"], r)
    if r.returncode:
        out = r.stdout + r.stderr
        stops = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("stop:")]
        return {"state": "stopped", "why": stops[:3] or out.strip().splitlines()[-2:]}
    return {"state": "built", "out": finish(work, e)}


def do_loomnext(e):
    """The validated package: port the recorded GGUF revision with the recorded build settings, drafter and (no)
    vision; refused unless identical. The GGUF repo's main can move on (a re-upload in another layout) and drafters.json
    with it."""
    slug, m = e["reference"], support.load()["models"][e["reference"]]
    work = os.path.join(WORK, e["name"])
    shutil.rmtree(work, ignore_errors=True)
    main = corpus.main_file(m) or next(iter(m["files"].values()))
    repo = (m.get("evidence") or {}).get("repo") or main["repo"]
    rev = main.get("revision") or "main"
    code = f"""
import sys; sys.argv = ['port']
from loom_next import port as P, corpus, drafters, hf
m = corpus.models()[{slug!r}]; v = corpus.validated_config({slug!r})
P.build_args = lambda model_id, slug=None: corpus.build_args(m, slug)
P.drafters.lookup = lambda repo: drafters.entry_of({slug!r}, v)
pick = hf.pick_gguf
P.hf.pick_gguf = lambda repo, quant, *r: (lambda f: (f[0], f[1] if 'vision' in v else None))(pick(repo, quant, *r))
class A: pass
a = A(); a.repo = {repo!r}; a.revision = {rev!r}; a.quant = {os.path.basename(corpus.validated_config(slug)['gguf'])!r}
a.out = {work!r}; a.weights = None; a.tokenizer = None; a.unvalidated = True
P.port(a)
"""
    r = subprocess.run([PY, "-c", code], cwd=SRC, capture_output=True, text=True, timeout=900)
    run_log(e["name"], r)
    if r.returncode:
        return {"state": "error", "why": (r.stdout + r.stderr).strip().splitlines()[-3:]}
    if not kernels_match(os.path.join(work, "pkg"), slug):
        return {"state": "error", "why": "not identical to the validated package"}
    return {"state": "built", "out": finish(work, e)}


def rebuild_programs(slug, into):
    """evaluate --use all's build of SLUG (the regression gate's), its program/ copied over INTO/program."""
    code = f"""
import shutil, sys
from loom_next import evaluate as ev
keep = shutil.rmtree
ev.shutil.rmtree = lambda p, ignore_errors=False: None
_, res, _ = ev.rebuild({slug!r}, {into + "_rebuild"!r}, set(ev.INPUTS))
if res.get("error"): sys.exit(res["error"])
"""
    shutil.rmtree(into + "_rebuild", ignore_errors=True)
    r = subprocess.run([PY, "-c", code], cwd=SRC, capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise RuntimeError("rebuild: " + (r.stdout + r.stderr).strip()[-300:])
    pkg = os.path.join(into + "_rebuild", "_work", slug, "pkg")
    shutil.rmtree(os.path.join(into, "program"))
    shutil.copytree(os.path.join(pkg, "program"), os.path.join(into, "program"))
    shutil.rmtree(into + "_rebuild", ignore_errors=True)


def do_loomfun(e):
    """The published loom-fun package at the revision support.json pins, card pointed at loom-draft. Where the generator
    changed the validated kernels since (corpus/ updated with it), program/ is the gate's rebuild and the rest stays."""
    slug = e["reference"]
    rev = support.load()["models"][slug]["evidence"]["revision"]
    out = os.path.join(WORK, e["name"], "publish")
    shutil.rmtree(os.path.dirname(out), ignore_errors=True)
    snapshot_download(f"loom-fun/{slug}", revision=rev, local_dir=out)
    shutil.rmtree(os.path.join(out, ".cache"), ignore_errors=True)
    note = None
    if not kernels_match(out, slug):
        rebuild_programs(slug, out)
        if not kernels_match(out, slug):
            return {"state": "error", "why": "rebuilt programs differ from corpus"}
        note = "programs rebuilt by the regression gate (generator changed since the pinned package)"
    for f in CARD_FILES:
        p = os.path.join(out, f)
        if os.path.exists(p):
            s = open(p, encoding="utf-8").read().replace(f"loom-fun/{slug}", f"loom-draft/{e['name']}")
            open(p, "w", encoding="utf-8", newline="\n").write(s)
    info_p = os.path.join(out, "info.json")
    info = json.load(open(info_p, encoding="utf-8"))
    info.setdefault("card", {})["tags"] = [t for t in info["card"].get("tags") or [] if t not in e["tags"]] + e["tags"]
    with open(info_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    readme = os.path.join(out, "README.md")
    s = open(readme, encoding="utf-8").read()
    head, sep, rest = s.partition("\n---\n")
    head = re.sub(r"(\ntags:\n(?:- .*\n?)*)", lambda m: m.group(1).rstrip("\n") + "\n" + "".join(
        f"- {t}\n" for t in e["tags"] if f"- {t}\n" not in m.group(1)), head + "\n", count=1).rstrip("\n")
    open(readme, "w", encoding="utf-8", newline="\n").write(head + sep + rest)
    return {"state": "built", "out": out, **({"note": note} if note else {})}


def git_oid(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), hashlib.sha256(data).hexdigest()


def norm_json(name, data):
    """model.json / model.json.lock without the upstream revisions (a new commit on the GGUF repo is not a change)."""
    d = json.loads(data)
    if name == "model.json":
        for o in (d.get("origins") or {}).values():
            o.pop("revision", None)
    if name == "model.json.lock":
        for o in (d.get("origins") or {}).values():
            o.get("requested", {}).pop("revision", None)
            o.get("resolved", {}).pop("revision", None)
    return json.dumps(d, sort_keys=True)


def same_text(repo, f, path):
    """A program published with CRLF line ends (the old Windows pipeline) is the same program."""
    if not f.startswith("program/"):
        return False
    theirs = open(hf_hub_download(repo, f), "rb").read()
    return b"\r\n" in theirs and theirs.replace(b"\r\n", b"\n") == open(path, "rb").read().replace(b"\r\n", b"\n")


def compare(e, out):
    """new | programs | package | revision | unchanged, against the live repo (by git blob / LFS sha, no downloads
    except model.json and its lock when their bytes differ)."""
    repo = f"{ORG}/{e['name']}"
    if not api.repo_exists(repo):
        return "new", []
    remote = {}
    for f in api.list_repo_tree(repo, recursive=True, expand=False):
        if getattr(f, "blob_id", None) is not None or hasattr(f, "size"):
            remote[f.path] = (getattr(f, "blob_id", None), (f.lfs.sha256 if getattr(f, "lfs", None) else None))
    remote.pop(".gitattributes", None)
    local = {os.path.relpath(os.path.join(r, f), out).replace(os.sep, "/") for r, _, fs in os.walk(out) for f in fs} - {".gitattributes"}
    diff = []
    for f in sorted((local | set(remote)) - CARD_FILES):
        if f not in remote or f not in local:
            diff.append(f)
            continue
        oid, sha = git_oid(os.path.join(out, f))
        if remote[f][0] != oid and remote[f][1] != sha and not same_text(repo, f, os.path.join(out, f)):
            diff.append(f)
    if any(f.startswith("program/") for f in diff):
        return "programs", diff
    rev_only = []
    for f in [f for f in diff if f in ("model.json", "model.json.lock") and f in remote and f in local]:
        theirs = open(hf_hub_download(repo, f), encoding="utf-8").read()
        if norm_json(f, theirs) == norm_json(f, open(os.path.join(out, f), encoding="utf-8").read()):
            rev_only.append(f)
    rest = [f for f in diff if f not in rev_only]
    if rest:
        return "package", rest
    return ("revision" if rev_only else "unchanged"), rev_only


def kind(e):
    return "target" if not e["reference"] else ("loomfun" if e.get("source") == "loom-fun" else "loomnext")


def cmd_build(a):
    ensure_srcp()
    entries = json.load(open(MANIFEST))
    sel = [e for e in entries if (not a.only or e["name"] in a.only.split(",")) and not (a.missing and e["exists"])
           and not e.get("hold")]
    fn = {"target": do_target, "loomfun": do_loomfun, "loomnext": do_loomnext}

    def one(e):
        try:
            r = fn[kind(e)](e)
            if r["state"] == "built":
                r["state"], r["diff"] = compare(e, r["out"])
        except Exception as ex:  # noqa: BLE001
            r = {"state": "error", "why": repr(ex)[:300], "trace": traceback.format_exc()[-800:]}
        r.update(kind=kind(e), tags=e["tags"], exists=e["exists"])
        save(e["name"], r)
        print(f"{e['name']:60} {r['state']:9} {r.get('diff', r.get('why', ''))}"[:260], flush=True)

    with cf.ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, sel))


# -------------------------------------------------------------------------------------------------------------- push

def upload(out, repo, message):
    """One commit: every local file, and the deletion of remote files the package no longer has."""
    local = {os.path.relpath(os.path.join(r, f), out).replace(os.sep, "/") for r, _, fs in os.walk(out) for f in fs} - {".gitattributes"}
    if not api.repo_exists(repo):
        api.create_repo(repo)
    remote = set(api.list_repo_files(repo))
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(out, f)) for f in sorted(local)]
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(remote - local - {".gitattributes"})]
    return api.create_commit(repo, ops, commit_message=message).oid


MESSAGES = {"target": "Fresh loom-next port", "loomnext": "Reference set: the package validated on hardware (loom-next record)",
            "loomfun": "Reference set: the loom-fun package validated on hardware"}


def cmd_push(a):
    res = json.load(open(RESULTS))
    states = set(a.states.split(","))
    sel = [(n, r) for n, r in sorted(res.items()) if r["state"] in states and (not a.only or n in a.only.split(","))]
    print(f"{len(sel)} repos to upload ({a.states})" + (" (dry run)" if a.dry_run else ""))
    for n, r in sel:
        msg = MESSAGES[r["kind"]] + (f" ({r['note']})" if r.get("note") else "")
        if a.dry_run:
            print(f"  {n}: {r['state']} {r.get('diff', '')}"[:200])
            continue
        try:
            r.update(pushed=upload(r["out"], f"{ORG}/{n}", msg), pushed_state=r["state"])
            r["state"] = "pushed"
        except Exception as ex:  # noqa: BLE001
            r["push_error"] = repr(ex)[:300]
        save(n, r)
        print(f"  {n}: {r.get('pushed') or r.get('push_error')}", flush=True)
    res = json.load(open(RESULTS))
    states = collections.Counter(r.get("pushed_state", r["state"]) for r in res.values())
    failed = sorted(n for n, r in res.items() if r["state"] in ("error", "stopped") or r.get("push_error"))
    summary(f"\n## loom-draft build and push{' (dry run)' if a.dry_run else ''}\n\n"
            + "".join(f"- {s}: {c}\n" for s, c in sorted(states.items()))
            + f"\nuploaded ({a.states}): {sorted(n for n, r in res.items() if r.get('pushed'))}\n\n"
            + "".join(f"- **{n}**: {res[n].get('push_error') or res[n].get('why')}\n" for n in failed))
    if failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--coverage", required=True, help="report_coverage.py's output for loom_next/targets.json")
    pl.add_argument("--max-delete", type=int, help="exit 2 (after writing manifest.json) when more repos would be deleted")
    b = sub.add_parser("build"); b.add_argument("--only"); b.add_argument("--jobs", type=int, default=10)
    b.add_argument("--missing", action="store_true", help="only the repos loom-draft doesn't have yet")
    p = sub.add_parser("push"); p.add_argument("--states", required=True); p.add_argument("--only")
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("delete").add_argument("--yes", action="store_true")
    sub.add_parser("retag")
    a = ap.parse_args()
    {"plan": cmd_plan, "build": cmd_build, "push": cmd_push, "delete": cmd_delete, "retag": cmd_retag}[a.cmd](a)


if __name__ == "__main__":
    main()
