#!/usr/bin/env python3
"""Strix Halo (gfx1151) performance of the loom-draft cards on DevLab, with loom-skills' own tools (no LLM in the loop).

  devlab_bench.py schedule --skills DIR [--max 10] [--limit 20] [--cache F] [--dry-run]
      Every loom-draft card tagged loom-reference-set or loom-target-set whose current programs have no Strix Halo
      performance session (info.json devices.strix-halo.performance.sessions[].programs_sha256 against card_lib
      programs_sha256 of the repo's program/ files). A card updated on the Hub has new programs, so it needs a session
      again; so does a session with no llama.cpp numbers from a build older than LLAMACPP_MIN's for the card's
      architecture, which every run of that architecture is raised to. Skipped: a card with a devlab-bench-model run queued or running, and a card whose current programs already
      have a run that failed in a Loom step of the bench. A run that failed only in publish is started again once
      (PUBLISH_RETRIES); one that failed elsewhere (runner lost, a download, llama.cpp) twice, each INFRA_WAIT after the
      failure (INFRA_RETRIES).
      Reference set first, then target set, by name. Dispatches devlab-bench-model.yml for up to --max
      cards, fewer while earlier runs still wait for a runner (one runner per card: at most --max runs waiting and at
      most --limit runs not finished, so never more than --limit DevLab runners taken).
      --force A,B: those cards are started even when their failures would block them (still not when their programs are
      measured or a run is queued or running), ahead of the others; one that gets no slot is listed, to force again.
  devlab_bench.py experiment --repo ORG/NAME --revision SHA --memory-bytes N --llamacpp BUILD --fast 0|1 --drafted 0|1
                  [--llama-spec matched|none|ARGS] -o EXP.json
      The devlab_perf.sh experiment of one card: loom-fleet reference/publish.md step 3, the standard card job. A card
      not in loom-skills' drafting classification gets its own drafting as llama.cpp arguments (llama_spec).
  devlab_bench.py check OUT [--steps card|llama]
      Exit 1 unless every step of the job's summary.json passed (with --steps: only Loom's steps, or only llama.cpp's).
  devlab_bench.py ingest --skills DIR --repo ORG/NAME --revision SHA --out OUT --run ID --url URL --llamacpp BUILD
                  [--memory-bytes N]
      make_info.py perf on the job's files, make_info.py build --from-info, render_card.py, and a card-only upload
      (README.md, info.json, REPORT.md) on top of SHA: refused if the repo moved since (its new programs get a new job).
      model.json goes with them when make_info.py build only added device presets (chat-16gb); --memory-bytes (the
      bench's budget) replaces a card.memory_bytes make_info.py refuses as the old build's.
"""
import argparse
import datetime
import functools
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ORG = "loom-draft"
TAGS = ("loom-reference-set", "loom-target-set")   # priority order
GPU = "strix-halo"
WORKFLOW = "devlab-bench-model.yml"
DEFAULT_MEMORY = 80_000_000_000   # port's packages are sized for 75 GiB (the Strix Halo device.json build_memory_gib)
FAST_WEIGHTS = 2_500_000_000      # decode above ~100 tok/s on a Strix Halo: 6 sessions and --repeat-rows 3 (publish.md step 3)
WAITING = ("queued", "waiting", "pending", "requested")
FAILED = ("failure", "timed_out", "startup_failure")
PUBLISH_RETRIES = 1   # runs started again after one that measured the card and failed only in publish
INFRA_RETRIES = 2     # runs started again after ones that failed outside Loom's steps (failure_kind "infra")
INFRA_WAIT = datetime.timedelta(hours=2)   # after an infra failure: an outage does not use up INFRA_RETRIES at once
# devlab-bench-model.yml bench steps whose failure is the card's ("every step passed": the runs before the split)
CARD_STEPS = {"card steps passed", "every step passed"}
# llm_config.json arch -> the first lemonade-sdk/llamacpp-rocm build that loads it: older builds exit with "unknown model
# architecture", so their sessions have Loom's numbers and no baseline (a card's llama.cpp build is raised to this)
LLAMACPP_MIN = {"inkling2": "b1384", "inkling2_loop": "b1384"}
LOOM_PORT_TEXT = re.compile(r"generated (on an .*? )?with the \[loom-skills\]\([^)]*\) workflow\.")
LOOM_PORT = ("generated with [loom-port](https://github.com/loom-fun/loom-port) (the generator alone, no LLM in "
             "the loop).")


def card_lib(skills):
    sys.path.insert(0, os.path.join(skills, "skills", "loom-benchmark", "scripts", "card"))
    import card_lib as cl
    return cl


def run_title(repo, programs):
    return f"bench {repo} {programs[:16]}"


def gh(path, method="GET", body=None):
    req = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    return json.loads(data) if data else None


def bench_runs():
    """{(repo, programs[:16]): [run]} of devlab-bench-model.yml, from the run titles."""
    runs, page = {}, 1
    while True:
        try:
            got = gh(f"actions/workflows/{WORKFLOW}/runs?per_page=100&page={page}")["workflow_runs"]
        except urllib.error.HTTPError as e:
            if e.code == 404:   # the workflow is not on the default branch yet: no runs
                return runs
            raise
        for r in got:
            m = re.fullmatch(r"bench (\S+) ([0-9a-f]{16})", r.get("display_title") or "")
            if m:
                runs.setdefault((m.group(1), m.group(2)), []).append(r)
        if len(got) < 100:
            return runs
        page += 1


def failure_kind(run):
    """"card": a Loom step of the bench failed; "publish": the bench passed and the ingest or the upload failed;
    "infra": anything else (the runner lost, devlab_perf.sh failed or timed out fetching or serving, llama.cpp's steps)."""
    jobs = {j["name"]: j for j in gh(f"actions/runs/{run['id']}/jobs")["jobs"]}
    bench = jobs.get("bench") or {}
    if bench.get("conclusion") == "success":
        return "publish"
    failed = {s["name"] for s in bench.get("steps") or [] if s.get("conclusion") == "failure"}
    return "card" if failed & CARD_STEPS else "infra"


def failure_states(runs, now):
    """{(repo, programs[:16]): (state, why)} of the cards whose current programs have failed runs. state "blocked": not
    started again (a card failure, more than PUBLISH_RETRIES publish-only failures or more than INFRA_RETRIES infra
    failures); "wait": an infra failure less than INFRA_WAIT ago; "retry": started again."""
    out = {}
    for k, rs in runs.items():
        fails = sorted((r for r in rs if r["conclusion"] in FAILED), key=lambda r: r["updated_at"])
        if not fails:
            continue
        kinds = [failure_kind(r) for r in fails]
        publish, infra = kinds.count("publish"), kinds.count("infra")
        if "card" in kinds:
            out[k] = ("blocked", "failed on these programs")
        elif publish > PUBLISH_RETRIES:
            out[k] = ("blocked", f"failed in publish {publish} times on these programs")
        elif infra > INFRA_RETRIES:
            out[k] = ("blocked", f"failed {infra} times on these programs (infra retries used up)")
        elif kinds[-1] == "infra" and (after := iso(fails[-1]["updated_at"]) + INFRA_WAIT) > now:
            out[k] = ("wait", f"infra failure {infra} of {INFRA_RETRIES}, retry after {after:%H:%M} UTC")
        elif kinds[-1] == "infra":
            out[k] = ("retry", f"retry {infra} of {INFRA_RETRIES}: the last run failed outside Loom's steps")
        else:
            out[k] = ("retry", f"retry {publish} of {PUBLISH_RETRIES}: the last run failed in publish only")
    return out


def iso(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))


@functools.lru_cache(None)
def classified(skills):
    """The loom-fun cards of loom-skills' data/drafting_classification.json (matched_spec.py looks a card up as loom-fun/NAME)."""
    d = json.load(open(os.path.join(skills, "skills", "loom-benchmark", "data", "drafting_classification.json"), encoding="utf-8"))
    return {k for k, v in d.items() if isinstance(v, dict)}


def llama_spec(skills, repo, cfg):
    """devlab_perf.sh llama_spec of a card: "matched" when the classification has it, else the same drafting as the card's
    llm_config.json in the classification's argument forms ({drafter}: the drafter GGUF the card ships); "none": no drafting."""
    if "loom-fun/" + repo.split("/")[1] in classified(skills):
        return "matched"
    kind = (cfg.get("draft") or {}).get("kind") or "none"
    has_drafter = any(isinstance(cfg.get(k), dict) and cfg[k].get("gguf") for k in ("drafter", "assistant")) \
        or bool((cfg.get("draft") or {}).get("gguf"))
    if kind == "mtp":
        return "--spec-type draft-mtp --spec-draft-model {drafter} -ngld 99" if has_drafter else "--spec-type draft-mtp"
    if kind == "assist":
        return "--spec-type draft-mtp --spec-draft-model {drafter} -ngld 99"
    if kind == "dflash":
        return "--spec-type draft-dflash --spec-draft-model {drafter} -ngld 99"
    return "none"


def build_no(build):
    return int(build.lstrip("b")) if build and build.lstrip("b").isdigit() else 0


def llamacpp_for(arch, build):
    """The llama.cpp build a card of ARCH is measured with: BUILD, raised to LLAMACPP_MIN's for that architecture."""
    need = LLAMACPP_MIN.get(arch)
    return need if build_no(need) > build_no(build) else build


def baseline_facts(info, cfg, programs):
    """arch, whether a Strix Halo session of PROGRAMS has a llama.cpp number, and the llama.cpp build of the sessions."""
    perf = ((info.get("devices") or {}).get(GPU) or {}).get("performance") or {}
    baselined = any(m.get("baseline") for s in perf.get("sessions") or [] if s.get("programs_sha256") == programs
                    for m in (s.get("metrics") or {}).values())
    return {"arch": cfg.get("arch"), "baselined": baselined,
            "baseline_build": ((perf.get("baseline") or {}).get("version") or "").rsplit("/", 1)[-1] or None}


def measured(c):
    """The card's current programs have a session, and it has llama.cpp numbers unless no newer build could add them."""
    if c["programs"] not in c["measured"]:
        return False
    return c["baselined"] or llamacpp_for(c["arch"], c["baseline_build"]) == c["baseline_build"]


def card_facts(cl, skills, repo, sha):
    """The card at SHA: its programs_sha256, the programs its Strix Halo sessions measured, its weights and drafting."""
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory() as d:
        snapshot_download(repo, revision=sha, local_dir=d,
                          allow_patterns=["program/**", "info.json", "model.json", "model.json.lock", "llm_config.json"])
        info = json.load(open(os.path.join(d, "info.json"), encoding="utf-8"))
        model = json.load(open(os.path.join(d, "model.json"), encoding="utf-8"))
        lock = json.load(open(os.path.join(d, "model.json.lock"), encoding="utf-8"))
        cfg = json.load(open(os.path.join(d, "llm_config.json"), encoding="utf-8"))
        programs = cl.programs_sha256(d)
    sessions = ((info.get("devices") or {}).get(GPU) or {}).get("performance", {}).get("sessions") or []
    first = next(iter(model["presets"].values()))
    weights = sum(f.get("size") or 0 for f in lock.get("files", [])
                  if f["origin"].startswith("@checkpoint/") and "mmproj" not in f["origin"].lower())
    return {"sha": sha, "programs": programs, "measured": sorted({s.get("programs_sha256") for s in sessions} - {None}),
            "weights": weights, "drafted": bool((first.get("execution") or {}).get("draft_depth")),
            "llama_spec": llama_spec(skills, repo, cfg), **baseline_facts(info, cfg, programs)}


def nightly(skills):
    """{loom-fun repo name, lowercase: entry} of loom-skills' .github/nightly-models.json (memory_bytes, llamacpp)."""
    d = json.load(open(os.path.join(skills, ".github", "nightly-models.json"), encoding="utf-8"))
    return {m["repo"].split("/")[1].lower(): m for m in d["models"]}


def llamacpp_fallback(skills):
    d = json.load(open(os.path.join(skills, "skills", "loom-kb", "method", "methodology.json"), encoding="utf-8"))
    return d["baselines"][GPU]["rocm"]["fallback"]


def cmd_schedule(a):
    from huggingface_hub import HfApi
    cl = card_lib(a.skills)
    api = HfApi()
    cache = json.load(open(a.cache)) if a.cache and os.path.exists(a.cache) else {}
    cards = {}
    for rank, tag in enumerate(TAGS):
        for m in api.list_models(author=ORG, filter=tag, expand=["sha"]):
            cards.setdefault(m.id, (rank, m.sha))
    for repo, (_, sha) in sorted(cards.items()):
        c = cache.get(repo) or {}
        if c.get("sha") != sha or "llama_spec" not in c or "arch" not in c:
            try:
                if c.get("sha") == sha:
                    from huggingface_hub import hf_hub_download
                    cfg = json.load(open(hf_hub_download(repo, "llm_config.json", revision=sha), encoding="utf-8"))
                    info = json.load(open(hf_hub_download(repo, "info.json", revision=sha), encoding="utf-8"))
                    cache[repo] = dict(c, llama_spec=llama_spec(a.skills, repo, cfg),
                                       **baseline_facts(info, cfg, c["programs"]))
                else:
                    cache[repo] = card_facts(cl, a.skills, repo, sha)
            except Exception as e:  # noqa: BLE001
                print(f"{repo}: unreadable at {sha[:12]} ({e!r:.200}), skipped this round")
                cache.pop(repo, None)
    for repo in set(cache) - set(cards):
        del cache[repo]
    if a.cache:
        json.dump(cache, open(a.cache, "w"), indent=1, sort_keys=True)

    runs = bench_runs()
    in_flight = {k for k, rs in runs.items() if any(r["status"] != "completed" for r in rs)}
    waiting = sum(r["status"] in WAITING for rs in runs.values() for r in rs)
    active = sum(r["status"] != "completed" for rs in runs.values() for r in rs)
    busy = {repo for repo, _ in in_flight}
    states = failure_states(runs, datetime.datetime.now(datetime.timezone.utc))
    force = {f"{ORG}/{r.split('/')[-1]}" for r in (a.force or "").replace(" ", "").split(",") if r}
    need, skipped, retried = [], [], {}
    for repo, (rank, _) in sorted(cards.items(), key=lambda kv: (kv[0] not in force, kv[1][0], kv[0].lower())):
        c = cache.get(repo)
        if not c or not c["programs"] or measured(c):
            continue
        state, why = states.get((repo, c["programs"][:16]), (None, None))
        if repo in busy:
            skipped.append((repo, "queued or running"))
        elif state in ("blocked", "wait") and repo not in force:
            skipped.append((repo, why))
        else:
            need.append(repo)
            if state:
                retried[repo] = f"forced: {why}" if repo in force and state != "retry" else why
    slots = max(0, min(a.max - waiting, a.limit - active))
    pick = need[:slots]
    nm, fallback = nightly(a.skills), llamacpp_fallback(a.skills)
    lines = [f"cards: {len(cards)}; need a Strix Halo session: {len(need) + len(skipped)}; runs waiting for a runner: {waiting}; "
             f"runs not finished: {active} of at most {a.limit}; dispatching {len(pick)}" + (" (dry run)" if a.dry_run else "")]
    for repo in pick:
        c, n = cache[repo], nm.get(repo.split("/")[1].lower()) or {}
        inputs = {"repo": repo, "revision": c["sha"], "programs": c["programs"][:16],
                  "memory_bytes": str(n.get("memory_bytes") or DEFAULT_MEMORY),
                  "llamacpp": llamacpp_for(c["arch"], n.get("llamacpp") or fallback),
                  "fast": str(int(c["weights"] < FAST_WEIGHTS)), "drafted": str(int(c["drafted"])),
                  "llama_spec": c["llama_spec"], "set": TAGS[cards[repo][0]]}
        again = (f"measured with no llama.cpp baseline on {c['baseline_build']}, which can't load {c['arch']}"
                 if c["programs"] in c["measured"] else None)
        lines.append(f"- {repo} ({inputs['set']}, programs {c['programs'][:12]}, llama.cpp {inputs['llamacpp']}, "
                     f"llama_spec {c['llama_spec']})" + "".join(f" ({w})" for w in (again, retried.get(repo)) if w))
        if not a.dry_run:
            gh(f"actions/workflows/{WORKFLOW}/dispatches", "POST", {"ref": a.ref, "inputs": inputs})
    lines += [f"- skipped {repo}: {why}" for repo, why in skipped]
    waiting_forced = [r for r in need[slots:] if r in force]
    if waiting_forced:
        lines.append(f"- forced but no slot this round (dispatch again with the same --force): {', '.join(waiting_forced)}")
    for repo in sorted(force - set(need) - {r for r, _ in skipped}):
        c = cache.get(repo)
        lines.append(f"- forced {repo}: not started, " + ("not a tagged card on the Hub" if repo not in cards else
                     "its current programs are already measured" if c and measured(c) else "no programs"))
    print("\n".join(lines))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write("\n".join(lines) + "\n")


def cmd_experiment(a):
    n = 6 if a.fast else 3
    variants = [{"name": "card"}] + ([{"name": "nodraft", "execution": {"draft_depth": 0}}] if a.drafted else [])
    steps = (["perf:card:1"] * n + ["perf:card:1:long"] * n + ["c4:nodraft" if a.drafted else "c4:card"]
             + [f"llama@rocm.np1:{n}", f"llama@rocm.np1:{n}:long", "llamac4@rocm.nodraft"])
    # on the job: devlab_perf.sh reads an empty experiment-level llama_spec as "matched"
    job = {"name": "bench", "runner": "strix", "variants": variants, "steps": steps, **({"repeat_rows": 3} if a.fast else {}),
           **({} if a.llama_spec == "matched" else {"llama_spec": "" if a.llama_spec == "none" else a.llama_spec})}
    exp = {"card": f"{a.repo}@{a.revision}", "memory_bytes": a.memory_bytes, "kit": None, "llamacpp": a.llamacpp, "jobs": [job]}
    json.dump(exp, open(a.o, "w"), indent=1)
    print(json.dumps(exp, indent=1))


def cmd_check(a):
    res = json.load(open(os.path.join(a.out, "summary.json")))["results"]
    if a.steps:
        res = {k: v for k, v in res.items() if k.startswith("llama") == (a.steps == "llama")}
    bad = {k: v for k, v in res.items() if re.match(r"(FAIL|ERROR|not supported)", str(v), re.I) or "FAIL" in str(v)[:40]}
    for k, v in res.items():
        print(f"{k}: {v}")
    if bad or not res:
        sys.exit(f"{len(bad)} step(s) failed: {', '.join(bad) or 'no results'}")


def one(pattern):
    got = sorted(glob.glob(pattern))
    if len(got) != 1:
        sys.exit(f"expected one file {pattern}, found {got}")
    return got[0]


def presets_only_added(before, after):
    """None when after is before plus new presets that serve an existing preset's service, variant and programs (make_info.py
    build's device presets, e.g. chat-16gb from loom-skills' fleet/devices files: execution settings only, nothing the lock or
    the programs cover); else what else changed."""
    if {k: v for k, v in after.items() if k != "presets"} != {k: v for k, v in before.items() if k != "presets"}:
        return "outside presets"
    old, new = before.get("presets") or {}, after.get("presets") or {}
    changed = sorted(k for k in old if new.get(k) != old[k])
    if changed:
        return f"presets {', '.join(changed)} changed or removed"
    keys = lambda p: (p.get("service"), p.get("variant"), p.get("programs"))
    odd = sorted(k for k in new.keys() - old.keys() if keys(new[k]) not in {keys(p) for p in old.values()})
    return f"new presets {', '.join(odd)} serve something no existing preset does" if odd else None


def stale_memory_bytes(cl, pkg, memory_bytes):
    """["--memory-bytes", N] when make_info.py build would refuse the card's card.memory_bytes as the old build's (its gates
    measured other programs), with N the budget this bench ran with; else []."""
    info = json.load(open(os.path.join(pkg, "info.json"), encoding="utf-8"))
    measured = {g["programs_sha256"] for d in (info.get("devices") or {}).values() for g in (d.get("gates") or {}).values()
                if g.get("programs_sha256")}
    if not (info.get("card") or {}).get("memory_bytes") or not measured or cl.programs_sha256(pkg) in measured:
        return []
    print(f"card.memory_bytes {info['card']['memory_bytes']} is the old build's: --memory-bytes {memory_bytes}, this bench's budget")
    return ["--memory-bytes", str(memory_bytes)]


def cmd_ingest(a):
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
    api = HfApi()
    head = api.model_info(a.repo).sha
    if head != a.revision and not a.no_upload:
        sys.exit(f"{a.repo} moved from {a.revision[:12]} to {head[:12]} since this job fetched it: not ingested "
                 f"(the new revision is scheduled on its own)")
    card = os.path.join(a.skills, "skills", "loom-benchmark", "scripts", "card")
    out = os.path.abspath(a.out)
    pkg = tempfile.mkdtemp(prefix="card-")
    snapshot_download(a.repo, revision=a.revision, local_dir=pkg,
                      allow_patterns=["program/**", "gen/**", "*.json", "*.lock", "README.md", "REPORT.md", "weights.loom"])
    shutil.rmtree(os.path.join(pkg, ".cache"), ignore_errors=True)
    model_before = open(os.path.join(pkg, "model.json"), "rb").read()
    loom_port = "github.com/loom-fun/loom-port" in open(os.path.join(pkg, "README.md"), encoding="utf-8").read()
    py = sys.executable

    def run(*args):
        print("+", " ".join(args), flush=True)
        subprocess.run(args, check=True)

    run(py, os.path.join(card, "pull_devlab.py"), "--identity", out, "--device-out", os.path.join(out, "device.json"),
        "--hrx-out", os.path.join(out, "hrx.json"))
    llama = one(os.path.join(out, "perf_llamacpp-rocm.np1_n*.jsonl"))
    nm = re.search(r"_n(\d+)\.jsonl$", llama).group(1)
    args_file = next(p for p in (os.path.join(out, f"llamacpp_args-rocm.np1.n{nm}.txt"), os.path.join(out, "llamacpp_args-rocm.np1.txt"))
                     if os.path.exists(p))
    c4_loom = os.path.join(out, "c4_nodraft.txt" if os.path.exists(os.path.join(out, "c4_nodraft.txt")) else "c4_card.txt")
    ev = os.path.join(out, "ev_perf.json")
    run(py, os.path.join(card, "make_info.py"), "perf", "--loom-jsonl", os.path.join(out, "perf_card.jsonl"),
        "--llama-jsonl", llama, "--c4-loom", c4_loom, "--c4-llama", one(os.path.join(out, "c4_llamacpp-rocm*_n*.txt")),
        "--package", pkg, "--source-kind", "devlab", "--run", a.run, "--url", a.url,
        "--device", os.path.join(out, "device.json"), "--hrx-loom", os.path.join(out, "hrx.json"),
        "--baseline-version", f"llamacpp-rocm/{a.llamacpp}", "--baseline-args", open(args_file).read().strip(),
        "--fetched-programs", open(os.path.join(out, "programs_sha256.txt")).read().strip(), "--gpu", GPU, "-o", ev)
    run(py, os.path.join(card, "make_info.py"), "build", pkg, "--from-info", os.path.join(pkg, "info.json"), "--evidence", ev,
        *stale_memory_bytes(card_lib(a.skills), pkg, a.memory_bytes))
    model_changed = open(os.path.join(pkg, "model.json"), "rb").read() != model_before
    if model_changed:
        why = presets_only_added(json.loads(model_before), json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8")))
        if why:
            sys.exit(f"make_info.py build changed model.json ({why}): a card-only upload would not match its package; not uploaded")
    run(py, os.path.join(card, "render_card.py"), pkg)
    if loom_port:
        p = os.path.join(pkg, "README.md")
        s = LOOM_PORT_TEXT.sub(LOOM_PORT, open(p, encoding="utf-8").read(), count=1)
        open(p, "w", encoding="utf-8", newline="\n").write(s)
    if a.no_upload:
        print(f"not uploaded (--no-upload): the card is in {pkg}")
        return
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(pkg, f))
           for f in ("README.md", "info.json", "REPORT.md") + (("model.json",) if model_changed else ())
           if os.path.exists(os.path.join(pkg, f))]
    c = api.create_commit(a.repo, ops, parent_commit=a.revision,
                          commit_message="Strix Halo performance (DevLab)",
                          commit_description=f"devlab_perf.sh job {a.url}, ingested with make_info.py perf --source-kind devlab.")
    print(f"uploaded {a.repo}@{c.oid}")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(f"{a.repo}: Strix Halo performance uploaded ({c.oid[:12]})\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("schedule")
    s.add_argument("--skills", required=True); s.add_argument("--max", type=int, default=10)
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--cache"); s.add_argument("--ref", default="main"); s.add_argument("--dry-run", action="store_true")
    s.add_argument("--force", help="comma-separated loom-draft repos started even when earlier runs on their current programs "
                                   "failed (still not when measured, queued or running); first in line")
    e = sub.add_parser("experiment")
    e.add_argument("--repo", required=True); e.add_argument("--revision", required=True)
    e.add_argument("--memory-bytes", type=int, required=True); e.add_argument("--llamacpp", required=True)
    e.add_argument("--fast", type=int, default=0); e.add_argument("--drafted", type=int, default=0); e.add_argument("-o", required=True)
    e.add_argument("--llama-spec", default="matched", help='"matched", "none" or explicit llama.cpp drafting arguments')
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("--steps", choices=("card", "llama"), help="only Loom's steps or only llama.cpp's (default: all)")
    i = sub.add_parser("ingest")
    for k in ("--skills", "--repo", "--revision", "--out", "--run", "--url", "--llamacpp"):
        i.add_argument(k, required=True)
    i.add_argument("--memory-bytes", type=int, default=DEFAULT_MEMORY,
                   help="the bench's loom-serve budget: card.memory_bytes when the card's is the old build's")
    i.add_argument("--no-upload", action="store_true", help="write the card locally only (a test of the ingest)")
    a = ap.parse_args()
    {"schedule": cmd_schedule, "experiment": cmd_experiment, "check": cmd_check, "ingest": cmd_ingest}[a.cmd](a)


if __name__ == "__main__":
    main()
