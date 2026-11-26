#!/usr/bin/env python3
"""The target set's coverage: `port` on every model of loom_next/targets.json, JOBS at a time, timed (no LLM).

  report_coverage.py [--targets loom_next/targets.json] [--jobs 10] [--limit N] [--timeout 600] -o coverage.json

Run from the repo root with corpus/ removed (port must not read it). Every entry counts as its own model. Entries whose
Q4_K_M repo an earlier rank already has are ported once, and share that result ("same_repo_as": the earlier rank).
A model is ported when port builds it with a full tokenizer.json. Every other model gets the reason of report.md's
table, from the port log:
  arch       a new architecture (a `stop: port op arch:X` line)
  tokenizer  built, but with no tokenizer.json: not generated from the GGUF, none found on Hugging Face (tokenizer_min.json only)
  chat       the only stops are about the chat block
  feature    a new feature of a known architecture (other `stop: port op` units)
  other      other generator warnings, a failed build, a timeout
"stops" counts the port's stop lines: a model not ported with none (a timeout, a download error) has no verdict.
"""
import argparse
import collections
import concurrent.futures as cf
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REASONS = ("arch", "tokenizer", "chat", "feature", "other")


def classify(status, log):
    """(ported, reason, detail) of one port log."""
    if status == "ok":
        if "[3] tokenizer_min.json" in log:
            return False, "tokenizer", "no tokenizer.json: not generated from the GGUF, none on Hugging Face"
        return True, None, None
    stops = [ln.strip()[len("stop: "):] for ln in log.splitlines() if ln.strip().startswith("stop: ")]
    archs = [s.split("arch:", 1)[1] for s in stops if s.startswith("port op arch:")]
    units = [s[len("port op "):] for s in stops if s.startswith("port op ") and not s.startswith("port op arch:")]
    chat = [s for s in stops if "chat" in s]
    other = [s for s in stops if not s.startswith("port op ") and "chat" not in s]
    if archs:
        return False, "arch", archs[0]
    if units:
        return False, "feature", units[0][:120]
    if other:
        return False, "other", other[0][:160]
    if chat:
        return False, "chat", chat[0][:160]
    tail = [ln for ln in log.strip().splitlines() if ln.strip()][-1:] or [status]
    return False, "other", tail[0].strip()[:160]


def one(m, root, timeout):
    work = os.path.join(root, f"{m['rank']:03d}")
    cmd = [sys.executable, "-m", "loom_next", "port", m["q4_repo"], "--quant", "Q4_K_M", "--out", work]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, text=True,
                           encoding="utf-8", errors="replace")
        log, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
    secs = round(time.time() - t0, 1)
    ok = rc == 0 and os.path.isdir(os.path.join(work, "pkg"))
    shutil.rmtree(work, ignore_errors=True)
    status = "ok" if ok else ("needs_llm" if "needs an LLM" in log else ("timeout" if rc == "timeout" else "failed"))
    ported, reason, detail = classify(status, log)
    stops = sum(ln.strip().startswith("stop: ") for ln in log.splitlines())
    return {"rank": m["rank"], "model": m["model"], "repo": m["q4_repo"], "arch": m.get("arch"), "status": status,
            "ported": ported, "reason": reason, "detail": detail, "stops": stops, "seconds": secs,
            "log_tail": log.strip()[-1500:]}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", default=os.path.join("loom_next", "targets.json"))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="only the first N ranks (a quick test)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    if os.path.isdir("corpus"):
        sys.exit("remove corpus/ first: port must not read it")

    models = json.load(open(a.targets, encoding="utf-8"))["models"]
    if a.limit:
        models = models[:a.limit]
    first, todo, shared = {}, [], []
    for m in models:
        if m["q4_repo"] in first:
            shared.append(m)
        else:
            first[m["q4_repo"]] = m["rank"]
            todo.append(m)
    rows = []

    root = tempfile.mkdtemp(prefix="report-coverage-")
    started, t0 = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), time.time()
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(one, m, root, a.timeout): m for m in todo}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            m = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"rank": m["rank"], "model": m["model"], "repo": m["q4_repo"], "arch": m.get("arch"),
                     "status": "runner_error", "ported": False, "reason": "other", "detail": repr(e)[:160], "stops": 0,
                     "seconds": None}
            rows.append(r)
            print(f"[{i}/{len(todo)}] {time.time() - t0:6.0f}s {'ported' if r['ported'] else r['reason']:9} "
                  f"{r['seconds'] or '-':>6}s #{r['rank']} {r['repo']}  {r['detail'] or ''}", flush=True)
    wall = round(time.time() - t0, 1)
    shutil.rmtree(root, ignore_errors=True)
    by_rank = {r["rank"]: r for r in rows}
    for m in shared:
        rows.append(by_rank[first[m["q4_repo"]]] | {"rank": m["rank"], "model": m["model"], "arch": m.get("arch"),
                                                   "same_repo_as": first[m["q4_repo"]], "seconds": None})
    rows.sort(key=lambda r: r["rank"])

    ported = [r for r in rows if r["ported"]]
    secs = [r["seconds"] for r in ported if r["seconds"] is not None]
    by_reason = collections.Counter(r["reason"] for r in rows if not r["ported"])
    archs = collections.Counter(r["detail"] for r in rows if r["reason"] == "arch")
    summary = {
        "started": started, "wall_seconds": wall, "jobs": a.jobs, "targets": len(models), "repos": len(todo),
        "ported": len(ported), "not_ported": len(rows) - len(ported),
        "reasons": {k: by_reason.get(k, 0) for k in REASONS},
        "new_archs": {"count": len(archs), "models": sum(archs.values()),
                      "top": [{"arch": k, "models": v} for k, v in archs.most_common(11)]},
        "seconds": {"median": statistics.median(secs) if secs else None, "p90": pct(secs, 0.9),
                    "max": max(secs) if secs else None, "min": min(secs) if secs else None,
                    "per_model_wall": round(wall / len(secs), 1) if secs else None,
                    "all": sorted(secs)},
    }
    json.dump({"summary": summary, "models": rows}, open(a.o, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "seconds"} | {"seconds": {k: v for k, v in summary["seconds"].items() if k != "all"}}, indent=1))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"## Target set coverage\n\nported {len(ported)}/{len(models)} ({len(todo)} Q4_K_M repos) in {wall:.0f} s, "
                    f"{a.jobs} at a time; median {summary['seconds']['median']} s, slowest {summary['seconds']['max']} s\n\n"
                    + "".join(f"- {k}: {v}\n" for k, v in summary["reasons"].items()))


if __name__ == "__main__":
    main()
