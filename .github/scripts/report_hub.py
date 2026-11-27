#!/usr/bin/env python3
"""What Hugging Face says about the report's claims (no LLM, no GPU): the loom-draft cards and their Strix Halo speed.

  report_hub.py [--support loom_next/support.json] -o hub.json

  * the loom-draft cards tagged loom-reference-set and loom-target-set (what was ported and uploaded);
  * per reference model published on loom-fun, the Strix Halo speedup over llama.cpp of its loom-draft card (built by
    loom-next) against its loom-fun card (built by loom-skills' agent): the geometric mean of loom / llama.cpp over the
    timed metrics both cards measured, from their DevLab sessions (else any session) of info.json. A loom-draft card
    whose programs are the loom-fun card's carries the loom-fun session itself (same source): that is "same programs",
    not a measurement. Only loom-draft sessions from a source the loom-fun card doesn't have count as "measured";
  * how many target cards devlab-bench has measured so far, and their speedups.

Each loom-draft card with a measurement also keeps its speedup per timed metric (metrics / draft_metrics), for the
page's per-workload chart.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
import statistics

from huggingface_hub import HfApi, hf_hub_download

DRAFT, FUN = "loom-draft", "loom-fun"
TAGS = {"reference": "loom-reference-set", "target": "loom-target-set"}
GPU = "strix-halo"
TIMED = ("decode", "decode_2k", "decode_32k", "prefill_1k", "prefill_2k", "prefill_8k", "prefill_16k", "prefill_32k",
         "streams4")


def info(repo):
    try:
        return json.load(open(hf_hub_download(repo, "info.json"), encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(f"{repo}: no info.json ({type(e).__name__})")
        return None


def sessions(card):
    return ((((card or {}).get("devices") or {}).get(GPU) or {}).get("performance") or {}).get("sessions") or []


def headline(card, exclude=()):
    """{metric: (loom, llama.cpp)} on Strix Halo: per metric the last DevLab session that measured it, else the last
    session; sessions from a source in EXCLUDE are skipped."""
    sources = (card or {}).get("sources") or {}
    out, devlab = {}, {}
    for s in sessions(card):
        if s.get("source") in exclude:
            continue
        dl = (sources.get(s.get("source")) or {}).get("kind") == "devlab"
        for k, m in (s.get("metrics") or {}).items():
            if k in TIMED and m.get("loom") and m.get("baseline"):
                (devlab if dl else out)[k] = (m["loom"], m["baseline"])
    return devlab or out, bool(devlab)


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def score(metrics, keys):
    return geomean([metrics[k][0] / metrics[k][1] for k in keys])


def per_metric(metrics):
    return {k: round(metrics[k][0] / metrics[k][1], 3) for k in sorted(metrics, key=TIMED.index)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--support", default=os.path.join("loom_next", "support.json"))
    ap.add_argument("-o", required=True)
    a = ap.parse_args()
    api = HfApi()
    cards = {k: sorted(m.id for m in api.list_models(author=DRAFT, filter=t)) for k, t in TAGS.items()}
    support = json.load(open(a.support, encoding="utf-8"))["models"]
    published = sorted(k for k, v in support.items() if v.get("source") == FUN)

    repos = sorted(set(cards["reference"]) | set(cards["target"]) | {f"{FUN}/{k}" for k in published})
    with cf.ThreadPoolExecutor(16) as ex:
        infos = dict(zip(repos, ex.map(info, repos)))

    pairs = []
    for name in published:
        d, f = f"{DRAFT}/{name}", f"{FUN}/{name}"
        row = {"model": name, "draft": d in cards["reference"], "kind": "none"}
        fun_sources = {s.get("source") for s in sessions(infos.get(f))}
        fun_programs = {s.get("programs_sha256") for s in sessions(infos.get(f))} - {None}
        draft_programs = {s.get("programs_sha256") for s in sessions(infos.get(d))} - {None}
        fm, f_dl = headline(infos.get(f))
        dm, d_dl = headline(infos.get(d), exclude=fun_sources)
        keys = sorted(set(dm) & set(fm), key=TIMED.index)
        if keys:
            row |= {"kind": "measured", "metrics": keys, "draft_speedup": round(score(dm, keys), 3),
                    "fun_speedup": round(score(fm, keys), 3), "draft_devlab": d_dl, "fun_devlab": f_dl,
                    "draft_metrics": per_metric(dm)}
            row["ratio"] = round(row["draft_speedup"] / row["fun_speedup"], 3)
        elif draft_programs and draft_programs <= fun_programs:
            row["kind"] = "same_programs"
            if fm:
                row["fun_speedup"] = round(score(fm, list(fm)), 3)
                row["draft_metrics"] = per_metric(fm)
        pairs.append(row)
    ratios = [p["ratio"] for p in pairs if "ratio" in p]
    kinds = {k: sum(p["kind"] == k for p in pairs) for k in ("measured", "same_programs", "none")}

    targets = []
    for repo in cards["target"]:
        m, dl = headline(infos.get(repo))
        if m:
            targets.append({"repo": repo, "speedup": round(score(m, list(m)), 3), "devlab": dl, "metrics": per_metric(m)})
    t_speed = [t["speedup"] for t in targets]

    out = {
        "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cards": {k: len(v) for k, v in cards.items()},
        "reference": {"published": len(published), "kinds": kinds, "compared": len(ratios),
                      "ratio_median": round(statistics.median(ratios), 3) if ratios else None,
                      "ratio_geomean": round(geomean(ratios), 3) if ratios else None,
                      "within_5pct": sum(abs(r - 1) <= 0.05 for r in ratios),
                      "within_10pct": sum(abs(r - 1) <= 0.10 for r in ratios),
                      "pairs": pairs},
        "target": {"measured": len(targets),
                   "speedup_median": round(statistics.median(t_speed), 3) if t_speed else None,
                   "faster": sum(s > 1 for s in t_speed), "cards": targets},
    }
    json.dump(out, open(a.o, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("reference", "target")}
                     | {"reference": {k: v for k, v in out["reference"].items() if k != "pairs"},
                        "target": {k: v for k, v in out["target"].items() if k != "cards"}}, indent=1))


if __name__ == "__main__":
    main()
