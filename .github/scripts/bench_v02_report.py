#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Aggregate v0.2.0 Strix Halo benchmarks from loom-draft and compare to v0.1.0.

Reads bench_v02.json from the lp_0.2.0 branch of every loom-draft model repo
and compares against v0.1.0 Strix Halo numbers (from a local archive
summary.json created by draft_freeze_v01.py archive, or live from tag lp_0.1.0).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from devlab_bench_v02 import SET_TAGS, V02_BRANCH  # noqa: E402
from draft_freeze_v01 import (  # noqa: E402
    DEFAULT_TAG as V01_TAG,
    ORG,
    TIMED_METRICS,
    append_summary,
    extract_v01_strix_metrics,
    geomean,
    utc_now_iso,
)


def summarize_records(
    v02_by_repo: Dict[str, Dict[str, Any]],
    v01_by_repo: Dict[str, Dict[str, Any]],
    org: str = ORG,
    branch: str = V02_BRANCH,
) -> Dict[str, Any]:
    """Compute aggregate v0.2.0 vs llama.cpp and v0.2.0 vs v0.1.0 statistics."""
    rows: List[Dict[str, Any]] = []
    vs_llama_all: List[float] = []
    vs_v01_all: List[float] = []
    per_metric_vs_llama: Dict[str, List[float]] = {}
    per_metric_vs_v01: Dict[str, List[float]] = {}

    for repo in sorted(v02_by_repo):
        rec = v02_by_repo[repo]
        metrics = rec.get("metrics") or {}
        v01_entry = v01_by_repo.get(repo) or {}
        v01_metrics = v01_entry.get("metrics") or {}

        speedups: List[float] = []
        v02_v01_ratios: List[float] = []
        metric_rows: Dict[str, Dict[str, Any]] = {}
        for key in TIMED_METRICS:
            m = metrics.get(key) or {}
            v01_m = v01_metrics.get(key) or {}
            loom_v02 = m.get("loom")
            llama_v02 = m.get("baseline")
            loom_v01 = v01_m.get("loom")
            if loom_v02 is None and loom_v01 is None:
                continue
            item: Dict[str, Any] = {
                "loom_v02": loom_v02,
                "baseline_v02": llama_v02,
                "loom_v01": loom_v01,
            }
            if loom_v02 and llama_v02:
                sp = round(loom_v02 / llama_v02, 4)
                item["vs_llama"] = sp
                speedups.append(sp)
                per_metric_vs_llama.setdefault(key, []).append(sp)
            if loom_v02 and loom_v01:
                ratio = round(loom_v02 / loom_v01, 4)
                item["vs_v01"] = ratio
                v02_v01_ratios.append(ratio)
                per_metric_vs_v01.setdefault(key, []).append(ratio)
            metric_rows[key] = item

        g_llama = round(geomean(speedups), 4) if speedups else None
        g_v01 = round(geomean(v02_v01_ratios), 4) if v02_v01_ratios else None
        if g_llama is not None:
            vs_llama_all.append(g_llama)
        if g_v01 is not None:
            vs_v01_all.append(g_v01)

        rows.append(
            {
                "repo": repo,
                "model_name": (rec.get("package") or {}).get("model_name"),
                "context_capacity": (rec.get("package") or {}).get("context_capacity"),
                "prefill_capacity": (rec.get("package") or {}).get("prefill_capacity"),
                "toolchain_sha": ((rec.get("toolchain") or {}).get("sha256") or "")[
                    :16
                ],
                "vs_llama_geomean": g_llama,
                "vs_v01_geomean": g_v01,
                "exact_parity": (rec.get("parity") or {}).get("exact_text_match"),
                "metrics": metric_rows,
            }
        )

    per_workload = {}
    for key in TIMED_METRICS:
        ll = per_metric_vs_llama.get(key) or []
        v1 = per_metric_vs_v01.get(key) or []
        if ll or v1:
            per_workload[key] = {
                "count_vs_llama": len(ll),
                "median_vs_llama": round(statistics.median(ll), 4) if ll else None,
                "count_vs_v01": len(v1),
                "median_vs_v01": round(statistics.median(v1), 4) if v1 else None,
            }

    return {
        "schema": "loom-port/report/v0.2/1",
        "generated": utc_now_iso(),
        "org": org,
        "branch": branch,
        "measured_v02": len(rows),
        "compared_vs_llama": len(vs_llama_all),
        "compared_vs_v01": len(vs_v01_all),
        "faster_than_llama": sum(1 for x in vs_llama_all if x > 1.0),
        "faster_than_v01": sum(1 for x in vs_v01_all if x > 1.0),
        "vs_llama_median": (
            round(statistics.median(vs_llama_all), 4) if vs_llama_all else None
        ),
        "vs_llama_geomean": (round(geomean(vs_llama_all), 4) if vs_llama_all else None),
        "vs_v01_median": (
            round(statistics.median(vs_v01_all), 4) if vs_v01_all else None
        ),
        "vs_v01_geomean": round(geomean(vs_v01_all), 4) if vs_v01_all else None,
        "per_workload": per_workload,
        "models": rows,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# Loom Port v0.2.0 Strix Halo Report (`{report['org']}@{report['branch']}`)",
        "",
        f"- Generated: `{report['generated']}`",
        f"- Measured in v0.2.0: **{report['measured_v02']}**",
        f"- vs `llama.cpp`: median **{report['vs_llama_median']}x**, "
        f"geomean **{report['vs_llama_geomean']}x** "
        f"({report['faster_than_llama']}/{report['compared_vs_llama']} faster)",
        f"- vs Loom v0.1.0: median **{report['vs_v01_median']}x**, "
        f"geomean **{report['vs_v01_geomean']}x** "
        f"({report['faster_than_v01']}/{report['compared_vs_v01']} faster)",
        "",
        "## Per-Workload Summary",
        "",
        "| Workload | Models (vs llama.cpp) | Median v0.2.0 / llama.cpp | Models (vs v0.1.0) | Median v0.2.0 / v0.1.0 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, entry in (report.get("per_workload") or {}).items():
        lines.append(
            f"| `{key}` | {entry['count_vs_llama']} | {entry['median_vs_llama']}x | "
            f"{entry['count_vs_v01']} | {entry['median_vs_v01']}x |"
        )
    lines.extend(
        [
            "",
            "## Per-Model Summary",
            "",
            "| Repo | Ctx/Prefill | v0.2.0 / llama.cpp | v0.2.0 / v0.1.0 | Greedy Parity |",
            "| --- | --- | ---: | ---: | --- |",
        ]
    )
    for row in report.get("models") or []:
        ll = f"{row['vs_llama_geomean']:.2f}x" if row["vs_llama_geomean"] else "-"
        v1 = f"{row['vs_v01_geomean']:.2f}x" if row["vs_v01_geomean"] else "-"
        lines.append(
            f"| `{row['repo']}` | `{row['context_capacity']}/{row['prefill_capacity']}` "
            f"| {ll} | {v1} | `{row['exact_parity']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--org", default=ORG)
    parser.add_argument("--branch", default=V02_BRANCH)
    parser.add_argument("--v01-tag", default=V01_TAG)
    parser.add_argument(
        "--v01-archive-summary",
        help="Optional summary.json from draft_freeze_v01.py archive (avoids Hub reads)",
    )
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("-o", "--output-json", required=True)
    parser.add_argument("--output-md")
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    repos_set = set()
    for tag in SET_TAGS:
        for model in api.list_models(author=args.org, filter=tag, limit=5000):
            repos_set.add(model.id)
    repos = sorted(repos_set)

    v01_by_repo: Dict[str, Dict[str, Any]] = {}
    if args.v01_archive_summary and Path(args.v01_archive_summary).is_file():
        archive = json.loads(Path(args.v01_archive_summary).read_text(encoding="utf-8"))
        v01_by_repo = archive.get("by_repo") or {}

    def fetch_one(
        repo: str,
    ) -> Tuple[str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        v02_rec = None
        v01_rec = None
        try:
            p = hf_hub_download(repo, "bench_v02.json", revision=args.branch)
            v02_rec = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            v02_rec = None
        if v02_rec is not None and repo not in v01_by_repo:
            try:
                p1 = hf_hub_download(repo, "info.json", revision=args.v01_tag)
                info = json.loads(Path(p1).read_text(encoding="utf-8"))
                metrics, devlab, base = extract_v01_strix_metrics(info)
                v01_rec = {
                    "devlab": devlab,
                    "baseline_version": base,
                    "metrics": metrics,
                }
            except Exception:  # noqa: BLE001
                v01_rec = None
        return repo, v02_rec, v01_rec

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        fetched = list(pool.map(fetch_one, repos))

    v02_by_repo: Dict[str, Dict[str, Any]] = {}
    for repo, v02_rec, v01_rec in fetched:
        if v02_rec is not None:
            v02_by_repo[repo] = v02_rec
        if v01_rec is not None:
            v01_by_repo[repo] = v01_rec

    report = summarize_records(
        v02_by_repo, v01_by_repo, org=args.org, branch=args.branch
    )
    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(report)
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    append_summary(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
