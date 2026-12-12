#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Freeze and archive loom-port v0.1.0 repos and benchmark data on loom-draft.

Subcommands:
  tag      Create an immutable git tag (default: lp_0.1.0) on every loom-draft
           model repo's current main commit before any v0.2.0 work begins.
  archive  Export every repo's v0.1.0 metadata, cards, and info.json benchmark
           records to a local archive (and optionally a Hugging Face dataset
           repo) so 0.1.0 numbers survive any future Hub changes and can be
           compared offline against v0.2.0.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tarfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

ORG = "loom-draft"
DEFAULT_TAG = "lp_0.1.0"
GPU = "strix-halo"
ARCHIVE_FILES = (
    "info.json",
    "REPORT.md",
    "README.md",
    "llm_config.json",
    "model.json",
    "model.json.lock",
)
TIMED_METRICS = (
    "decode",
    "decode_2k",
    "decode_32k",
    "prefill_1k",
    "prefill_2k",
    "prefill_8k",
    "prefill_16k",
    "prefill_32k",
    "streams4",
)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append_summary(markdown: str) -> None:
    print(markdown, flush=True)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")


def extract_v01_strix_metrics(
    info: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], bool, Optional[str]]:
    """Extract Strix Halo metrics from a v0.1.0 info.json.

    Prefers DevLab sessions over non-DevLab sessions per metric, matching the
    legacy report_hub.py selection rule. Returns (metrics_by_key, is_devlab,
    baseline_version).
    """
    if not isinstance(info, dict):
        return {}, False, None
    perf = ((info.get("devices") or {}).get(GPU) or {}).get("performance") or {}
    sessions = perf.get("sessions") or []
    sources = info.get("sources") or {}
    baseline_version = (perf.get("baseline") or {}).get("version")

    all_metrics: Dict[str, Dict[str, Any]] = {}
    devlab_metrics: Dict[str, Dict[str, Any]] = {}
    for session in sessions:
        if not isinstance(session, dict):
            continue
        source_info = sources.get(session.get("source")) or {}
        is_devlab = source_info.get("kind") == "devlab"
        target = devlab_metrics if is_devlab else all_metrics
        for key, entry in (session.get("metrics") or {}).items():
            if key not in TIMED_METRICS or not isinstance(entry, dict):
                continue
            loom_val = entry.get("loom")
            base_val = entry.get("baseline")
            if loom_val:
                item: Dict[str, Any] = {
                    "loom": float(loom_val),
                    "baseline": float(base_val) if base_val else None,
                    "programs_sha256": session.get("programs_sha256"),
                    "source": session.get("source"),
                }
                if base_val:
                    item["speedup"] = round(float(loom_val) / float(base_val), 4)
                target[key] = item
    chosen = devlab_metrics or all_metrics
    return chosen, bool(devlab_metrics), baseline_version


def geomean(values: Sequence[float]) -> Optional[float]:
    positives = [v for v in values if v and v > 0]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def _filter_repos(
    models: Sequence[Any], only: Optional[str]
) -> List[Tuple[str, str, List[str]]]:
    wanted = None
    if only:
        wanted = {
            item.strip().split("/")[-1].lower()
            for item in only.split(",")
            if item.strip()
        }
    out: List[Tuple[str, str, List[str]]] = []
    for model in models:
        repo_id = model.id
        short = repo_id.split("/")[-1]
        if wanted is not None and short.lower() not in wanted:
            continue
        out.append((repo_id, getattr(model, "sha", "") or "", list(model.tags or [])))
    out.sort(key=lambda item: item[0].lower())
    return out


def tag_one_repo(
    api: Any,
    repo_id: str,
    head_sha: str,
    tag: str,
    dry_run: bool,
    force: bool = False,
) -> Dict[str, Any]:
    """Ensure git tag TAG exists on REPO_ID at HEAD_SHA without mutating main."""
    refs = api.list_repo_refs(repo_id, repo_type="model")
    existing = {t.name: t.target_commit for t in (refs.tags or [])}
    if tag in existing:
        existing_sha = existing[tag]
        if existing_sha == head_sha:
            return {
                "repo": repo_id,
                "status": "already_tagged",
                "sha": head_sha,
                "tag": tag,
            }
        if not force:
            return {
                "repo": repo_id,
                "status": "tag_exists_different_sha",
                "sha": head_sha,
                "existing_sha": existing_sha,
                "tag": tag,
            }
    if dry_run:
        return {
            "repo": repo_id,
            "status": "would_tag",
            "sha": head_sha,
            "tag": tag,
        }
    if tag in existing and force:
        api.delete_tag(repo_id, tag=tag, repo_type="model")
    api.create_tag(
        repo_id,
        tag=tag,
        revision=head_sha,
        tag_message=f"Freeze loom-port v0.1.0 snapshot ({head_sha[:12]})",
        repo_type="model",
    )
    return {
        "repo": repo_id,
        "status": "tagged",
        "sha": head_sha,
        "tag": tag,
    }


def cmd_tag(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

    api = HfApi()
    models = list(api.list_models(author=args.org, expand=["sha", "tags"], limit=5000))
    selected = _filter_repos(models, args.only)
    results: List[Dict[str, Any]] = []

    def work(item: Tuple[str, str, List[str]]) -> Dict[str, Any]:
        repo_id, sha, tags = item
        try:
            if not sha:
                sha = api.model_info(repo_id).sha
            res = tag_one_repo(
                api, repo_id, sha, args.tag, dry_run=args.dry_run, force=args.force
            )
            res["tags"] = tags
            return res
        except Exception as exc:  # noqa: BLE001
            return {
                "repo": repo_id,
                "status": "error",
                "sha": sha,
                "tag": args.tag,
                "error": f"{type(exc).__name__}: {exc}",
            }

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(work, selected))

    counts: Dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    report = {
        "generated": utc_now_iso(),
        "org": args.org,
        "tag": args.tag,
        "dry_run": args.dry_run,
        "total": len(results),
        "counts": counts,
        "repos": results,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n", "utf-8")

    lines = [
        f"## Freeze `{args.org}` at tag `{args.tag}`"
        + (" (dry run)" if args.dry_run else ""),
        "",
        f"- Repos scanned: {len(results)}",
    ]
    for status, count in sorted(counts.items()):
        lines.append(f"- `{status}`: {count}")
    errors = [
        r for r in results if r["status"] in ("error", "tag_exists_different_sha")
    ]
    if errors:
        lines.append("")
        lines.append("### Attention required")
        for row in errors[:30]:
            detail = row.get("error") or (
                f"tag at {row.get('existing_sha', '')[:12]}, HEAD at {row['sha'][:12]}"
            )
            lines.append(f"- `{row['repo']}` ({row['status']}): {detail}")
    append_summary("\n".join(lines))
    return 1 if any(r["status"] == "error" for r in results) else 0


def archive_one_repo(
    api: Any,
    download_fn: Any,
    repo_id: str,
    head_sha: str,
    tags: List[str],
    revision: str,
    fallback_main: bool,
    out_root: Path,
) -> Dict[str, Any]:
    """Download key v0.1.0 metadata/benchmark files for one repo."""
    short = repo_id.split("/")[-1]
    dest = out_root / "repos" / short
    dest.mkdir(parents=True, exist_ok=True)

    refs = api.list_repo_refs(repo_id, repo_type="model")
    tag_map = {t.name: t.target_commit for t in (refs.tags or [])}
    chosen_rev = revision
    resolved_sha = tag_map.get(revision)
    if resolved_sha is None:
        if revision == "main":
            resolved_sha = head_sha
        elif fallback_main:
            chosen_rev = "main"
            resolved_sha = head_sha
        else:
            return {
                "repo": repo_id,
                "status": "missing_revision",
                "revision": revision,
                "tags": tags,
            }

    downloaded: List[str] = []
    for filename in ARCHIVE_FILES:
        try:
            cached = download_fn(
                repo_id=repo_id,
                filename=filename,
                revision=chosen_rev,
                repo_type="model",
            )
        except Exception:  # noqa: BLE001
            continue
        shutil.copy2(cached, dest / filename)
        downloaded.append(filename)

    info_data = None
    info_path = dest / "info.json"
    if info_path.is_file():
        try:
            info_data = json.loads(info_path.read_text(encoding="utf-8"))
        except ValueError:
            info_data = None

    metrics, is_devlab, baseline_version = extract_v01_strix_metrics(info_data)
    speedups = [m["speedup"] for m in metrics.values() if m.get("speedup")]
    return {
        "repo": repo_id,
        "name": short,
        "status": "ok",
        "revision": chosen_rev,
        "sha": resolved_sha,
        "tags": tags,
        "files": downloaded,
        "devlab": is_devlab,
        "baseline_version": baseline_version,
        "metrics": metrics,
        "speedup_geomean": round(geomean(speedups), 4) if speedups else None,
    }


def cmd_archive(args: argparse.Namespace) -> int:
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    models = list(api.list_models(author=args.org, expand=["sha", "tags"], limit=5000))
    selected = _filter_repos(models, args.only)

    def work(item: Tuple[str, str, List[str]]) -> Dict[str, Any]:
        repo_id, sha, tags = item
        try:
            if not sha:
                sha = api.model_info(repo_id).sha
            return archive_one_repo(
                api,
                hf_hub_download,
                repo_id,
                sha,
                tags,
                revision=args.revision,
                fallback_main=args.fallback_main,
                out_root=out_root,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "repo": repo_id,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(work, selected))

    measured = [r for r in rows if r.get("metrics")]
    speedups = [r["speedup_geomean"] for r in measured if r.get("speedup_geomean")]
    manifest = {
        "schema": "loom-port/archive/v0.1/1",
        "generated": utc_now_iso(),
        "org": args.org,
        "requested_revision": args.revision,
        "total_repos": len(rows),
        "archived_repos": sum(1 for r in rows if r["status"] == "ok"),
        "measured_strix_halo": len(measured),
        "speedup_median": (round(statistics.median(speedups), 4) if speedups else None),
        "speedup_geomean": round(geomean(speedups), 4) if speedups else None,
        "repos": rows,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "schema": manifest["schema"],
        "generated": manifest["generated"],
        "org": args.org,
        "requested_revision": args.revision,
        "total_repos": manifest["total_repos"],
        "archived_repos": manifest["archived_repos"],
        "measured_strix_halo": manifest["measured_strix_halo"],
        "speedup_median": manifest["speedup_median"],
        "speedup_geomean": manifest["speedup_geomean"],
        "by_repo": {
            r["repo"]: {
                "sha": r.get("sha"),
                "revision": r.get("revision"),
                "tags": r.get("tags", []),
                "devlab": r.get("devlab", False),
                "baseline_version": r.get("baseline_version"),
                "speedup_geomean": r.get("speedup_geomean"),
                "metrics": r.get("metrics", {}),
            }
            for r in rows
            if r["status"] == "ok"
        },
    }
    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    tarball_path = out_root / f"{args.revision}-archive.tar.gz"
    with tarfile.open(tarball_path, "w:gz") as tar:
        tar.add(manifest_path, arcname="manifest.json")
        tar.add(summary_path, arcname="summary.json")
        repos_dir = out_root / "repos"
        if repos_dir.is_dir():
            tar.add(repos_dir, arcname="repos")

    if args.upload_dataset and not args.dry_run:
        api.create_repo(
            args.upload_dataset,
            repo_type="dataset",
            exist_ok=True,
        )
        prefix = args.revision.replace("/", "_")
        ops = [
            CommitOperationAdd(
                path_in_repo=f"{prefix}/manifest.json",
                path_or_fileobj=str(manifest_path),
            ),
            CommitOperationAdd(
                path_in_repo=f"{prefix}/summary.json",
                path_or_fileobj=str(summary_path),
            ),
            CommitOperationAdd(
                path_in_repo=f"{prefix}/{tarball_path.name}",
                path_or_fileobj=str(tarball_path),
            ),
        ]
        commit = api.create_commit(
            args.upload_dataset,
            ops,
            repo_type="dataset",
            commit_message=f"Archive {args.org} at {args.revision}",
        )
        print(f"Uploaded archive to dataset {args.upload_dataset}@{commit.oid}")

    append_summary(
        "\n".join(
            [
                f"## Archive `{args.org}` at `{args.revision}`",
                "",
                f"- Repos archived: {manifest['archived_repos']} / {manifest['total_repos']}",
                f"- Strix Halo measured (v0.1.0): {manifest['measured_strix_halo']}",
                f"- Median speedup vs llama.cpp: {manifest['speedup_median']}",
                f"- Archive tarball: `{tarball_path.name}`",
            ]
        )
    )
    return 1 if any(r["status"] == "error" for r in rows) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tag = sub.add_parser("tag", help="Tag every loom-draft repo at HEAD")
    p_tag.add_argument("--org", default=ORG)
    p_tag.add_argument("--tag", default=DEFAULT_TAG)
    p_tag.add_argument(
        "--only", help="Comma-separated repo names (with or without org)"
    )
    p_tag.add_argument("--jobs", type=int, default=8)
    p_tag.add_argument("--dry-run", action="store_true")
    p_tag.add_argument("--force", action="store_true")
    p_tag.add_argument("-o", "--output", help="Write JSON tag report")

    p_arch = sub.add_parser("archive", help="Export v0.1.0 data to an archive")
    p_arch.add_argument("--org", default=ORG)
    p_arch.add_argument("--revision", default=DEFAULT_TAG)
    p_arch.add_argument(
        "--fallback-main",
        action="store_true",
        help="Read main if --revision tag is missing (useful for dry runs)",
    )
    p_arch.add_argument("--only", help="Comma-separated repo names")
    p_arch.add_argument("--jobs", type=int, default=12)
    p_arch.add_argument("--out", required=True, help="Output archive directory")
    p_arch.add_argument(
        "--upload-dataset",
        help="Optional HF dataset repo (e.g. loom-draft/lp-0.1.0-archive)",
    )
    p_arch.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "tag":
        return cmd_tag(args)
    return cmd_archive(args)


if __name__ == "__main__":
    raise SystemExit(main())
