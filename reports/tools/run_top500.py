#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Read-only top-500 (target=500 non-skipped) Hugging Face LLM GGUF conversion experiment.

Uses .github/workflows/scripts from this checkout and the loom-port on PATH; writes to
$TOP500_ROOT (default /tmp/top500-loom-port):
  - discovery: filter="gguf", sort="downloads", draft_sync.is_llm_model()
  - quant preference: loom_draft.DEFAULT_QUANT (Q4_K_XL, Q4_K_M, Q8_0, ...)
  - deterministic disambiguation + dspark/lora sidecar exclusion + size-aware fallback
  - max_gb: 50.0, prefill_capacity: 512
  - header-only sparse GGUF fetching via loom_draft.resolve_checkpoint()
  - target: EXACTLY 500 non-skipped models attempted in exact download-rank order

NEVER uploads anything to Hugging Face.
"""

import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import draft_sync  # noqa: E402
import loom_draft  # noqa: E402

ROOT = Path(os.environ.get("TOP500_ROOT", "/tmp/top500-loom-port"))
LOOM_PORT = shutil.which("loom-port") or sys.exit("loom-port not found on PATH")
WORK_ROOT = ROOT / "work"
OUT_SUMMARY = ROOT / "summary.json"
OUT_JSONL = ROOT / "results.jsonl"

TARGET_ATTEMPTED = 500
SORT = "downloads"
QUANT = loom_draft.DEFAULT_QUANT
MAX_GB = 50.0
PREFILL_CAPACITY = loom_draft.DEFAULT_PREFILL_CAPACITY
EXPORT_TIMEOUT = 300
WORKERS = 8
BATCH_SIZE = 48

QUANT_TOKENS = [q.strip() for q in QUANT.split(",") if q.strip()]


def extract_quant_label(filename):
    """Extract normalized quant label matching DEFAULT_QUANT priority order."""
    base = Path(filename).name
    for q in QUANT_TOKENS:
        if re.search(rf"(?:^|[/._-])UD-{re.escape(q)}(?![A-Za-z0-9_])", base, re.I):
            return f"UD-{q}"
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(q)}(?![A-Za-z0-9_])", base, re.I):
            return q
    return "OTHER"


def read_gguf_metadata_fields(
    path,
    wanted=(
        "general.architecture",
        "general.name",
        "general.size_label",
        "general.file_type",
    ),
):
    wanted_set = set(wanted)
    found = {}
    scalar_fmts = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return found
            version, _tensors, metadata = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                return found

            def read_str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def skip_val(t):
                if t in scalar_fmts:
                    f.seek(scalar_fmts[t][1], 1)
                elif t == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in scalar_fmts:
                        f.seek(cnt * scalar_fmts[et][1], 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    raise ValueError(f"unknown type {t}")

            for _ in range(metadata):
                if len(found) == len(wanted_set):
                    break
                key = read_str()
                t = struct.unpack("<I", f.read(4))[0]
                if key in wanted_set:
                    if t == 8:
                        found[key] = read_str()
                    elif t in scalar_fmts:
                        fmt, sz = scalar_fmts[t]
                        found[key] = struct.unpack(fmt, f.read(sz))[0]
                    else:
                        skip_val(t)
                else:
                    skip_val(t)
    except Exception:
        pass
    return found


def exact_skip_bucket(detail):
    d = detail or ""
    if "exceeds --max-gb" in d:
        return "Exceeds 50 GB cap"
    if "unsupported GGUF version 50331648" in d:
        return "Big-endian GGUF v3"
    if "401" in d or "403" in d or "Gated" in d or "gated" in d.lower():
        return "Gated / auth required"
    if "incomplete split" in d:
        return "Incomplete split set"
    if "among []" in d:
        return "No GGUF files (or sidecars only)"
    if "expected one matching GGUF, found []" in d:
        return "No matching quant in priority list"
    if "is not an LFS file" in d:
        return "Non-LFS GGUF"
    if "GGUF header" in d or "not a GGUF" in d or "unexpected EOF" in d:
        return "Invalid / oversized GGUF header"
    return "Other skip"


def normalize_unsupported_reason(detail):
    d = (detail or "").strip()
    if d.startswith("loom-port: "):
        d = d[len("loom-port: ") :]
    if d.startswith("unsupported tensor"):
        return re.sub(r"blk\.\d+\.", "blk.*.", d)
    return d[:140] if d else "unknown_error"


def error_line(log_text, default):
    # Chat template rejections end with a "Missing Jinja features" listing that
    # quotes template source, so the last line is not the error.
    if "Missing Jinja features" in log_text:
        errors = [
            line.strip()
            for line in log_text.splitlines()
            if line.strip().startswith("loom-port: ")
        ]
        if errors:
            return errors[-1]
    return draft_sync._last_line(log_text, default)


def process_one(meta, api, hf_token):
    checkpoint = meta["checkpoint"]
    hub_rank = meta["hub_rank"]
    name = loom_draft.repo_name(checkpoint)
    model_work = WORK_ROOT / f"{hub_rank:04d}_{name}"
    shutil.rmtree(model_work, ignore_errors=True)

    started = time.monotonic()
    bytes_fetched = [0]
    range_calls = [0]

    def counting_range_fetch(
        repo, filename, revision, start, end, *, file_size, token=None
    ):
        for backoff in (3, 10, 25, 0):
            try:
                data = loom_draft.fetch_hf_range(
                    repo,
                    filename,
                    revision,
                    start,
                    end,
                    file_size=file_size,
                    token=token if token is not None else hf_token,
                )
                bytes_fetched[0] += len(data)
                range_calls[0] += 1
                return data
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and backoff:
                    time.sleep(backoff)
                    continue
                raise

    rec = {
        "hub_rank": hub_rank,
        "checkpoint": checkpoint,
        "author": meta["author"],
        "downloads": meta["downloads"],
        "likes": meta["likes"],
        "pipeline_tag": meta["pipeline_tag"],
        "state": "error",
        "bytes_fetched": 0,
        "range_calls": 0,
    }

    try:
        t_res = time.monotonic()
        source = None
        last_exc = None
        for backoff in (5, 15, 0):
            try:
                source = loom_draft.resolve_checkpoint(
                    checkpoint,
                    work=model_work / "source",
                    quant=QUANT,
                    max_gb=MAX_GB,
                    api=api,
                    range_fetch_fn=counting_range_fetch,
                )
                last_exc = None
                break
            except (Exception, SystemExit) as exc:
                msg = str(exc)
                if ("429" in msg or "Too Many Requests" in msg) and backoff:
                    time.sleep(backoff)
                    last_exc = exc
                    continue
                last_exc = exc
                break

        rec["resolve_seconds"] = round(time.monotonic() - t_res, 2)
        rec["bytes_fetched"] = bytes_fetched[0]
        rec["range_calls"] = range_calls[0]

        if last_exc is not None or source is None:
            detail = str(last_exc)[:400]
            rec["state"] = "skipped"
            rec["skip_category"] = exact_skip_bucket(detail)
            rec["detail"] = detail
            m_gb = re.search(r"is ([0-9.]+) GB \(exceeds --max-gb", detail)
            if m_gb:
                rec["skipped_size_gb"] = float(m_gb.group(1))
            return rec

        rec["file"] = source["file"]
        rec["quant_picked"] = extract_quant_label(source["file"])
        rec["parts"] = len(source.get("files") or [source["file"]])
        rec["total_size_gb"] = round(source["total_size"] / 1e9, 3)
        rec["context_length"] = source.get("context_length")
        rec["has_external_tokenizer"] = source.get("tokenizer") is not None

        gguf_meta = read_gguf_metadata_fields(source["gguf"])
        rec["gguf_architecture"] = gguf_meta.get("general.architecture", "unknown")
        if "general.size_label" in gguf_meta:
            rec["gguf_size_label"] = gguf_meta["general.size_label"]

        pkg_dir = model_work / "package"
        t_exp = time.monotonic()
        try:
            proc = loom_draft.export_package(
                LOOM_PORT,
                source,
                pkg_dir,
                prefill_capacity=PREFILL_CAPACITY,
                timeout=EXPORT_TIMEOUT,
                capture_output=True,
            )
        except subprocess.TimeoutExpired:
            rec["export_seconds"] = round(time.monotonic() - t_exp, 2)
            rec["state"] = "unsupported"
            rec["detail"] = f"loom-port timed out after {EXPORT_TIMEOUT}s"
            rec["unsupported_bucket"] = f"timeout_{EXPORT_TIMEOUT}s"
            return rec
        finally:
            shutil.rmtree(model_work / "source" / "checkpoint", ignore_errors=True)

        rec["export_seconds"] = round(time.monotonic() - t_exp, 2)
        log_text = getattr(proc, "stdout", "") or ""
        if proc.returncode != 0:
            detail = error_line(
                log_text, f"loom-port exited with code {proc.returncode}"
            )
            rec["state"] = "unsupported"
            rec["exit_code"] = proc.returncode
            rec["detail"] = detail
            rec["unsupported_bucket"] = normalize_unsupported_reason(detail)
            return rec

        rec["state"] = "converted"
        return rec
    except Exception as exc:
        rec["state"] = "error"
        rec["detail"] = repr(exc)[:400]
        return rec
    finally:
        rec["total_seconds"] = round(time.monotonic() - started, 2)
        shutil.rmtree(model_work, ignore_errors=True)


def main():
    from huggingface_hub import HfApi, get_token

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    hf_token = get_token()
    api = HfApi(token=hf_token)

    t0 = time.monotonic()
    # Stream LLM GGUF candidates lazily in exact download-rank order
    models_iter = api.list_models(filter="gguf", sort=SORT, limit=5000)

    def next_llm_batch(n, start_rank):
        batch = []
        rank = start_rank
        for m in models_iter:
            if not draft_sync.is_llm_model(m):
                continue
            rank += 1
            batch.append(
                {
                    "hub_rank": rank,
                    "checkpoint": m.id,
                    "author": getattr(m, "author", None) or m.id.split("/")[0],
                    "downloads": getattr(m, "downloads", 0) or 0,
                    "likes": getattr(m, "likes", 0) or 0,
                    "pipeline_tag": getattr(m, "pipeline_tag", None) or "",
                }
            )
            if len(batch) >= n:
                break
        return batch, rank

    attempted = []
    skipped = []
    all_in_order = []
    hub_rank = 0

    with open(OUT_JSONL, "w", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            while len(attempted) < TARGET_ATTEMPTED:
                need = TARGET_ATTEMPTED - len(attempted)
                batch_n = min(BATCH_SIZE, max(need, 8))
                batch, hub_rank = next_llm_batch(batch_n, hub_rank)
                if not batch:
                    break
                results = list(pool.map(lambda m: process_one(m, api, hf_token), batch))
                for rec in results:
                    if len(attempted) >= TARGET_ATTEMPTED:
                        break
                    all_in_order.append(rec)
                    out_f.write(json.dumps(rec) + "\n")
                    if rec["state"] == "skipped":
                        skipped.append(rec)
                    else:
                        rec["attempt_rank"] = len(attempted) + 1
                        attempted.append(rec)
                out_f.flush()
                counts = collections.Counter(r["state"] for r in attempted)
                elapsed = time.monotonic() - t0
                print(
                    f"[attempted {len(attempted)}/{TARGET_ATTEMPTED} | skipped {len(skipped)} | scanned {len(all_in_order)}] "
                    f"{elapsed:.1f}s converted={counts['converted']} unsupported={counts['unsupported']} error={counts['error']}",
                    flush=True,
                )

    elapsed_total = round(time.monotonic() - t0, 1)
    summary = {
        "target_attempted": TARGET_ATTEMPTED,
        "attempted_count": len(attempted),
        "skipped_count": len(skipped),
        "total_scanned": len(all_in_order),
        "elapsed_seconds": elapsed_total,
        "quant": QUANT,
        "attempted_counts": dict(collections.Counter(r["state"] for r in attempted)),
        "total_bytes_fetched": sum(r.get("bytes_fetched", 0) for r in all_in_order),
        "total_logical_gb_inspected": round(
            sum(r.get("total_size_gb", 0.0) for r in attempted), 2
        ),
        "attempted": attempted,
        "skipped": skipped,
        "all_scanned": all_in_order,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"DONE in {elapsed_total}s: attempted={len(attempted)} ({summary['attempted_counts']}), "
        f"skipped={len(skipped)}, scanned={len(all_in_order)}, "
        f"fetched={summary['total_bytes_fetched'] / (1024**3):.2f} GiB across "
        f"{summary['total_logical_gb_inspected']:.1f} GB logical",
        flush=True,
    )


if __name__ == "__main__":
    main()
