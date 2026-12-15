#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Capture full loom-port stdout/stderr, loom-model-inspect catalog, and GGUF metadata
for every unsupported model in $TOP500_ROOT/summary.json (read-only, header-only sparse fetch).
"""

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

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / ".github" / "workflows" / "scripts")
)
import loom_draft  # noqa: E402
from huggingface_hub import HfApi, get_token  # noqa: E402

ROOT = Path(os.environ.get("TOP500_ROOT", "/tmp/top500-loom-port"))
LOOM_PORT = shutil.which("loom-port") or sys.exit("loom-port not found on PATH")
LOOM_INSPECT = shutil.which("loom-model-inspect") or sys.exit(
    "loom-model-inspect not found on PATH"
)
SUMMARY = ROOT / "summary.json"
WORK_ROOT = ROOT / "diag_work"
OUT_JSONL = ROOT / "unsupported_diagnostics.jsonl"

QUANT = loom_draft.DEFAULT_QUANT
MAX_GB = 50.0
PREFILL_CAPACITY = loom_draft.DEFAULT_PREFILL_CAPACITY
WORKERS = 8


def read_gguf_scalar_metadata(path):
    """Read all scalar/string metadata keys (skipping large arrays like vocab)."""
    meta = {}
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
                return meta
            version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
            meta["_gguf.version"] = version
            meta["_gguf.tensor_count"] = tensor_count
            meta["_gguf.kv_count"] = kv_count
            if version not in (2, 3):
                return meta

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

            for _ in range(kv_count):
                key = read_str()
                t = struct.unpack("<I", f.read(4))[0]
                if t == 8:
                    val = read_str()
                    meta[key] = val
                elif t in scalar_fmts:
                    fmt, sz = scalar_fmts[t]
                    meta[key] = struct.unpack(fmt, f.read(sz))[0]
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if cnt <= 16 and et in scalar_fmts:
                        fmt, sz = scalar_fmts[et]
                        vals = [struct.unpack(fmt, f.read(sz))[0] for _ in range(cnt)]
                        meta[key] = vals
                    elif et in scalar_fmts:
                        f.seek(cnt * scalar_fmts[et][1], 1)
                        meta[key] = f"<array[{cnt}]>"
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                        meta[key] = f"<array[{cnt}]>"
                else:
                    raise ValueError(f"unknown type {t}")
    except Exception as exc:
        meta["_meta_read_error"] = repr(exc)
    return meta


def summarize_catalog(catalog_text, error_text):
    """Build a compact, developer-useful summary of loom-model-inspect --catalog output."""
    lines = catalog_text.splitlines()
    if not lines:
        return {
            "header": [],
            "encoding_histogram": {},
            "key_tensors": [],
            "error_matched_tensors": [],
        }

    header = []
    enc_hist = {}
    key_tensors = []
    error_matched = []

    # Extract any tensor names mentioned in error_text (e.g. token_embd.weight, blk.15.attn_k.weight)
    mentioned = set(
        re.findall(r"[A-Za-z0-9_.*]+\.(?:weight|bias|scale|scales|a)", error_text or "")
    )
    # Also check layer number in error (e.g. "layer 39")
    m_layer = re.search(r"layer\s+(\d+)", error_text or "")
    target_layer = f"blk.{m_layer.group(1)}." if m_layer else None

    for ln in lines:
        if not ln.startswith('"'):
            if len(header) < 10:
                header.append(ln)
            continue
        m_enc = re.search(r"encoding=([^\s]+\s*\(\d+\))", ln)
        if m_enc:
            enc = m_enc.group(1)
            enc_hist[enc] = enc_hist.get(enc, 0) + 1
        # Keep non-blk global tensors + blk.0 tensors
        tname = ln.split('"', 2)[1]
        if not tname.startswith("blk.") or tname.startswith("blk.0."):
            if len(key_tensors) < 40:
                key_tensors.append(ln)
        if tname in mentioned or (target_layer and tname.startswith(target_layer)):
            if len(error_matched) < 30:
                error_matched.append(ln)

    return {
        "header": header,
        "encoding_histogram": dict(sorted(enc_hist.items(), key=lambda x: -x[1])),
        "key_tensors": key_tensors,
        "error_matched_tensors": error_matched,
    }


def extract_chat_template_snippet(template_str, error_text):
    """If error mentions tokenizer.chat_template:LINE:COL, extract surrounding lines."""
    if not template_str:
        return None
    m = re.search(r"tokenizer\.chat_template:(\d+):(\d+)", error_text or "")
    t_lines = template_str.splitlines()
    if m:
        line_no = int(m.group(1))
        lo = max(1, line_no - 6)
        hi = min(len(t_lines), line_no + 6)
        snippet = [
            f"{'>' if i == line_no else ' '} {i:4d}: {t_lines[i - 1]}"
            for i in range(lo, hi + 1)
        ]
        return {
            "focus_line": line_no,
            "total_lines": len(t_lines),
            "snippet": "\n".join(snippet),
        }
    return None


def capture_one(rec, api, hf_token):
    checkpoint = rec["checkpoint"]
    attempt_rank = rec["attempt_rank"]
    hub_rank = rec["hub_rank"]
    name = loom_draft.repo_name(checkpoint)
    model_work = WORK_ROOT / f"{attempt_rank:03d}_{name}"
    shutil.rmtree(model_work, ignore_errors=True)

    def retrying_range_fetch(
        repo, filename, revision, start, end, *, file_size, token=None
    ):
        for backoff in (3, 10, 25, 0):
            try:
                return loom_draft.fetch_hf_range(
                    repo,
                    filename,
                    revision,
                    start,
                    end,
                    file_size=file_size,
                    token=token if token is not None else hf_token,
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and backoff:
                    time.sleep(backoff)
                    continue
                raise

    out = {
        "attempt_rank": attempt_rank,
        "hub_rank": hub_rank,
        "checkpoint": checkpoint,
        "downloads": rec["downloads"],
        "gguf_architecture": rec.get("gguf_architecture", "unknown"),
        "quant_picked": rec.get("quant_picked", ""),
        "file": rec.get("file", ""),
        "parts": rec.get("parts", 1),
        "total_size_gb": rec.get("total_size_gb", 0.0),
        "orig_unsupported_bucket": rec.get("unsupported_bucket", ""),
        "orig_detail": rec.get("detail", ""),
    }

    t0 = time.monotonic()
    try:
        src = None
        last_exc = None
        for backoff in (5, 15, 0):
            try:
                src = loom_draft.resolve_checkpoint(
                    checkpoint,
                    work=model_work / "source",
                    quant=QUANT,
                    max_gb=MAX_GB,
                    api=api,
                    range_fetch_fn=retrying_range_fetch,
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

        if last_exc is not None or src is None:
            out["capture_error"] = f"resolve_checkpoint failed: {last_exc}"
            return out

        out["revision"] = src.get("revision", "")
        out["resolved_file"] = src.get("file", "")
        out["context_length"] = src.get("context_length")
        out["context_capacity"] = src.get("context_capacity")
        out["tokenizer_repository"] = src.get("tokenizer_repository")
        out["model_id"] = src.get("model_id")

        gguf = str(src["gguf"])
        extra_parts = [
            str(f["gguf"]) for f in (src.get("files") or [])[1:] if f.get("gguf")
        ]

        # Build exact reproducible CLI command (display form)
        cli_parts = [
            "loom-port",
            f"--gguf={src['file']}",
            "--output-dir=<out_dir>",
            f"--prefill-capacity={PREFILL_CAPACITY}",
            f"--context-capacity={src['context_capacity']}",
        ]
        for fobj in (src.get("files") or [])[1:]:
            cli_parts.append(f"--gguf-part={fobj['file']}")
        if src.get("tokenizer"):
            cli_parts.append(
                f"--tokenizer=<tokenizer.json from {src.get('tokenizer_repository')}>"
            )
        out["repro_cmd"] = " ".join(cli_parts)

        # 1. Run loom-port export (full stdout/stderr)
        try:
            proc = loom_draft.export_package(
                LOOM_PORT,
                src,
                model_work / "package",
                prefill_capacity=PREFILL_CAPACITY,
                timeout=180,
                capture_output=True,
            )
            out["exit_code"] = proc.returncode
            out["loom_port_output"] = (proc.stdout or "").strip()
        except subprocess.TimeoutExpired:
            out["exit_code"] = -1
            out["loom_port_output"] = "loom-port timed out after 180s"

        # 2. Run loom-model-inspect --catalog (with all split parts)
        icmd = [LOOM_INSPECT, f"--gguf={gguf}", "--catalog"] + [
            f"--gguf-part={p}" for p in extra_parts
        ]
        try:
            iproc = subprocess.run(
                icmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=60,
            )
            out["inspect_exit_code"] = iproc.returncode
            if iproc.returncode == 0:
                out["catalog_summary"] = summarize_catalog(
                    iproc.stdout, out["loom_port_output"]
                )
            else:
                out["inspect_error"] = (iproc.stdout or "").strip()[:1000]
        except Exception as exc:
            out["inspect_error"] = repr(exc)

        # 3. Read scalar GGUF metadata (filtering out huge chat_template into separate snippet)
        raw_meta = read_gguf_scalar_metadata(gguf)
        chat_tpl = raw_meta.pop("tokenizer.chat_template", None)
        if chat_tpl is not None:
            out["chat_template_chars"] = len(chat_tpl)
            out["chat_template_snippet"] = extract_chat_template_snippet(
                chat_tpl, out["loom_port_output"]
            )
        # Keep non-huge metadata keys
        compact_meta = {}
        for k, v in raw_meta.items():
            if isinstance(v, str) and len(v) > 240:
                compact_meta[k] = v[:240] + f"... <len={len(v)}>"
            else:
                compact_meta[k] = v
        out["gguf_metadata"] = compact_meta

    except Exception as exc:
        out["capture_error"] = repr(exc)
    finally:
        out["capture_seconds"] = round(time.monotonic() - t0, 2)
        shutil.rmtree(model_work, ignore_errors=True)
    return out


def main():
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text())
    unsup = [r for r in summary["attempted"] if r["state"] == "unsupported"]
    print(
        f"Capturing full diagnostics for {len(unsup)} unsupported models...", flush=True
    )

    hf_token = get_token()
    api = HfApi(token=hf_token)

    t0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = [pool.submit(capture_one, r, api, hf_token) for r in unsup]
        for idx, fut in enumerate(futs, 1):
            res = fut.result()
            results.append(res)
            if idx % 25 == 0 or idx == len(unsup):
                errs = sum(1 for x in results if x.get("capture_error"))
                print(
                    f"[{idx}/{len(unsup)}] {time.monotonic() - t0:.1f}s (capture_errors={errs})",
                    flush=True,
                )

    results.sort(key=lambda r: r["attempt_rank"])
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(
        f"Wrote {len(results)} diagnostics to {OUT_JSONL} in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
