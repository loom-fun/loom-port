#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Build the top-500 conversion analysis bundle (DEV-TRIAGE.md, CSVs, grouped logs, JSONL).

Inputs: $TOP500_ROOT (run_top500.py + capture_unsupported_diagnostics.py output), the nightly
manifest.json of the loom-port wheel used, and an optional $TOP500_BASELINE sweep directory
for the per-checkpoint comparison. Every number in the output is computed here.
"""

import collections
import csv
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess

V3 = Path(os.environ.get("TOP500_ROOT", "/tmp/top500-loom-port"))
V2 = Path(os.environ.get("TOP500_BASELINE", V3))
OUT_ROOT = V3 / "report-out"
REPORTS_DIR = OUT_ROOT / "reports"
LOGS_DIR = REPORTS_DIR / "logs"
TAG = os.environ.get("TOP500_TAG", "top500")

MANIFEST = json.loads(
    Path(os.environ.get("TOP500_MANIFEST", V3 / "manifest.json")).read_text()
)
RUN = {
    "scripts_commit": subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip(),
    "run_date": datetime.date.fromtimestamp(
        (V3 / "summary.json").stat().st_mtime
    ).isoformat(),
}
BASELINE_DATE = datetime.date.fromtimestamp(
    (V2 / "summary.json").stat().st_mtime
).isoformat()
WHEEL_COMMIT = MANIFEST["commit"][:7]
SCRIPTS_COMMIT = RUN["scripts_commit"][:7]
RUN_DATE = RUN["run_date"]

s3 = json.loads((V3 / "summary.json").read_text())
s2 = json.loads((V2 / "summary.json").read_text())
diags = [
    json.loads(line)
    for line in (V3 / "unsupported_diagnostics.jsonl").read_text().splitlines()
    if line.strip()
]
diag_by_cp = {d["checkpoint"]: d for d in diags}

att = s3["attempted"]
sk = s3["skipped"]
all_s = s3["all_scanned"]
conv = [r for r in att if r["state"] == "converted"]
unsup = [r for r in att if r["state"] == "unsupported"]
errs = [r for r in att if r["state"] == "error"]
assert len(att) == s3["target_attempted"], len(att)
missing_diag = [r["checkpoint"] for r in unsup if r["checkpoint"] not in diag_by_cp]
assert not missing_diag, missing_diag
capture_errors = [d for d in diags if d.get("capture_error")]

v2_att = {r["checkpoint"]: r for r in s2["attempted"]}
v2_sk = {r["checkpoint"]: r for r in s2["skipped"]}
v2_conv_n = sum(1 for r in s2["attempted"] if r["state"] == "converted")
v2_unsup_n = sum(1 for r in s2["attempted"] if r["state"] == "unsupported")


def classify_unsupported(rec, diag):
    b = (rec.get("unsupported_bucket") or "").strip()
    out = (diag.get("loom_port_output") or "") if diag else ""
    arch = rec.get("gguf_architecture") or ""
    if arch == "qwen4exp" and (
        "tensor rank or storage" in b
        or "token_embd.weight" in b
        or "qwen4exp.block_count" in b
    ):
        return (
            "01-qwen4exp-tensor-rank-storage",
            "Qwen4Exp tensor rank / storage / schema",
        )
    if b.startswith("unsupported architecture:"):
        return ("02-unsupported-architecture", "Unsupported GGUF architecture")
    if (
        "unsupported GGUF tensor encoding" in b
        or "unsupported encoding" in b
        or "unsupported tensor name, shape or encoding" in b
        or "unsupported ordinary embedding" in b
        or "unsupported tensor rank or storage" in b
        or "invalid GGUF tensor rank" in b
    ):
        return ("03-tensor-encoding-moe-embedding", "Tensor encoding / MoE / embedding")
    if (
        "EOS identity" in b
        or "publication requires <|endoftext|>" in b
        or "cannot reconstruct GGUF tokenizer" in b
        or "tokenizer_materialization" in b
        or "special_tokens.c" in b
    ):
        return ("04-tokenizer-eos-policy", "Tokenizer / EOS policy mismatch")
    if b.startswith("tokenizer.chat_template:") or "no selectable chat template" in b:
        return ("05-chat-template-compiler", "Chat template compiler rejection")
    if (
        arch == "inkling2_loop"
        or "Inkling" in b
        or "token/context capacities" in b
        or "context/prefill capacities" in b
    ):
        return (
            "06-inkling2-context-capacity",
            "Context / prefill / loop capacity (Inkling2)",
        )
    if (
        "select-templates cannot resolve template.apply" in b
        or "select-templates" in out
    ):
        return (
            "07-kernel-template-selection",
            "Kernel template selection (select-templates)",
        )
    if "rotary policy" in b or "LongRoPE" in b or "rope.dimension_sections" in b:
        return ("08-decoder-geometry-rotary", "Decoder geometry / rotary policy")
    if b.startswith("missing required"):
        return ("09-missing-tensor-metadata", "Missing required tensor / metadata")
    if b.startswith("timeout_"):
        return ("11-timeout", "loom-port timeout")
    return ("10-other-admission-checks", "Other admission checks")


def fmt_dl(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ").strip()


def hf(cp):
    return f"[`{cp}`](https://huggingface.co/{cp})"


def pct(a, b):
    return a / b * 100 if b else 0.0


def jinja_error(out):
    # Chat template rejections end with a "Missing Jinja features" listing that
    # quotes template source, so the sweep's last-line detail is not the error.
    if "Missing Jinja features" not in out:
        return None
    errors = [
        line.strip()[len("loom-port: ") :]
        for line in out.splitlines()
        if line.strip().startswith("loom-port: ")
    ]
    return errors[-1] if errors else None


for r in unsup:
    err = jinja_error(diag_by_cp[r["checkpoint"]].get("loom_port_output") or "")
    if err:
        r["detail"] = "loom-port: " + err
        r["unsupported_bucket"] = err[:140]

cat_items = collections.defaultdict(list)
rec_cat = {}
for r in unsup:
    d = diag_by_cp[r["checkpoint"]]
    slug, label = classify_unsupported(r, d)
    rec_cat[r["checkpoint"]] = (slug, label)
    cat_items[(slug, label)].append((r, d))

LOGS_DIR.mkdir(parents=True, exist_ok=True)
for f in LOGS_DIR.glob("*.log"):
    f.unlink()

# ---------------------------------------------------------------------------
# 1. Grouped per-category logs
# ---------------------------------------------------------------------------
for (slug, label), pairs in sorted(cat_items.items()):
    pairs_sorted = sorted(pairs, key=lambda x: x[0]["attempt_rank"])
    total_dl = sum(r["downloads"] for r, _ in pairs_sorted)
    log_lines = [
        "=" * 90,
        f"LOOM-PORT UNSUPPORTED DIAGNOSTIC LOGS — {label}",
        f"Category Slug : {slug}",
        f"Models        : {len(pairs_sorted)} checkpoints ({total_dl / 1e6:.2f}M downloads)",
        f"Source Commit : {SCRIPTS_COMMIT} (main, sweep scripts)",
        f"loom-port     : {MANIFEST['version']} (nightly {WHEEL_COMMIT}, --platform=amdgpu:gfx1151)",
        f"Run Date      : {RUN_DATE}",
        "=" * 90,
        "",
    ]
    for r, d in pairs_sorted:
        v2r = v2_att.get(r["checkpoint"])
        v2_state = (
            f"{v2r['state']} ({v2r.get('unsupported_bucket') or 'converted'})"
            if v2r
            else ("skipped" if r["checkpoint"] in v2_sk else "not in v2 sweep")
        )
        log_lines.extend(
            [
                "-" * 90,
                f"[Attempt #{r['attempt_rank']} | Hub #{r['hub_rank']}] {r['checkpoint']}",
                f"  URL                 : https://huggingface.co/{r['checkpoint']}",
                f"  Revision            : {d.get('revision', '')}",
                f"  Downloads           : {r['downloads']:,}",
                f"  GGUF Architecture   : {r.get('gguf_architecture', 'unknown')}",
                f"  Quant / File        : {r.get('quant_picked', '')} | {r.get('file', '')} ({r.get('parts', 1)} part(s), {r.get('total_size_gb', 0.0):.3f} GB)",
                f"  Context Length / Cap: {d.get('context_length')} / {d.get('context_capacity')}",
                f"  External Tokenizer  : {d.get('tokenizer_repository') or 'none (embedded GGUF)'}",
                f"  Category            : {label}",
                f"  Unsupported Bucket  : {r.get('unsupported_bucket', '')}",
                f"  v2 Result           : {v2_state}",
                f"  Exit Code           : {d.get('exit_code')}",
                f"  Repro Command       : {d.get('repro_cmd', '')}",
                "",
                "  --- Full loom-port stdout/stderr ---",
            ]
        )
        for ln in (d.get("loom_port_output") or "(empty)").splitlines():
            log_lines.append(f"  | {ln}")
        if d.get("capture_error"):
            log_lines.append("")
            log_lines.append(f"  --- capture error: {d['capture_error']}")

        ct_snip = d.get("chat_template_snippet")
        if ct_snip:
            log_lines.append("")
            log_lines.append(
                f"  --- Offending tokenizer.chat_template snippet (line {ct_snip['focus_line']} of {ct_snip['total_lines']}) ---"
            )
            for ln in ct_snip["snippet"].splitlines():
                log_lines.append(f"  | {ln}")

        cat_sum = d.get("catalog_summary")
        if cat_sum:
            log_lines.append("")
            log_lines.append("  --- loom-model-inspect --catalog summary ---")
            for h in cat_sum.get("header", [])[:5]:
                log_lines.append(f"  | {h}")
            enc_hist = cat_sum.get("encoding_histogram") or {}
            if enc_hist:
                log_lines.append(
                    "  | Encodings: "
                    + ", ".join(f"{k}: {v}" for k, v in enc_hist.items())
                )
            matched = cat_sum.get("error_matched_tensors") or []
            if matched:
                log_lines.append("  | Tensors referenced by error:")
                for t in matched[:20]:
                    log_lines.append(f"  |   {t}")
            key_t = cat_sum.get("key_tensors") or []
            if key_t:
                log_lines.append("  | Global + blk.0 tensors (first 20):")
                for t in key_t[:20]:
                    log_lines.append(f"  |   {t}")
        elif d.get("inspect_error"):
            log_lines.append("")
            log_lines.append(
                f"  --- loom-model-inspect --catalog error (rc={d.get('inspect_exit_code')}) ---"
            )
            for ln in str(d["inspect_error"]).splitlines():
                log_lines.append(f"  | {ln}")

        meta = d.get("gguf_metadata") or {}
        if meta:
            arch_prefix = (r.get("gguf_architecture") or "").lower()
            keep_keys = [
                k
                for k in sorted(meta.keys())
                if k.startswith("_gguf.")
                or k.startswith("general.architecture")
                or k.startswith("general.name")
                or k.startswith("general.file_type")
                or k.startswith("general.quantization_version")
                or k.startswith("tokenizer.")
                or (arch_prefix and k.startswith(arch_prefix + "."))
            ]
            if keep_keys:
                log_lines.append("")
                log_lines.append(
                    "  --- GGUF metadata (architecture & tokenizer keys) ---"
                )
                for k in keep_keys[:45]:
                    log_lines.append(f"  | {k} = {meta[k]}")
        log_lines.append("")

    (LOGS_DIR / f"{slug}.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# 2. JSONL
# ---------------------------------------------------------------------------
jsonl_out = REPORTS_DIR / "unsupported-diagnostics.jsonl"
with open(jsonl_out, "w", encoding="utf-8") as f:
    for r in unsup:
        d = dict(diag_by_cp[r["checkpoint"]])
        slug, label = rec_cat[r["checkpoint"]]
        d["unsupported_category"] = label
        d["unsupported_category_slug"] = slug
        d["log_file"] = f"reports/logs/{slug}.log"
        f.write(json.dumps(d) + "\n")


# ---------------------------------------------------------------------------
# 3. Per-checkpoint v2 -> v3 comparison
# ---------------------------------------------------------------------------
def v2_label(cp):
    r = v2_att.get(cp)
    if r:
        return r["state"]
    if cp in v2_sk:
        return "skipped"
    return "new"


delta = collections.Counter()
newly_converted, regressed, bucket_changed, new_entrants = [], [], [], []
for r in att:
    prev = v2_label(r["checkpoint"])
    delta[(prev, r["state"])] += 1
    if prev == "new":
        new_entrants.append(r)
    elif prev == "unsupported" and r["state"] == "converted":
        newly_converted.append(r)
    elif prev == "converted" and r["state"] != "converted":
        regressed.append(r)
    elif prev == "unsupported" and r["state"] == "unsupported":
        old_b = v2_att[r["checkpoint"]].get("unsupported_bucket")
        if old_b != r.get("unsupported_bucket"):
            bucket_changed.append((r, old_b))
v3_cps = {r["checkpoint"] for r in att}
dropped = [r for r in s2["attempted"] if r["checkpoint"] not in v3_cps]

# ---------------------------------------------------------------------------
# 4. CSVs
# ---------------------------------------------------------------------------
att_fields = [
    "attempt_rank",
    "hub_rank",
    "checkpoint",
    "downloads",
    "likes",
    "state",
    "gguf_architecture",
    "quant_picked",
    "parts",
    "total_size_gb",
    "context_length",
    "bytes_fetched",
    "range_calls",
    "resolve_seconds",
    "export_seconds",
    "total_seconds",
    "unsupported_category",
    "unsupported_bucket",
    "detail",
    "log_file",
    "v2_state",
]
att_csv_path = REPORTS_DIR / f"{TAG}-attempted.csv"
with open(att_csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=att_fields)
    w.writeheader()
    for r in att:
        ctx = r.get("context_length")
        ctx_str = str(ctx) if ctx is not None and str(ctx) != "" else "unknown"
        if r["state"] == "converted":
            cat_label = bucket = "none (converted)"
            detail = (
                f"converted: {r.get('quant_picked', 'unknown')} "
                f"({r.get('total_size_gb', 0.0):.3f} GB, {r.get('parts', 1)} part(s), ctx={ctx_str})"
            )
            log_file = "none"
        elif r["state"] == "error":
            cat_label = bucket = "sweep error"
            detail = r.get("detail") or "error"
            log_file = "none"
        else:
            slug, cat_label = rec_cat[r["checkpoint"]]
            bucket = (
                r.get("unsupported_bucket") or ""
            ).strip() or "unknown_unsupported_error"
            d = diag_by_cp[r["checkpoint"]]
            out_lines = [
                ln.strip()
                for ln in (d.get("loom_port_output") or "").splitlines()
                if ln.strip()
            ]
            err_lines = [
                ln
                for ln in out_lines
                if not ln.startswith("loom-port: detected AMD GPU")
            ]
            detail = (
                " | ".join(err_lines[:3]) if err_lines else (r.get("detail") or bucket)
            )
            if len(detail) > 260:
                detail = detail[:257] + "..."
            log_file = f"reports/logs/{slug}.log"
        row = {
            "attempt_rank": r["attempt_rank"],
            "hub_rank": r["hub_rank"],
            "checkpoint": r["checkpoint"],
            "downloads": r["downloads"],
            "likes": r.get("likes", 0),
            "state": r["state"],
            "gguf_architecture": r.get("gguf_architecture") or "unknown",
            "quant_picked": r.get("quant_picked") or "unknown",
            "parts": r.get("parts") or 1,
            "total_size_gb": r.get("total_size_gb", 0.0),
            "context_length": ctx_str,
            "bytes_fetched": r.get("bytes_fetched", 0),
            "range_calls": r.get("range_calls", 0),
            "resolve_seconds": r.get("resolve_seconds", 0.0),
            "export_seconds": r.get("export_seconds", 0.0),
            "total_seconds": r.get("total_seconds", 0.0),
            "unsupported_category": cat_label,
            "unsupported_bucket": bucket,
            "detail": detail.replace("\n", " ").strip(),
            "log_file": log_file,
            "v2_state": v2_label(r["checkpoint"]),
        }
        for k, v in row.items():
            assert (
                v is not None and str(v).strip() != ""
            ), f"Blank cell {k} on {r['checkpoint']}"
        w.writerow(row)

sk_fields = [
    "hub_rank",
    "checkpoint",
    "downloads",
    "likes",
    "skip_category",
    "skipped_size_gb",
    "bytes_fetched",
    "range_calls",
    "total_seconds",
    "detail",
]
sk_csv_path = REPORTS_DIR / f"{TAG}-skipped.csv"
with open(sk_csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=sk_fields)
    w.writeheader()
    for r in sk:
        sz = r.get("skipped_size_gb")
        row = {
            "hub_rank": r["hub_rank"],
            "checkpoint": r["checkpoint"],
            "downloads": r["downloads"],
            "likes": r.get("likes", 0),
            "skip_category": r.get("skip_category") or "Other skip",
            "skipped_size_gb": f"{sz}" if sz is not None and str(sz) != "" else "N/A",
            "bytes_fetched": r.get("bytes_fetched", 0),
            "range_calls": r.get("range_calls", 0),
            "total_seconds": r.get("total_seconds", 0.0),
            "detail": str(r.get("detail") or "skipped").replace("\n", " ").strip(),
        }
        for k, v in row.items():
            assert (
                v is not None and str(v).strip() != ""
            ), f"Blank cell {k} on skipped {r['checkpoint']}"
        w.writerow(row)

# ---------------------------------------------------------------------------
# 5. DEV-TRIAGE.md
# ---------------------------------------------------------------------------
dl_att = sum(r["downloads"] for r in att)
dl_conv = sum(r["downloads"] for r in conv)
dl_unsup = sum(r["downloads"] for r in unsup)
dl_sk = sum(r["downloads"] for r in sk)
n_att, n_conv, n_unsup = len(att), len(conv), len(unsup)

cat_rows = []
for (slug, label), pairs in cat_items.items():
    dl = sum(r["downloads"] for r, _ in pairs)
    b_cnt = collections.Counter(r["unsupported_bucket"] for r, _ in pairs)
    top_b = ", ".join(f"`{esc(b)}` ({c})" for b, c in b_cnt.most_common(3))
    cat_rows.append((slug, label, len(pairs), dl, top_b, pairs))
cat_rows.sort(key=lambda x: (-x[3], -x[2]))

v2_diag_cat = {}
v2_diag_path = V2 / "unsupported_diagnostics.jsonl"
for line in v2_diag_path.read_text().splitlines():
    if line.strip():
        d = json.loads(line)
        r = v2_att.get(d["checkpoint"])
        if r:
            v2_diag_cat[d["checkpoint"]] = classify_unsupported(r, d)[1]
v2_cat_counts = collections.Counter(v2_diag_cat.values())

lines = [
    "# `loom-port` Conversion Analysis & Developer Triage (Top 500 Sweep)",
    "",
    f"> Read-only sweep of the **top {n_att} non-skipped Hugging Face LLM GGUF repositories** "
    f"(`sort=downloads`) through `loom-port {MANIFEST['version']}` "
    f"(nightly wheel built from `{WHEEL_COMMIT}`, [run {MANIFEST['run_id']}]({MANIFEST['run_url']}), "
    f"wheel sha256 `{MANIFEST['wheel']['sha256'][:12]}…`) with sweep scripts from `main` `{SCRIPTS_COMMIT}`. "
    f"Run date `{RUN_DATE}`. Zero uploads.",
    "",
    "<!-- KEY-TAKEAWAYS -->",
    "",
    "## Outcome",
    "",
    f"| Metric | This run | Baseline ({BASELINE_DATE}) | Change |",
    "| --- | ---: | ---: | ---: |",
    f"| Converted | **{n_conv} / {n_att} ({pct(n_conv, n_att):.1f}%)** | {v2_conv_n} / 500 ({pct(v2_conv_n, 500):.1f}%) | {n_conv - v2_conv_n:+d} |",
    f"| Unsupported by `loom-port` | **{n_unsup}** | {v2_unsup_n} | {n_unsup - v2_unsup_n:+d} |",
    f"| Sweep errors | {len(errs)} | {sum(1 for r in s2['attempted'] if r['state'] == 'error')} | |",
    f"| Hub repos scanned to reach {n_att} attempts | {s3['total_scanned']} | {s2['total_scanned']} | {s3['total_scanned'] - s2['total_scanned']:+d} |",
    f"| Skipped before export | {len(sk)} | {s2['skipped_count']} | {len(sk) - s2['skipped_count']:+d} |",
    f"| Downloads covered by converted models | {fmt_dl(dl_conv)} ({pct(dl_conv, dl_att):.1f}%) | "
    f"{fmt_dl(sum(r['downloads'] for r in s2['attempted'] if r['state'] == 'converted'))} | |",
    f"| Wall time (8 workers) | {s3['elapsed_seconds']:.0f}s | {s2['elapsed_seconds']:.0f}s | |",
    f"| Header-only bytes fetched | {s3['total_bytes_fetched'] / 2**30:.2f} GiB | {s2['total_bytes_fetched'] / 2**30:.2f} GiB | |",
    "",
    "Datasets:",
    f"- All {n_att} attempted checkpoints, every cell populated, with a `v2_state` column: [`reports/{TAG}-attempted.csv`]({TAG}-attempted.csv)",
    f"- All {len(sk)} skipped candidates: [`reports/{TAG}-skipped.csv`]({TAG}-skipped.csv)",
    f"- Machine-readable diagnostics for all {n_unsup} unsupported models: [`reports/unsupported-diagnostics.jsonl`](unsupported-diagnostics.jsonl)",
    "",
    "Each grouped `.log` file contains, for every failing model in that category: the Hugging Face repo, revision, GGUF file/split count, "
    "quant, size and context; a repro command; the complete `loom-port` stdout/stderr; a `loom-model-inspect --catalog` summary "
    "(encoding histogram, tensors named by the error, global and `blk.0` tensors); GGUF architecture and tokenizer metadata; "
    "the offending `tokenizer.chat_template` lines when the chat template compiler rejected it; and the model's v2 result.",
    "",
    "---",
    "",
    "## Changes Since v2 (Per Checkpoint)",
    "",
    "| v2 result → v3 result | Checkpoints |",
    "| --- | ---: |",
]
for (prev, cur), n in sorted(delta.items(), key=lambda x: -x[1]):
    lines.append(f"| `{prev}` → `{cur}` | {n} |")
lines.append(f"| v2 attempts no longer in the v3 top {n_att} | {len(dropped)} |")
lines.append("")


def table_rows(rows, extra):
    out = [
        "| Hub # | Checkpoint | Downloads | Arch | Quant | " + extra[0] + " |",
        "| ---: | --- | ---: | --- | --- | --- |",
    ]
    for r in rows:
        out.append(
            f"| {r['hub_rank']} | {hf(r['checkpoint'])} | {fmt_dl(r['downloads'])} | `{r.get('gguf_architecture')}` "
            f"| `{r.get('quant_picked')}` | {extra[1](r)} |"
        )
    return out


if newly_converted:
    lines += [f"### Newly converted ({len(newly_converted)}, unsupported in v2)", ""]
    lines += table_rows(
        newly_converted,
        (
            "v2 rejection",
            lambda r: f"`{esc(v2_att[r['checkpoint']].get('unsupported_bucket'))}`",
        ),
    )
    lines.append("")
if regressed:
    lines += [f"### Regressions ({len(regressed)}, converted in v2)", ""]
    lines += table_rows(
        regressed,
        (
            "v3 rejection",
            lambda r: f"`{esc(r.get('unsupported_bucket') or r.get('detail'))}`",
        ),
    )
    lines.append("")
if bucket_changed:
    lines += [f"### Still unsupported, different error ({len(bucket_changed)})", ""]
    lines += [
        "| Hub # | Checkpoint | v2 error | v3 error |",
        "| ---: | --- | --- | --- |",
    ]
    for r, old_b in bucket_changed:
        lines.append(
            f"| {r['hub_rank']} | {hf(r['checkpoint'])} | `{esc(old_b)}` | `{esc(r.get('unsupported_bucket'))}` |"
        )
    lines.append("")
new_by_state = collections.Counter(r["state"] for r in new_entrants)
lines += [
    f"### New entrants ({len(new_entrants)} not seen in v2: "
    + ", ".join(f"{n} {s}" for s, n in new_by_state.most_common())
    + ")",
    "",
]
lines += table_rows(
    sorted(new_entrants, key=lambda r: -r["downloads"])[:25],
    (
        "v3 result",
        lambda r: (
            "converted"
            if r["state"] == "converted"
            else f"`{esc(r.get('unsupported_bucket') or r.get('detail'))}`"
        ),
    ),
)
if len(new_entrants) > 25:
    lines.append(
        f"\n_Top 25 by downloads shown; filter `v2_state == new` in the CSV for all {len(new_entrants)}._"
    )
lines += ["", "---", "", "## Failure Categories Ordered by Download Impact", ""]
lines += [
    "| Priority | Category | Repos | v2 Repos | Downloads | Diagnostic Log File | Top Specific Error Buckets |",
    "| ---: | --- | ---: | ---: | ---: | --- | --- |",
]
for idx, (slug, label, cnt, dl, top_b, _) in enumerate(cat_rows, 1):
    lines.append(
        f"| {idx} | **{label}** | {cnt} | {v2_cat_counts.get(label, 0)} | {dl / 1e6:.2f}M "
        f"| [`reports/logs/{slug}.log`](logs/{slug}.log) | {top_b} |"
    )
lines.append(
    f"| | **Total** | **{n_unsup}** | **{sum(v2_cat_counts.values())}** | **{dl_unsup / 1e6:.2f}M** | {len(cat_rows)} grouped log files | |"
)
lines += ["", "---", "", "## Per-Category Detail", "", "<!-- CATEGORY-NOTES -->", ""]

for idx, (slug, label, cnt, dl, _top_b, pairs) in enumerate(cat_rows, 1):
    b_stats = collections.defaultdict(lambda: [0, 0])
    a_cnt = collections.Counter()
    for r, _ in pairs:
        b_stats[r["unsupported_bucket"]][0] += 1
        b_stats[r["unsupported_bucket"]][1] += r["downloads"]
        a_cnt[r.get("gguf_architecture") or "unknown"] += 1
    lines += [
        f"### {idx}. {label} (`{cnt}` repos · `{dl / 1e6:.2f}M` downloads)",
        f"- **Log:** [`reports/logs/{slug}.log`](logs/{slug}.log)",
        "- **Architectures:** "
        + ", ".join(f"`{a}` ({n})" for a, n in a_cnt.most_common(8)),
        "- **Error buckets:**",
    ]
    for b, (n, bdl) in sorted(b_stats.items(), key=lambda x: (-x[1][1], -x[1][0]))[:8]:
        lines.append(f"  - `{esc(b)}` — {n} repo(s), {fmt_dl(bdl)} downloads")
    if len(b_stats) > 8:
        lines.append(f"  - …and {len(b_stats) - 8} more distinct buckets in the log")
    top = sorted(pairs, key=lambda x: -x[0]["downloads"])[:3]
    lines.append(
        "- **Top repros:** "
        + "; ".join(
            f"{hf(r['checkpoint'])} (`{r.get('quant_picked')}`, {r.get('parts', 1)} part(s), "
            f"ctx `{d.get('context_length')}`, {fmt_dl(r['downloads'])} dl)"
            for r, d in top
        )
    )
    lines.append("")

lines += ["---", "", "## Architecture Coverage (Top 25)", ""]
a_stats = collections.defaultdict(lambda: [0, 0, 0])
for r in att:
    a = r.get("gguf_architecture") or "(unknown)"
    a_stats[a][0 if r["state"] == "converted" else 1] += 1
    a_stats[a][2] += r["downloads"]
a_rows = sorted(a_stats.items(), key=lambda x: (-(x[1][0] + x[1][1]), -x[1][2]))
lines += [
    "| Architecture | Attempted | Converted | Unsupported | Conversion Rate | Downloads |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
]
for a, (c, u, dl) in a_rows[:25]:
    lines.append(
        f"| `{a}` | {c + u} | {c} | {u} | {pct(c, c + u):.1f}% | {dl / 1e6:.2f}M |"
    )
rem = a_rows[25:]
if rem:
    rc, ru, rdl = (sum(x[1][i] for x in rem) for i in range(3))
    lines.append(
        f"| _Other ({len(rem)} architectures)_ | {rc + ru} | {rc} | {ru} | {pct(rc, rc + ru):.1f}% | {rdl / 1e6:.2f}M |"
    )

lines += [
    "",
    "## Conversion Rate by Attempt Band",
    "",
    "| Attempt Band | Converted | Unsupported | Conversion Rate | Downloads |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for start in range(0, n_att, 100):
    sl = att[start : start + 100]
    c = sum(1 for r in sl if r["state"] == "converted")
    lines.append(
        f"| `{start + 1}–{start + len(sl)}` | {c} | {len(sl) - c} | {pct(c, len(sl)):.1f}% | {sum(r['downloads'] for r in sl) / 1e6:.1f}M |"
    )

sk_stats = collections.defaultdict(lambda: [0, 0])
for r in sk:
    sk_stats[r.get("skip_category") or "Other skip"][0] += 1
    sk_stats[r.get("skip_category") or "Other skip"][1] += r["downloads"]
lines += [
    "",
    f"## Pre-Export Skips ({len(sk)} across {s3['total_scanned']} scanned · {dl_sk / 1e6:.1f}M downloads)",
    "",
    "| Skip Reason | Repos | Downloads |",
    "| --- | ---: | ---: |",
]
for reason, (n, dl) in sorted(sk_stats.items(), key=lambda x: -x[1][0]):
    lines.append(f"| {reason} | {n} | {dl / 1e6:.1f}M |")

conv_tot = [r["total_seconds"] for r in conv] or [0]
conv_exp = [r.get("export_seconds", 0) for r in conv] or [0]
lines += [
    "",
    "---",
    "",
    "## Methodology & Reproducibility",
    "",
    f"- **`loom-port`:** nightly wheel `{MANIFEST['wheel']['filename']}` from `{MANIFEST['commit']}` "
    f"(HRX `{MANIFEST['hrx_system_sha'][:12]}`).",
    f"- **Sweep scripts:** `.github/workflows/scripts` and `reports/tools` at `{RUN['scripts_commit']}`; `loom_draft.DEFAULT_QUANT` priority list with deterministic tie-breaking, size-aware fallback (`max_gb=50`), `prefill_capacity=512`, 300 s export timeout, 8 workers.",
    '- **Discovery:** `HfApi.list_models(filter="gguf", sort="downloads")` filtered by `draft_sync.is_llm_model`, streamed in rank order until exactly '
    f"{n_att} checkpoints were attempted (skips do not count).",
    "- **Header-only fetch:** bounded GGUF header reads via HTTP `Range` into sparse local files sized to the Hub LFS entry; no full weights are downloaded.",
    f"- **Diagnostics:** every unsupported model was re-run with full stdout/stderr capture, `loom-model-inspect --catalog`, GGUF scalar metadata, and chat-template context extraction "
    f"(`{n_unsup - len(capture_errors)} / {n_unsup}` captured cleanly).",
    f"- **Timing:** converted models took a median {statistics.median(conv_tot):.2f}s end to end ({statistics.median(conv_exp):.2f}s in `loom-port`).",
    "",
]
(REPORTS_DIR / "DEV-TRIAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print(
    f"converted={n_conv} unsupported={n_unsup} errors={len(errs)} skipped={len(sk)} capture_errors={len(capture_errors)}"
)
print(
    f"delta={dict(delta)} dropped={len(dropped)} newly_converted={len(newly_converted)} regressed={len(regressed)} bucket_changed={len(bucket_changed)}"
)
for p in sorted(REPORTS_DIR.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(OUT_ROOT)!s:60s} {p.stat().st_size / 1024:8.1f} KB")
