#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Self-contained Strix Halo (gfx1151) DevLab benchmarking for loom-port v0.2.0.

Zero dependency on loom-skills. Preserves all v0.1.0 data by requiring the
lp_0.1.0 freeze tag on existing loom-draft repos and publishing v0.2.0 packages
and benchmark records to a dedicated lp_0.2.0 branch (never overwriting main
and never deleting repositories).

Subcommands:
  toolchain    Record binary + source hashes for a built v0.2.0 toolchain.
  schedule     Inspect loom-draft repos, apply retry/concurrency limits, and
               dispatch devlab-bench-model-v02.yml jobs.
  prepare      Resolve GGUF(s) + tokenizer from lp_0.1.0 (or explicit HF args),
               download into the runner cache, and select export capacities.
  export       Run loom-port v0.2.0 and stage portable package files.
  bench-loom   Serve the exported package with pinned loom-serve and measure
               greedy parity + Strix Halo prefill/decode throughput.
  bench-llama  Measure the exact same prompts on llama-server (llamacpp-rocm).
  publish      Merge measurements with lp_0.1.0 baseline numbers, render
               bench_v02.json / README.md / REPORT.md, and push to lp_0.2.0.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import urllib.error
import urllib.request
import zipfile

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from draft_freeze_v01 import (  # noqa: E402
    DEFAULT_TAG as V01_TAG,
    GPU,
    ORG,
    TIMED_METRICS,
    append_summary,
    extract_v01_strix_metrics,
    geomean,
    utc_now_iso,
)

V02_BRANCH = "lp_0.2.0"
V02_TAG = "loom-port-0.2"
SET_TAGS = ("loom-reference-set", "loom-target-set")
MODEL_WORKFLOW = "devlab-bench-model-v02.yml"
TOOLS_WORKFLOW = "devlab-build-tools.yml"
DEFAULT_PLATFORM = "amdgpu:gfx1151"
DEFAULT_CONTEXT = 33280  # 32768 + 512 (multiple of 64) for 32k prefill+decode
DEFAULT_PREFILL = 512
DEFAULT_MEMORY_BYTES = 80_000_000_000
DEFAULT_LLAMACPP_BUILD = "b1384"
FAST_WEIGHTS_BYTES = 2_500_000_000

WAITING_STATUSES = ("queued", "waiting", "pending", "requested")
FAILED_CONCLUSIONS = ("failure", "timed_out", "startup_failure")
PUBLISH_RETRIES = 1
INFRA_RETRIES = 2
INFRA_WAIT = datetime.timedelta(hours=2)
CARD_FAILURE_STEPS = {
    "export with loom-port",
    "bench loom-serve",
}

PACKAGE_ARTIFACT_FILES = (
    "model.loombc",
    "model.loom",
    "prepare.loom",
    "control.loom",
    "weights.loom",
    "token-conventions.json",
    "source-identity.json",
    "draft-weights.loom",
    "proposal-target-weights.loom",
    "proposal-draft-weights.loom",
)

PARITY_PROMPT = (
    "Explain in three clear sentences how a GPU executes matrix multiplication "
    "in parallel using thread blocks and shared memory."
)

DECODE_PROMPT_TASK = (
    "Write a detailed, continuous technical explanation of how tiled matrix "
    "multiplication works on modern GPUs, covering global memory coalescing, "
    "shared memory staging, wave-level matrix instructions, and numerical "
    "accumulation. Keep writing steadily without stopping early."
)

FILLER_PARAGRAPH = (
    "Modern parallel processors organize arithmetic work into independent "
    "workgroups that stage tiles of matrices from high-bandwidth memory into "
    "fast on-chip local data share buffers before executing fused multiply-add "
    "instructions across subgroups. Careful alignment of strides, quantized "
    "block scales, and paged key-value cache blocks keeps compute units "
    "saturated during both long-context prompt ingestion and autoregressive "
    "token decoding across layers. "
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_iso(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def run_title(repo: str, toolchain_sha: str) -> str:
    return f"bench-v02 {repo} {toolchain_sha[:16]}"


def gh_api(
    path: str,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    repo: Optional[str] = None,
) -> Any:
    repository = repo or os.environ["GITHUB_REPOSITORY"]
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/{path}",
        method=method,
        data=data,
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    return json.loads(raw) if raw else None


# ---------------------------------------------------------------------------
# Toolchain identity
# ---------------------------------------------------------------------------


def parse_hrx_commit(module_bazel_text: str) -> Optional[str]:
    match = re.search(
        r'module_name\s*=\s*"hrx".*?commit\s*=\s*"([0-9a-f]{40})"',
        module_bazel_text,
        re.DOTALL,
    )
    return match.group(1) if match else None


def compute_patches_sha256(repo_root: Path) -> str:
    patch_paths = sorted(
        list((repo_root / "build_tools" / "patches").glob("*.patch"))
        + list((repo_root / "lib").rglob("*.patch"))
    )
    digest = hashlib.sha256()
    for path in patch_paths:
        rel = path.relative_to(repo_root).as_posix()
        digest.update(rel.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def capture_version_line(binary: Path) -> Optional[str]:
    if not binary.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except OSError:
        return None
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return output.splitlines()[0].strip() if output else None


def build_toolchain_manifest(
    bin_dir: Path,
    repo_root: Path,
    commit: Optional[str] = None,
) -> Dict[str, Any]:
    version_json = json.loads((repo_root / "version.json").read_text(encoding="utf-8"))
    module_text = (repo_root / "MODULE.bazel").read_text(encoding="utf-8")
    hrx_commit = parse_hrx_commit(module_text)
    patches_sha = compute_patches_sha256(repo_root)
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                text=True,
            ).strip()
        except Exception:  # noqa: BLE001
            commit = "unknown"

    files_sha: Dict[str, str] = {}
    for name in (
        "loom-port",
        "loom-model-inspect",
        "loom-port.assets",
        "loom-serve",
    ):
        path = bin_dir / name
        if path.is_file():
            files_sha[name] = sha256_file(path)

    fingerprint_input = json.dumps(
        {
            "package_version": version_json.get("package-version"),
            "hrx_commit": hrx_commit,
            "hrx_patches_sha256": patches_sha,
            "files_sha256": files_sha,
        },
        sort_keys=True,
    ).encode("utf-8")
    toolchain_sha = sha256_bytes(fingerprint_input)

    return {
        "schema": "loom-port/toolchain/v0.2/1",
        "generated": utc_now_iso(),
        "package_version": version_json.get("package-version"),
        "loom_port_commit": commit,
        "loom_port_version": capture_version_line(bin_dir / "loom-port"),
        "loom_serve_version": capture_version_line(bin_dir / "loom-serve"),
        "hrx_commit": hrx_commit,
        "hrx_patches_sha256": patches_sha,
        "files_sha256": files_sha,
        "sha256": toolchain_sha,
    }


def cmd_toolchain(args: argparse.Namespace) -> int:
    manifest = build_toolchain_manifest(
        Path(args.bin_dir).resolve(),
        Path(args.repo_root).resolve(),
        commit=args.commit,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Checkpoint resolution & capacity selection
# ---------------------------------------------------------------------------


def _split_sort_key(path: str) -> Tuple[int, str]:
    match = re.search(r"-(\d+)-of-(\d+)\.gguf$", path, re.IGNORECASE)
    if match:
        return (int(match.group(1)), path)
    return (0, path)


def extract_checkpoint_from_v01(
    model_json: Optional[Dict[str, Any]],
    lock_json: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract primary GGUF + split parts from v0.1.0 model.json / model.json.lock."""
    origins: Dict[str, Dict[str, Any]] = {}
    if isinstance(model_json, dict):
        origins.update(model_json.get("origins") or {})
    if isinstance(lock_json, dict):
        for name, entry in (lock_json.get("origins") or {}).items():
            if not isinstance(entry, dict):
                continue
            req = entry.get("requested") or {}
            res = entry.get("resolved") or {}
            if name not in origins and req.get("repository"):
                origins[name] = {
                    "kind": req.get("kind", "hf"),
                    "repository": req["repository"],
                    "revision": res.get("revision") or req.get("revision") or "main",
                }
            elif name in origins and res.get("revision"):
                origins[name] = dict(origins[name], revision=res["revision"])

    checkpoint_origin = origins.get("checkpoint") or {}
    repo = checkpoint_origin.get("repository")
    revision = checkpoint_origin.get("revision") or "main"

    raw_files: List[Dict[str, Any]] = []
    if isinstance(lock_json, dict):
        for entry in lock_json.get("files") or []:
            if not isinstance(entry, dict):
                continue
            origin_ref = str(entry.get("origin") or "")
            if not origin_ref.startswith("@checkpoint/"):
                continue
            rel_path = origin_ref[len("@checkpoint/") :]
            if not rel_path.lower().endswith(".gguf"):
                continue
            if "mmproj" in rel_path.lower():
                continue
            raw_files.append(
                {
                    "path": rel_path,
                    "size": int(entry.get("size") or 0),
                    "sha256": entry.get("sha256"),
                }
            )

    if not raw_files and isinstance(model_json, dict):
        seen: Set[str] = set()
        for variant in (model_json.get("variants") or {}).values():
            for service in (variant.get("services") or {}).values():
                for param in (service.get("parameters") or {}).values():
                    for entry in param.get("files") or []:
                        origin_ref = str(entry.get("origin") or "")
                        if not origin_ref.startswith("@checkpoint/"):
                            continue
                        rel_path = origin_ref[len("@checkpoint/") :]
                        if (
                            rel_path.lower().endswith(".gguf")
                            and "mmproj" not in rel_path.lower()
                            and rel_path not in seen
                        ):
                            seen.add(rel_path)
                            raw_files.append(
                                {"path": rel_path, "size": 0, "sha256": None}
                            )

    raw_files.sort(key=lambda item: _split_sort_key(item["path"]))
    if not repo or not raw_files:
        raise ValueError(
            "Could not extract @checkpoint GGUF origin from v0.1.0 model.json / lock"
        )
    return {
        "repository": repo,
        "revision": revision,
        "files": raw_files,
        "weights_bytes": sum(f.get("size") or 0 for f in raw_files),
    }


def choose_capacities(
    target_context: int,
    target_prefill: int,
    native_context: Optional[int],
) -> Tuple[int, int]:
    """Choose Serve-compatible (context_capacity, prefill_capacity).

    loom-port v0.2.0 Serve packages require context_capacity % 64 == 0 and
    1 <= prefill_capacity <= context_capacity.
    """
    effective_ctx = target_context
    if native_context and native_context > 0:
        effective_ctx = min(effective_ctx, native_context)
    effective_ctx = max(64, (effective_ctx // 64) * 64)
    effective_prefill = max(1, min(target_prefill, effective_ctx))
    return effective_ctx, effective_prefill


def parse_inspector_metadata(text: str) -> Dict[str, Any]:
    """Extract architecture and native context_length from loom-model-inspect output."""
    out: Dict[str, Any] = {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            arch = parsed.get("architecture") or parsed.get("general.architecture")
            if arch:
                out["architecture"] = str(arch)
            ctx = parsed.get("context_length")
            if isinstance(ctx, int) and ctx > 0:
                out["native_context"] = ctx
            return out
    except ValueError:
        pass

    arch_m = re.search(r"(?:architecture|arch)\s*[:=]\s*([A-Za-z0-9_.-]+)", text, re.I)
    if arch_m:
        out["architecture"] = arch_m.group(1)
    ctx_m = re.search(r"context[_\s-]length\s*[:=]\s*(\d+)", text, re.I)
    if ctx_m:
        out["native_context"] = int(ctx_m.group(1))
    return out


def ensure_gguf_alias(target_path: Path, alias_dir: Path, filename: str) -> Path:
    """Create a .gguf-suffixed symlink alias pointing to the cached blob."""
    alias_dir.mkdir(parents=True, exist_ok=True)
    safe_name = os.path.basename(filename)
    if not safe_name.lower().endswith(".gguf"):
        safe_name += ".gguf"
    alias = alias_dir / safe_name
    if alias.is_symlink() or alias.exists():
        alias.unlink()
    alias.symlink_to(target_path.resolve())
    return alias


def cmd_prepare(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    inputs_dir = work / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    tags: List[str] = []
    v01_revision_used: Optional[str] = None
    tokenizer_source = ""
    tokenizer_path: Optional[Path] = None

    if args.checkpoint_repo and args.gguf_file:
        files = [
            {"path": p.strip(), "size": 0, "sha256": None}
            for p in args.gguf_file.split(",")
            if p.strip()
        ]
        checkpoint = {
            "repository": args.checkpoint_repo,
            "revision": args.checkpoint_revision or "main",
            "files": files,
            "weights_bytes": 0,
        }
    else:
        info_obj = api.model_info(args.repo)
        tags = list(info_obj.tags or [])
        refs = api.list_repo_refs(args.repo, repo_type="model")
        tag_names = {t.name for t in (refs.tags or [])}
        rev = args.v01_revision if args.v01_revision in tag_names else "main"
        v01_revision_used = rev

        def read_repo_json(name: str) -> Optional[Dict[str, Any]]:
            try:
                p = hf_hub_download(args.repo, name, revision=rev)
                return json.loads(Path(p).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return None

        model_json = read_repo_json("model.json")
        lock_json = read_repo_json("model.json.lock")
        checkpoint = extract_checkpoint_from_v01(model_json, lock_json)

        try:
            tok_cached = Path(
                hf_hub_download(args.repo, "tokenizer.json", revision=rev)
            )
            tokenizer_path = inputs_dir / "tokenizer.json"
            shutil.copy2(tok_cached, tokenizer_path)
            tokenizer_source = f"{args.repo}@{rev}:tokenizer.json"
        except Exception:  # noqa: BLE001
            tokenizer_path = None

    if tokenizer_path is None:
        tok_repo = args.tokenizer_repo or checkpoint["repository"]
        tok_cached = Path(hf_hub_download(tok_repo, "tokenizer.json", revision="main"))
        tokenizer_path = inputs_dir / "tokenizer.json"
        shutil.copy2(tok_cached, tokenizer_path)
        tokenizer_source = f"{tok_repo}@main:tokenizer.json"

    gguf_aliases: List[str] = []
    total_bytes = 0
    for item in checkpoint["files"]:
        cached = Path(
            hf_hub_download(
                checkpoint["repository"],
                item["path"],
                revision=checkpoint["revision"],
            )
        )
        size = cached.stat().st_size
        item["size"] = item.get("size") or size
        total_bytes += size
        alias = ensure_gguf_alias(cached, inputs_dir, item["path"])
        gguf_aliases.append(str(alias))
    checkpoint["weights_bytes"] = checkpoint.get("weights_bytes") or total_bytes

    inspect_meta: Dict[str, Any] = {}
    inspect_bin = Path(args.bin_dir) / "loom-model-inspect" if args.bin_dir else None
    if inspect_bin and inspect_bin.is_file():
        proc = subprocess.run(
            [str(inspect_bin), f"--gguf={gguf_aliases[0]}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        inspect_meta = parse_inspector_metadata(proc.stdout + "\n" + proc.stderr)
        (work / "inspect.log").write_text(
            proc.stdout + "\n" + proc.stderr, encoding="utf-8"
        )

    ctx_cap, prefill_cap = choose_capacities(
        args.context_capacity,
        args.prefill_capacity,
        inspect_meta.get("native_context"),
    )
    fast = bool(
        args.fast
        if args.fast is not None
        else (checkpoint["weights_bytes"] < FAST_WEIGHTS_BYTES)
    )
    plan = {
        "schema": "loom-port/plan/v0.2/1",
        "repo": args.repo,
        "v01_revision": v01_revision_used,
        "tags": tags,
        "checkpoint": checkpoint,
        "gguf_aliases": gguf_aliases,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_source": tokenizer_source,
        "inspect": inspect_meta,
        "platform": args.platform,
        "format": args.format,
        "context_capacity": ctx_cap,
        "prefill_capacity": prefill_cap,
        "fast": fast,
    }
    plan_path = work / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Export with loom-port v0.2.0
# ---------------------------------------------------------------------------


def make_portable_model_json(
    model_doc: Dict[str, Any],
    primary_gguf_name: str,
    tokenizer_filename: str = "tokenizer.json",
) -> Dict[str, Any]:
    """Strip runner-local absolute paths from model.json before Hub upload."""
    portable = json.loads(json.dumps(model_doc))
    definition = portable.get("definition")
    if isinstance(definition, dict):
        definition["weights"] = os.path.basename(primary_gguf_name)
        definition["tokenizer"] = tokenizer_filename
    return portable


def compute_package_artifacts_sha256(pkg_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in sorted(PACKAGE_ARTIFACT_FILES):
        path = pkg_dir / name
        if path.is_file():
            digest.update(name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def cmd_export(args: argparse.Namespace) -> int:
    work = Path(args.work).resolve()
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    toolchain = (
        json.loads(Path(args.toolchain).read_text(encoding="utf-8"))
        if args.toolchain and Path(args.toolchain).is_file()
        else {}
    )

    loom_port_bin = Path(args.bin_dir).resolve() / "loom-port"
    pkg_dir = work / "pkg"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)

    aliases = plan["gguf_aliases"]
    cmd = [
        str(loom_port_bin),
        f"--gguf={aliases[0]}",
        *[f"--gguf-part={part}" for part in aliases[1:]],
        f"--tokenizer={plan['tokenizer_path']}",
        f"--platform={plan['platform']}",
        f"--context-capacity={plan['context_capacity']}",
        f"--prefill-capacity={plan['prefill_capacity']}",
        f"--format={plan['format']}",
        f"--output-dir={pkg_dir}",
    ]
    print("+", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=args.timeout,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    log_text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    (work / "export.log").write_text(log_text, encoding="utf-8")

    result: Dict[str, Any] = {
        "schema": "loom-port/export/v0.2/1",
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "seconds": elapsed,
        "command": cmd,
        "log_tail": log_text.strip()[-4000:],
    }
    if proc.returncode != 0 or not (pkg_dir / "model.json").is_file():
        (work / "export.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(log_text, file=sys.stderr)
        return proc.returncode or 1

    model_doc = json.loads((pkg_dir / "model.json").read_text(encoding="utf-8"))
    artifacts_sha = compute_package_artifacts_sha256(pkg_dir)
    result.update(
        {
            "model_name": model_doc.get("name"),
            "artifacts_sha256": artifacts_sha,
            "files": sorted(p.name for p in pkg_dir.iterdir() if p.is_file()),
        }
    )

    portable_dir = work / "portable_pkg"
    if portable_dir.exists():
        shutil.rmtree(portable_dir)
    portable_dir.mkdir(parents=True)
    for item in pkg_dir.iterdir():
        if item.is_file() and item.name != "model.json":
            shutil.copy2(item, portable_dir / item.name)
    if not (portable_dir / "tokenizer.json").is_file():
        shutil.copy2(plan["tokenizer_path"], portable_dir / "tokenizer.json")
    portable_model = make_portable_model_json(
        model_doc,
        plan["checkpoint"]["files"][0]["path"],
        "tokenizer.json",
    )
    (portable_dir / "model.json").write_text(
        json.dumps(portable_model, indent=2) + "\n", encoding="utf-8"
    )
    checkpoint_meta = {
        "schema": "loom-port/checkpoint/v0.2/1",
        "checkpoint": plan["checkpoint"],
        "tokenizer_source": plan["tokenizer_source"],
        "platform": plan["platform"],
        "format": plan["format"],
        "context_capacity": plan["context_capacity"],
        "prefill_capacity": plan["prefill_capacity"],
        "artifacts_sha256": artifacts_sha,
        "toolchain": toolchain,
    }
    (portable_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint_meta, indent=2) + "\n", encoding="utf-8"
    )

    (work / "export.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Exported {result['model_name']} in {elapsed:.2f}s "
        f"(artifacts {artifacts_sha[:12]})",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# HTTP / SSE benchmark runner (shared by loom-serve and llama-server)
# ---------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def stop_process(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    for sig, wait_s in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            continue


def http_get_json(url: str, timeout: float = 10.0) -> Any:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_loom_serve(
    base_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float = 600.0,
) -> str:
    """Wait until loom-serve reports at least one ready model via /v1/status."""
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"loom-serve exited early with code {proc.returncode}")
        try:
            status = http_get_json(f"{base_url}/v1/status", timeout=5.0)
            models = status.get("models") if isinstance(status, dict) else None
            if isinstance(models, list):
                for entry in models:
                    state = str(entry.get("state") or entry.get("status") or "").lower()
                    if state == "failed":
                        raise RuntimeError(
                            f"loom-serve model registration failed: {entry}"
                        )
                    if state == "ready" and entry.get("name"):
                        return str(entry["name"])
            if isinstance(models, dict):
                for name, entry in models.items():
                    state = str(
                        (entry or {}).get("state") or (entry or {}).get("status") or ""
                    ).lower()
                    if state == "failed":
                        raise RuntimeError(f"loom-serve model {name} failed: {entry}")
                    if state == "ready":
                        return str(name)
            listing = http_get_json(f"{base_url}/v1/models", timeout=5.0)
            data = listing.get("data") if isinstance(listing, dict) else None
            if isinstance(data, list) and data:
                first_id = data[0].get("id")
                if first_id:
                    return str(first_id)
        except urllib.error.URLError as exc:
            last_error = str(exc)
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
        time.sleep(0.5)
    raise TimeoutError(
        f"loom-serve did not become ready within {timeout_s}s ({last_error})"
    )


def wait_for_llama_server(
    base_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float = 300.0,
) -> str:
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            health = http_get_json(f"{base_url}/health", timeout=5.0)
            if isinstance(health, dict) and health.get("status") == "ok":
                listing = http_get_json(f"{base_url}/v1/models", timeout=5.0)
                data = listing.get("data") if isinstance(listing, dict) else []
                if data and data[0].get("id"):
                    return str(data[0]["id"])
                return "llama"
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise TimeoutError(
        f"llama-server did not become ready within {timeout_s}s ({last_error})"
    )


def parse_sse_events(
    lines: Sequence[Tuple[float, bytes]],
    t0: float,
) -> Dict[str, Any]:
    """Parse timed SSE lines from /v1/chat/completions into prefill/decode metrics."""
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks: List[str] = []
    reasoning_chunks: List[str] = []
    chunk_count = 0
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    for ts, raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            if payload == "[DONE]" and t_last is None:
                t_last = ts
            continue
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        if isinstance(obj.get("timings"), dict):
            timings = obj["timings"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if content or reasoning:
                if t_first is None:
                    t_first = ts
                t_last = ts
                chunk_count += 1
                if content:
                    chunks.append(str(content))
                if reasoning:
                    reasoning_chunks.append(str(reasoning))

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunk_count)
    ttft_s = (t_first - t0) if t_first is not None else None
    decode_s = (
        (t_last - t_first)
        if (t_first is not None and t_last is not None and t_last > t_first)
        else None
    )
    prefill_tok_s = (
        round(prompt_tokens / ttft_s, 3)
        if (prompt_tokens > 0 and ttft_s and ttft_s > 0)
        else None
    )
    decode_tok_s = (
        round((completion_tokens - 1) / decode_s, 3)
        if (completion_tokens > 1 and decode_s and decode_s > 0)
        else None
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "chunk_count": chunk_count,
        "ttft_s": round(ttft_s, 4) if ttft_s is not None else None,
        "decode_s": round(decode_s, 4) if decode_s is not None else None,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "text": "".join(chunks),
        "reasoning": "".join(reasoning_chunks),
        "timings": timings or None,
    }


def stream_chat_completion(
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    body = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    timed_lines: List[Tuple[float, bytes]] = []
    t0 = time.monotonic()
    with opener.open(req, timeout=timeout_s) as resp:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            timed_lines.append((time.monotonic(), raw_line))
    return parse_sse_events(timed_lines, t0)


def make_prompt_for_tokens(
    target_tokens: int,
    nonce: str,
    task: str,
    tokenizer: Any = None,
) -> str:
    """Build a deterministic prompt close to TARGET_TOKENS with a unique nonce."""
    header = f"[bench-run:{nonce}] Read the reference passage below.\n\n"
    footer = f"\n\nTask: {task}"
    if target_tokens <= 96:
        return f"[bench-run:{nonce}] {task}"

    def count_tokens(text: str) -> int:
        if tokenizer is not None:
            return len(tokenizer.encode(text).ids)
        return max(1, len(text) // 4)

    base_tokens = count_tokens(header + footer)
    need = max(64, target_tokens - base_tokens)
    para_tokens = max(1, count_tokens(FILLER_PARAGRAPH))
    repeats = max(1, int(round(need / para_tokens)))
    body = FILLER_PARAGRAPH * repeats

    if tokenizer is not None:
        ids = tokenizer.encode(body).ids
        if len(ids) > need:
            body = tokenizer.decode(ids[:need], skip_special_tokens=True)
    else:
        max_chars = need * 4
        if len(body) > max_chars:
            body = body[:max_chars]
    return header + body + footer


def workload_schedule(context_capacity: int) -> List[Dict[str, Any]]:
    """Standardized single-stream Strix Halo workloads matching v0.1.0 keys."""
    cases = [
        {
            "name": "decode",
            "target_tokens": 64,
            "max_tokens": 128,
            "record_prefill": None,
            "record_decode": "decode",
            "task": DECODE_PROMPT_TASK,
        },
        {
            "name": "prefill_1k",
            "target_tokens": 1024,
            "max_tokens": 16,
            "record_prefill": "prefill_1k",
            "record_decode": None,
            "task": "Summarize the key theme in one short sentence.",
        },
        {
            "name": "prefill_2k",
            "target_tokens": 2048,
            "max_tokens": 64,
            "record_prefill": "prefill_2k",
            "record_decode": "decode_2k",
            "task": DECODE_PROMPT_TASK,
        },
        {
            "name": "prefill_8k",
            "target_tokens": 8192,
            "max_tokens": 16,
            "record_prefill": "prefill_8k",
            "record_decode": None,
            "task": "Summarize the key theme in one short sentence.",
        },
        {
            "name": "prefill_16k",
            "target_tokens": 16384,
            "max_tokens": 16,
            "record_prefill": "prefill_16k",
            "record_decode": None,
            "task": "Summarize the key theme in one short sentence.",
        },
        {
            "name": "prefill_32k",
            "target_tokens": 32000,
            "max_tokens": 64,
            "record_prefill": "prefill_32k",
            "record_decode": "decode_32k",
            "task": DECODE_PROMPT_TASK,
        },
    ]
    return [
        c
        for c in cases
        if c["target_tokens"] + c["max_tokens"] + 192 <= context_capacity
    ]


def load_hf_tokenizer(tokenizer_path: Path) -> Any:
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(tokenizer_path))
    except Exception:  # noqa: BLE001
        return None


def run_benchmark_suite(
    base_url: str,
    model_name: str,
    context_capacity: int,
    repeats: int,
    tokenizer_path: Path,
    engine_label: str,
) -> Dict[str, Any]:
    tokenizer = load_hf_tokenizer(tokenizer_path)

    # Warmup (untimed)
    _ = stream_chat_completion(
        base_url,
        model_name,
        "Hello! Reply with one short sentence.",
        max_tokens=16,
    )

    # Deterministic greedy parity sample
    parity = stream_chat_completion(
        base_url,
        model_name,
        PARITY_PROMPT,
        max_tokens=32,
    )

    metrics_samples: Dict[str, List[float]] = {}
    cases_out: Dict[str, Any] = {}
    for case in workload_schedule(context_capacity):
        samples: List[Dict[str, Any]] = []
        for idx in range(repeats):
            nonce = f"{engine_label}-{case['name']}-{idx}-{int(time.time())}"
            prompt = make_prompt_for_tokens(
                case["target_tokens"],
                nonce=nonce,
                task=case["task"],
                tokenizer=tokenizer,
            )
            res = stream_chat_completion(
                base_url,
                model_name,
                prompt,
                max_tokens=case["max_tokens"],
            )
            samples.append(
                {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "ttft_s": res["ttft_s"],
                    "decode_s": res["decode_s"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "timings": res["timings"],
                }
            )
            if case["record_prefill"] and res["prefill_tok_s"]:
                metrics_samples.setdefault(case["record_prefill"], []).append(
                    res["prefill_tok_s"]
                )
            if case["record_decode"] and res["decode_tok_s"]:
                metrics_samples.setdefault(case["record_decode"], []).append(
                    res["decode_tok_s"]
                )
        cases_out[case["name"]] = {
            "target_tokens": case["target_tokens"],
            "max_tokens": case["max_tokens"],
            "samples": samples,
        }

    medians = {
        key: round(statistics.median(vals), 3)
        for key, vals in metrics_samples.items()
        if vals
    }
    return {
        "engine": engine_label,
        "model_name": model_name,
        "repeats": repeats,
        "parity": {
            "prompt": PARITY_PROMPT,
            "text": parity["text"],
            "reasoning": parity["reasoning"],
            "prompt_tokens": parity["prompt_tokens"],
            "completion_tokens": parity["completion_tokens"],
        },
        "medians": medians,
        "cases": cases_out,
    }


def collect_host_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "gpu": GPU,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        out = subprocess.check_output(["lscpu"], text=True, timeout=10)
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except Exception:  # noqa: BLE001
        pass
    return info


def cmd_bench_loom(args: argparse.Namespace) -> int:
    work = Path(args.work).resolve()
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    loom_serve = Path(args.bin_dir).resolve() / "loom-serve"
    model_json = work / "pkg" / "model.json"
    if not model_json.is_file():
        raise FileNotFoundError(f"Exported model.json not found: {model_json}")

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(loom_serve),
        f"--device={args.device}",
        f"--pool_backing={args.pool_backing}",
        f"--model={model_json}",
        f"--listen=127.0.0.1:{port}",
    ]
    if args.pool_backing == "elastic" and args.memory_bytes:
        cmd.append(f"--memory_bytes={args.memory_bytes}")

    log_path = work / "loom-serve.log"
    print("+", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            model_name = wait_for_loom_serve(
                base_url, proc, timeout_s=args.startup_timeout
            )
            repeats = args.repeats or (6 if plan.get("fast") else 3)
            result = run_benchmark_suite(
                base_url,
                model_name=model_name,
                context_capacity=int(plan["context_capacity"]),
                repeats=repeats,
                tokenizer_path=Path(plan["tokenizer_path"]),
                engine_label="loom-serve",
            )
            result["command"] = cmd
            result["pool_backing"] = args.pool_backing
            result["memory_bytes"] = args.memory_bytes
            result["host"] = collect_host_info()
            (work / "loom_perf.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print("loom-serve medians:", json.dumps(result["medians"]), flush=True)
            return 0
        finally:
            stop_process(proc)


def resolve_llamacpp_binary(build: str, cache_dir: Path) -> Path:
    """Download and cache llama-server from lemonade-sdk/llamacpp-rocm releases."""
    dest = cache_dir / build
    for candidate in dest.rglob("llama-server"):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    dest.mkdir(parents=True, exist_ok=True)
    release = gh_api(
        f"releases/tags/{build}",
        repo="lemonade-sdk/llamacpp-rocm",
    )
    assets = release.get("assets") or []

    def asset_score(asset: Dict[str, Any]) -> Tuple[int, int]:
        name = str(asset.get("name") or "").lower()
        if "linux" not in name and "ubuntu" not in name:
            return (-1, 0)
        if not (
            name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")
        ):
            return (-1, 0)
        score = 1
        if "gfx1151" in name:
            score += 4
        if "rocm" in name or "hip" in name:
            score += 2
        if "x64" in name or "x86_64" in name:
            score += 1
        return (score, int(asset.get("size") or 0))

    ranked = sorted(assets, key=asset_score, reverse=True)
    if not ranked or asset_score(ranked[0])[0] < 0:
        names = [a.get("name") for a in assets]
        raise RuntimeError(
            f"No Linux llamacpp-rocm asset found in release {build}: {names}"
        )
    chosen = ranked[0]
    archive_path = dest / str(chosen["name"])
    print(f"Downloading {chosen['name']} from llamacpp-rocm/{build}...", flush=True)
    urllib.request.urlretrieve(chosen["browser_download_url"], archive_path)

    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest)
    archive_path.unlink(missing_ok=True)

    for candidate in dest.rglob("llama-server"):
        if candidate.is_file():
            candidate.chmod(candidate.stat().st_mode | 0o111)
            return candidate
    raise FileNotFoundError(
        f"llama-server binary not found after extracting {chosen['name']}"
    )


def cmd_bench_llama(args: argparse.Namespace) -> int:
    work = Path(args.work).resolve()
    plan = json.loads((work / "plan.json").read_text(encoding="utf-8"))
    if args.llama_server:
        llama_bin = Path(args.llama_server).resolve()
    else:
        llama_bin = resolve_llamacpp_binary(
            args.llamacpp, Path(args.llamacpp_cache).resolve()
        )

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(llama_bin),
        "--model",
        plan["gguf_aliases"][0],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(plan["context_capacity"]),
        "--n-gpu-layers",
        "99",
        "--flash-attn",
        "on",
        "--parallel",
        "1",
        "--no-warmup",
    ]
    env = dict(os.environ)
    lib_dir = str(llama_bin.parent)
    env["LD_LIBRARY_PATH"] = (
        f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else lib_dir
    )

    log_path = work / "llama-server.log"
    print("+", " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            model_name = wait_for_llama_server(
                base_url, proc, timeout_s=args.startup_timeout
            )
            repeats = args.repeats or (6 if plan.get("fast") else 3)
            result = run_benchmark_suite(
                base_url,
                model_name=model_name,
                context_capacity=int(plan["context_capacity"]),
                repeats=repeats,
                tokenizer_path=Path(plan["tokenizer_path"]),
                engine_label=f"llamacpp-rocm/{args.llamacpp}",
            )
            result["command"] = cmd
            result["baseline_version"] = f"llamacpp-rocm/{args.llamacpp}"
            (work / "llama_perf.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print("llama-server medians:", json.dumps(result["medians"]), flush=True)
            return 0
        finally:
            stop_process(proc)


# ---------------------------------------------------------------------------
# Publishing results & card rendering (to lp_0.2.0 branch ONLY)
# ---------------------------------------------------------------------------


def build_bench_record(
    plan: Dict[str, Any],
    export: Dict[str, Any],
    loom_perf: Dict[str, Any],
    llama_perf: Optional[Dict[str, Any]],
    toolchain: Dict[str, Any],
    v01_info: Optional[Dict[str, Any]],
    run_id: str,
    run_url: str,
    branch: str,
) -> Dict[str, Any]:
    loom_med = loom_perf.get("medians") or {}
    llama_med = (llama_perf or {}).get("medians") or {}

    metrics: Dict[str, Dict[str, Any]] = {}
    speedups: List[float] = []
    for key in TIMED_METRICS:
        lv = loom_med.get(key)
        bv = llama_med.get(key)
        if lv is None and bv is None:
            continue
        entry: Dict[str, Any] = {"loom": lv, "baseline": bv}
        if lv and bv:
            ratio = round(lv / bv, 4)
            entry["speedup"] = ratio
            speedups.append(ratio)
        metrics[key] = entry

    v01_metrics, v01_devlab, v01_baseline = extract_v01_strix_metrics(v01_info)
    v01_rows: Dict[str, Dict[str, Any]] = {}
    v02_vs_v01_ratios: List[float] = []
    v01_speedups: List[float] = []
    for key in TIMED_METRICS:
        if key not in metrics and key not in v01_metrics:
            continue
        v02_loom = (metrics.get(key) or {}).get("loom")
        v01_entry = v01_metrics.get(key) or {}
        v01_loom = v01_entry.get("loom")
        if v01_entry.get("speedup"):
            v01_speedups.append(v01_entry["speedup"])
        row: Dict[str, Any] = {
            "v02_loom": v02_loom,
            "v01_loom": v01_loom,
            "v02_speedup": (metrics.get(key) or {}).get("speedup"),
            "v01_speedup": v01_entry.get("speedup"),
        }
        if v02_loom and v01_loom:
            ratio = round(v02_loom / v01_loom, 4)
            row["v02_vs_v01"] = ratio
            v02_vs_v01_ratios.append(ratio)
        v01_rows[key] = row

    loom_text = (loom_perf.get("parity") or {}).get("text") or ""
    llama_text = ((llama_perf or {}).get("parity") or {}).get("text") or ""
    prefix_match = 0
    for a, b in zip(loom_text, llama_text):
        if a != b:
            break
        prefix_match += 1

    return {
        "schema": "loom-port/bench/v0.2/1",
        "generated": utc_now_iso(),
        "repo": plan["repo"],
        "branch": branch,
        "toolchain": toolchain,
        "checkpoint": plan["checkpoint"],
        "package": {
            "model_name": export.get("model_name"),
            "platform": plan["platform"],
            "format": plan["format"],
            "context_capacity": plan["context_capacity"],
            "prefill_capacity": plan["prefill_capacity"],
            "artifacts_sha256": export.get("artifacts_sha256"),
            "export_seconds": export.get("seconds"),
        },
        "device": {
            "gpu": GPU,
            "pool_backing": loom_perf.get("pool_backing"),
            "memory_bytes": loom_perf.get("memory_bytes"),
            "host": loom_perf.get("host"),
        },
        "baseline": {
            "version": (llama_perf or {}).get("baseline_version"),
        },
        "run": {
            "id": run_id,
            "url": run_url,
        },
        "parity": {
            "prompt": PARITY_PROMPT,
            "exact_text_match": bool(llama_text) and loom_text == llama_text,
            "matching_prefix_chars": prefix_match,
            "loom_text": loom_text,
            "llama_text": llama_text,
        },
        "metrics": metrics,
        "summary": {
            "speedup_geomean": round(geomean(speedups), 4) if speedups else None,
            "v01_speedup_geomean": (
                round(geomean(v01_speedups), 4) if v01_speedups else None
            ),
            "v02_vs_v01_geomean": (
                round(geomean(v02_vs_v01_ratios), 4) if v02_vs_v01_ratios else None
            ),
        },
        "comparison_v01": {
            "revision": plan.get("v01_revision") or V01_TAG,
            "devlab": v01_devlab,
            "baseline_version": v01_baseline,
            "metrics": v01_rows,
        },
    }


def render_readme(record: Dict[str, Any], tags: Sequence[str]) -> str:
    merged_tags = sorted(set(tags) | {V02_TAG})
    tag_yaml = "\n".join(f"- {t}" for t in merged_tags)
    pkg = record["package"]
    tc = record["toolchain"]
    ckpt = record["checkpoint"]
    summary = record["summary"]
    v01_cmp = (record.get("comparison_v01") or {}).get("metrics") or {}

    lines = [
        "---",
        "tags:",
        tag_yaml,
        "---",
        "",
        f"# {record['repo']} (`{record['branch']}`)",
        "",
        f"Exported with **loom-port {tc.get('package_version') or '0.2.0'}** "
        f"(`{(tc.get('loom_port_commit') or '')[:12]}`, HRX `{(tc.get('hrx_commit') or '')[:12]}`) "
        f"from `{ckpt['repository']}` (`{ckpt['revision'][:12]}`).",
        "",
        f"> **v0.1.0 data preserved:** The original v0.1.0 package and benchmark "
        f"records remain intact on `main` and tag `{V01_TAG}`.",
        "",
        "## Strix Halo (`gfx1151`) Benchmark Summary",
        "",
        f"- **Loom v0.2.0 vs llama.cpp geomean:** `{summary.get('speedup_geomean')}`x",
        f"- **Loom v0.2.0 vs Loom v0.1.0 geomean:** `{summary.get('v02_vs_v01_geomean')}`x",
        f"- **Capacities:** `context={pkg['context_capacity']}`, `prefill={pkg['prefill_capacity']}`, `platform={pkg['platform']}`",
        f"- **Baseline:** `{record['baseline'].get('version')}`",
        f"- **Run:** {record['run'].get('url')}",
        "",
        "| Workload | Loom v0.2.0 (tok/s) | llama.cpp (tok/s) | v0.2.0 / llama.cpp | Loom v0.1.0 (tok/s) | v0.2.0 / v0.1.0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in TIMED_METRICS:
        m = record["metrics"].get(key)
        c = v01_cmp.get(key) or {}
        if not m and not c:
            continue

        def fmt(val: Optional[float], suffix: str = "") -> str:
            return f"{val:.2f}{suffix}" if isinstance(val, (int, float)) else "-"

        lines.append(
            f"| `{key}` | {fmt((m or {}).get('loom'))} | {fmt((m or {}).get('baseline'))} | "
            f"{fmt((m or {}).get('speedup'), 'x')} | {fmt(c.get('v01_loom'))} | "
            f"{fmt(c.get('v02_vs_v01'), 'x')} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_report(
    record: Dict[str, Any],
    loom_perf: Dict[str, Any],
    llama_perf: Optional[Dict[str, Any]],
) -> str:
    lines = [
        f"# Benchmark Report: {record['repo']} ({record['branch']})",
        "",
        f"- Generated: `{record['generated']}`",
        f"- Run: {record['run'].get('url')}",
        f"- Artifacts SHA-256: `{record['package'].get('artifacts_sha256')}`",
        f"- Toolchain SHA-256: `{record['toolchain'].get('sha256')}`",
        f"- Export time: `{record['package'].get('export_seconds')}s`",
        "",
        "## Greedy Parity Check",
        "",
        f"- Exact text match: `{record['parity']['exact_text_match']}` "
        f"(matching prefix: `{record['parity']['matching_prefix_chars']}` chars)",
        "",
        "**Loom v0.2.0:**",
        "```text",
        record["parity"]["loom_text"],
        "```",
        "",
        "**llama.cpp:**",
        "```text",
        record["parity"]["llama_text"],
        "```",
        "",
        "## Raw Samples",
        "",
        "```json",
        json.dumps(
            {
                "loom_cases": loom_perf.get("cases"),
                "llama_cases": (llama_perf or {}).get("cases"),
            },
            indent=2,
        ),
        "```",
        "",
    ]
    return "\n".join(lines)


def cmd_publish(args: argparse.Namespace) -> int:
    from huggingface_hub import (
        CommitOperationAdd,
        CommitOperationDelete,
        HfApi,
        hf_hub_download,
    )

    out_dir = Path(args.out).resolve()
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    export = json.loads((out_dir / "export.json").read_text(encoding="utf-8"))
    loom_perf = json.loads((out_dir / "loom_perf.json").read_text(encoding="utf-8"))
    llama_path = out_dir / "llama_perf.json"
    llama_perf = (
        json.loads(llama_path.read_text(encoding="utf-8"))
        if llama_path.is_file()
        else None
    )
    toolchain_path = out_dir / "toolchain.json"
    toolchain = (
        json.loads(toolchain_path.read_text(encoding="utf-8"))
        if toolchain_path.is_file()
        else {}
    )

    api = HfApi()
    repo = plan["repo"]
    v01_info = None
    try:
        v01_rev = plan.get("v01_revision") or V01_TAG
        cached = hf_hub_download(repo, "info.json", revision=v01_rev)
        v01_info = json.loads(Path(cached).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        v01_info = None

    record = build_bench_record(
        plan=plan,
        export=export,
        loom_perf=loom_perf,
        llama_perf=llama_perf,
        toolchain=toolchain,
        v01_info=v01_info,
        run_id=args.run,
        run_url=args.url,
        branch=args.branch,
    )
    readme = render_readme(record, plan.get("tags") or [])
    report = render_report(record, loom_perf, llama_perf)

    stage = out_dir / "portable_pkg"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "bench_v02.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    (stage / "README.md").write_text(readme, encoding="utf-8")
    (stage / "REPORT.md").write_text(report, encoding="utf-8")

    if args.no_upload:
        print(f"Prepared upload locally in {stage} (--no-upload)")
        return 0

    if not api.repo_exists(repo, repo_type="model"):
        api.create_repo(repo, repo_type="model", exist_ok=True)

    refs = api.list_repo_refs(repo, repo_type="model")
    branch_names = {b.name for b in (refs.branches or [])}
    tag_names = {t.name for t in (refs.tags or [])}
    if args.branch not in branch_names:
        base_rev = V01_TAG if V01_TAG in tag_names else "main"
        api.create_branch(
            repo,
            branch=args.branch,
            revision=base_rev,
            repo_type="model",
            exist_ok=True,
        )

    local_files = {p.name: p for p in stage.iterdir() if p.is_file()}
    remote_files = set(
        api.list_repo_files(repo, revision=args.branch, repo_type="model")
    )
    ops: List[Any] = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in sorted(local_files.items())
    ]
    # Clean legacy v0.1.0 files on the lp_0.2.0 branch only (main & lp_0.1.0 stay intact).
    keep_on_branch = set(local_files) | {".gitattributes"}
    for stale in sorted(remote_files - keep_on_branch):
        ops.append(CommitOperationDelete(path_in_repo=stale))

    commit = api.create_commit(
        repo,
        ops,
        revision=args.branch,
        repo_type="model",
        commit_message=f"Strix Halo v0.2.0 benchmark ({(toolchain.get('sha256') or '')[:12]})",
        commit_description=f"DevLab v0.2.0 run {args.url}",
    )
    append_summary(
        f"Published `{repo}@{args.branch}` ({commit.oid[:12]}): "
        f"vs llama.cpp `{record['summary'].get('speedup_geomean')}`x, "
        f"vs v0.1.0 `{record['summary'].get('v02_vs_v01_geomean')}`x"
    )
    return 0


# ---------------------------------------------------------------------------
# Scheduler (15-minute cron / workflow_dispatch)
# ---------------------------------------------------------------------------


def fetch_bench_runs() -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """{(repo, toolchain_sha[:16]): [workflow_run]} for devlab-bench-model-v02.yml."""
    runs: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    page = 1
    while True:
        try:
            payload = gh_api(
                f"actions/workflows/{MODEL_WORKFLOW}/runs?per_page=100&page={page}"
            )
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return runs
            raise
        items = payload.get("workflow_runs") or []
        for run in items:
            title = run.get("display_title") or ""
            match = re.fullmatch(r"bench-v02 (\S+) ([0-9a-f]{16})", title)
            if match:
                runs.setdefault((match.group(1), match.group(2)), []).append(run)
        if len(items) < 100:
            return runs
        page += 1


def classify_failure_from_jobs(jobs: Sequence[Dict[str, Any]]) -> str:
    """Classify a failed run as 'card', 'publish', or 'infra'."""
    by_name = {j.get("name"): j for j in jobs}
    bench = by_name.get("bench") or {}
    if bench.get("conclusion") == "success":
        return "publish"
    failed_steps = {
        s.get("name")
        for s in (bench.get("steps") or [])
        if s.get("conclusion") == "failure"
    }
    return "card" if (failed_steps & CARD_FAILURE_STEPS) else "infra"


def compute_failure_states(
    runs: Dict[Tuple[str, str], List[Dict[str, Any]]],
    now: datetime.datetime,
    jobs_fetcher: Any,
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """Determine (state, reason) per (repo, toolchain_prefix): blocked | wait | retry."""
    out: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for key, run_list in runs.items():
        failed = sorted(
            (r for r in run_list if r.get("conclusion") in FAILED_CONCLUSIONS),
            key=lambda r: r.get("updated_at") or "",
        )
        if not failed:
            continue
        kinds = [classify_failure_from_jobs(jobs_fetcher(r["id"])) for r in failed]
        pub_fails = kinds.count("publish")
        infra_fails = kinds.count("infra")
        if "card" in kinds:
            out[key] = ("blocked", "export or loom-serve failed on this toolchain")
        elif pub_fails > PUBLISH_RETRIES:
            out[key] = ("blocked", f"failed in publish {pub_fails} times")
        elif infra_fails > INFRA_RETRIES:
            out[key] = (
                "blocked",
                f"failed {infra_fails} times (infra retries used up)",
            )
        elif kinds[-1] == "infra":
            retry_after = parse_iso(failed[-1]["updated_at"]) + INFRA_WAIT
            if retry_after > now:
                out[key] = (
                    "wait",
                    f"infra failure {infra_fails}/{INFRA_RETRIES}, "
                    f"retry after {retry_after:%H:%M} UTC",
                )
            else:
                out[key] = (
                    "retry",
                    f"retry {infra_fails}/{INFRA_RETRIES} after infra failure",
                )
        else:
            out[key] = (
                "retry",
                f"retry {pub_fails}/{PUBLISH_RETRIES} after publish failure",
            )
    return out


def is_measured_v02(
    bench_record: Optional[Dict[str, Any]],
    toolchain_sha: str,
    rebench_policy: str,
) -> bool:
    if not isinstance(bench_record, dict):
        return False
    metrics = bench_record.get("metrics") or {}
    if not any((m or {}).get("loom") for m in metrics.values()):
        return False
    if rebench_policy == "toolchain":
        return (bench_record.get("toolchain") or {}).get("sha256") == toolchain_sha
    return True


def find_latest_tools_run(ref: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (run_id, head_sha) of the newest successful devlab-build-tools run."""
    try:
        payload = gh_api(
            f"actions/workflows/{TOOLS_WORKFLOW}/runs?branch={ref}&status=success&per_page=10"
        )
    except urllib.error.HTTPError:
        return None, None
    runs = payload.get("workflow_runs") or []
    if not runs:
        return None, None
    top = runs[0]
    return str(top["id"]), str(top.get("head_sha") or "")


def cmd_schedule(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    tools_run_id = args.tools_run_id
    tools_head_sha = ""
    if not tools_run_id:
        tools_run_id, tools_head_sha = find_latest_tools_run(args.ref)

    toolchain_sha = args.toolchain_sha
    if (
        not toolchain_sha
        and args.toolchain_json
        and Path(args.toolchain_json).is_file()
    ):
        tc = json.loads(Path(args.toolchain_json).read_text(encoding="utf-8"))
        toolchain_sha = str(tc.get("sha256") or "")
    if not toolchain_sha:
        seed = tools_head_sha or args.ref
        toolchain_sha = sha256_bytes(seed.encode("utf-8"))

    cache_path = Path(args.cache) if args.cache else None
    cache: Dict[str, Any] = {}
    if cache_path and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except ValueError:
            cache = {}

    cards: Dict[str, int] = {}
    for rank, tag in enumerate(SET_TAGS):
        for model in api.list_models(author=args.org, filter=tag, limit=5000):
            cards.setdefault(model.id, rank)

    only_filter = None
    if args.only:
        only_filter = {
            f"{args.org}/{item.strip().split('/')[-1]}".lower()
            for item in args.only.split(",")
            if item.strip()
        }
    force_set = {
        f"{args.org}/{item.strip().split('/')[-1]}"
        for item in (args.force or "").replace(" ", "").split(",")
        if item.strip()
    }

    runs = fetch_bench_runs()
    in_flight = {
        k
        for k, rlist in runs.items()
        if any(r.get("status") != "completed" for r in rlist)
    }
    busy_repos = {repo for repo, _ in in_flight}
    waiting = sum(
        1
        for rlist in runs.values()
        for r in rlist
        if r.get("status") in WAITING_STATUSES
    )
    active = sum(
        1 for rlist in runs.values() for r in rlist if r.get("status") != "completed"
    )
    failure_states = compute_failure_states(
        runs,
        datetime.datetime.now(datetime.timezone.utc),
        lambda run_id: gh_api(f"actions/runs/{run_id}/jobs").get("jobs") or [],
    )

    need: List[str] = []
    skipped: List[Tuple[str, str]] = []
    missing_v01_tag = 0
    already_measured = 0

    ordered_repos = [
        (repo, rank)
        for repo, rank in sorted(
            cards.items(),
            key=lambda kv: (kv[0] not in force_set, kv[1], kv[0].lower()),
        )
        if only_filter is None or repo.lower() in only_filter
    ]

    def inspect_repo(
        item: Tuple[str, int],
    ) -> Tuple[
        str, Optional[str], Optional[Dict[str, Any]], Optional[str], Optional[str]
    ]:
        repo, _ = item
        try:
            refs = api.list_repo_refs(repo, repo_type="model")
        except Exception as exc:  # noqa: BLE001
            return (
                repo,
                "skip",
                None,
                None,
                f"ref lookup failed ({type(exc).__name__})",
            )
        tag_map = {t.name: t.target_commit for t in (refs.tags or [])}
        branch_map = {b.name: b.target_commit for b in (refs.branches or [])}
        if args.require_v01_tag and V01_TAG not in tag_map:
            return (repo, "missing_v01_tag", None, None, None)

        branch_sha = branch_map.get(args.branch)
        cached_entry = cache.get(repo) or {}
        bench_record = None
        if branch_sha:
            if cached_entry.get("branch_sha") == branch_sha:
                bench_record = cached_entry.get("bench_v02")
            else:
                try:
                    p = hf_hub_download(repo, "bench_v02.json", revision=args.branch)
                    bench_record = json.loads(Path(p).read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    bench_record = None
        return (repo, "ok", bench_record, branch_sha, None)

    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        inspected = list(pool.map(inspect_repo, ordered_repos))

    for repo, status, bench_record, branch_sha, err in inspected:
        if status == "skip":
            skipped.append((repo, err or "unreadable"))
            continue
        if status == "missing_v01_tag":
            missing_v01_tag += 1
            continue
        if branch_sha:
            cache[repo] = {"branch_sha": branch_sha, "bench_v02": bench_record}

        if is_measured_v02(bench_record, toolchain_sha, args.rebench_policy):
            already_measured += 1
            continue

        state, why = failure_states.get((repo, toolchain_sha[:16]), (None, ""))
        if repo in busy_repos:
            skipped.append((repo, "queued or running"))
        elif state in ("blocked", "wait") and repo not in force_set:
            skipped.append((repo, why))
        else:
            need.append(repo)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(cache, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )

    slots = max(0, min(args.max - waiting, args.limit - active))
    picked = need[:slots]
    lines = [
        f"## DevLab v0.2.0 scheduler (`{args.branch}`)",
        "",
        f"- Cards in sets: {len(cards)} (measured: {already_measured}, "
        f"waiting for `{V01_TAG}` tag: {missing_v01_tag})",
        f"- Toolchain: `{toolchain_sha[:16]}` (tools run: `{tools_run_id or 'local-build'}`)",
        f"- Runner budget: waiting `{waiting}/{args.max}`, active `{active}/{args.limit}`, "
        f"dispatching `{len(picked)}` of `{len(need)}` ready"
        + (" (dry run)" if args.dry_run else ""),
    ]
    if missing_v01_tag and not picked and not already_measured:
        lines.append(
            f"- **Action needed:** Run `draft-freeze-v01.yml` first to tag existing "
            f"`{args.org}` repos with `{V01_TAG}` before benchmarking v0.2.0."
        )

    for repo in picked:
        set_name = SET_TAGS[cards[repo]]
        inputs = {
            "repo": repo,
            "branch": args.branch,
            "toolchain_sha": toolchain_sha[:16],
            "tools_run_id": tools_run_id or "",
            "platform": args.platform,
            "context_capacity": str(args.context_capacity),
            "prefill_capacity": str(args.prefill_capacity),
            "llamacpp": args.llamacpp,
            "set": set_name,
        }
        lines.append(
            f"- dispatch `{repo}` ({set_name}, toolchain `{toolchain_sha[:12]}`)"
        )
        if not args.dry_run:
            gh_api(
                f"actions/workflows/{MODEL_WORKFLOW}/dispatches",
                method="POST",
                body={"ref": args.ref, "inputs": inputs},
            )
    for repo, why in skipped[:40]:
        lines.append(f"- skipped `{repo}`: {why}")

    append_summary("\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tc = sub.add_parser("toolchain")
    p_tc.add_argument("--bin-dir", required=True)
    p_tc.add_argument("--repo-root", default=".")
    p_tc.add_argument("--commit")
    p_tc.add_argument("-o", "--output", required=True)

    p_sched = sub.add_parser("schedule")
    p_sched.add_argument("--org", default=ORG)
    p_sched.add_argument("--branch", default=V02_BRANCH)
    p_sched.add_argument("--max", type=int, default=10)
    p_sched.add_argument("--limit", type=int, default=20)
    p_sched.add_argument("--ref", default="main")
    p_sched.add_argument("--cache")
    p_sched.add_argument("--tools-run-id", default="")
    p_sched.add_argument("--toolchain-sha", default="")
    p_sched.add_argument("--toolchain-json", default="")
    p_sched.add_argument("--platform", default=DEFAULT_PLATFORM)
    p_sched.add_argument("--context-capacity", type=int, default=DEFAULT_CONTEXT)
    p_sched.add_argument("--prefill-capacity", type=int, default=DEFAULT_PREFILL)
    p_sched.add_argument("--llamacpp", default=DEFAULT_LLAMACPP_BUILD)
    p_sched.add_argument(
        "--rebench-policy",
        choices=("missing", "toolchain"),
        default="missing",
    )
    p_sched.add_argument(
        "--require-v01-tag",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_sched.add_argument("--only", default="")
    p_sched.add_argument("--force", default="")
    p_sched.add_argument("--dry-run", action="store_true")

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--repo", required=True)
    p_prep.add_argument("--work", required=True)
    p_prep.add_argument("--bin-dir", default="")
    p_prep.add_argument("--v01-revision", default=V01_TAG)
    p_prep.add_argument("--checkpoint-repo", default="")
    p_prep.add_argument("--checkpoint-revision", default="main")
    p_prep.add_argument("--gguf-file", default="")
    p_prep.add_argument("--tokenizer-repo", default="")
    p_prep.add_argument("--platform", default=DEFAULT_PLATFORM)
    p_prep.add_argument("--format", choices=("bc", "loom"), default="bc")
    p_prep.add_argument("--context-capacity", type=int, default=DEFAULT_CONTEXT)
    p_prep.add_argument("--prefill-capacity", type=int, default=DEFAULT_PREFILL)
    p_prep.add_argument("--fast", type=int, choices=(0, 1), default=None)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--work", required=True)
    p_exp.add_argument("--bin-dir", required=True)
    p_exp.add_argument("--toolchain", default="")
    p_exp.add_argument("--timeout", type=int, default=900)

    p_loom = sub.add_parser("bench-loom")
    p_loom.add_argument("--work", required=True)
    p_loom.add_argument("--bin-dir", required=True)
    p_loom.add_argument("--device", default="amdgpu")
    p_loom.add_argument("--pool-backing", choices=("fixed", "elastic"), default="fixed")
    p_loom.add_argument("--memory-bytes", type=int, default=DEFAULT_MEMORY_BYTES)
    p_loom.add_argument("--repeats", type=int, default=0)
    p_loom.add_argument("--startup-timeout", type=float, default=600.0)

    p_llama = sub.add_parser("bench-llama")
    p_llama.add_argument("--work", required=True)
    p_llama.add_argument("--llamacpp", default=DEFAULT_LLAMACPP_BUILD)
    p_llama.add_argument("--llamacpp-cache", required=True)
    p_llama.add_argument("--llama-server", default="")
    p_llama.add_argument("--repeats", type=int, default=0)
    p_llama.add_argument("--startup-timeout", type=float, default=300.0)

    p_pub = sub.add_parser("publish")
    p_pub.add_argument("--out", required=True)
    p_pub.add_argument("--branch", default=V02_BRANCH)
    p_pub.add_argument("--run", required=True)
    p_pub.add_argument("--url", required=True)
    p_pub.add_argument("--no-upload", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "toolchain": cmd_toolchain,
        "schedule": cmd_schedule,
        "prepare": cmd_prepare,
        "export": cmd_export,
        "bench-loom": cmd_bench_loom,
        "bench-llama": cmd_bench_llama,
        "publish": cmd_publish,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
