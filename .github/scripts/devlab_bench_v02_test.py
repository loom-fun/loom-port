# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Unit tests for v0.1.0 freeze/archive and v0.2.0 DevLab benchmark scripts."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_v02_report as rep  # noqa: E402
import devlab_bench_v02 as bench  # noqa: E402
import draft_freeze_v01 as freeze  # noqa: E402


class FakeRef:
    def __init__(self, name: str, target_commit: str) -> None:
        self.name = name
        self.target_commit = target_commit


class FakeRefs:
    def __init__(
        self,
        tags: list[FakeRef] | None = None,
        branches: list[FakeRef] | None = None,
    ) -> None:
        self.tags = tags or []
        self.branches = branches or []


class FakeHfApi:
    def __init__(self, refs_by_repo: dict[str, FakeRefs]) -> None:
        self.refs_by_repo = refs_by_repo
        self.created_tags: list[tuple[str, str, str]] = []
        self.deleted_tags: list[tuple[str, str]] = []

    def list_repo_refs(self, repo_id: str, repo_type: str = "model") -> FakeRefs:
        return self.refs_by_repo.get(repo_id, FakeRefs())

    def create_tag(
        self,
        repo_id: str,
        tag: str,
        revision: str,
        tag_message: str = "",
        repo_type: str = "model",
    ) -> None:
        self.created_tags.append((repo_id, tag, revision))

    def delete_tag(self, repo_id: str, tag: str, repo_type: str = "model") -> None:
        self.deleted_tags.append((repo_id, tag))


class FreezeV01Test(unittest.TestCase):
    def test_tag_one_repo_idempotent_and_safe(self) -> None:
        api = FakeHfApi(
            {
                "loom-draft/a": FakeRefs(),
                "loom-draft/b": FakeRefs(tags=[FakeRef("lp_0.1.0", "sha-b")]),
                "loom-draft/c": FakeRefs(tags=[FakeRef("lp_0.1.0", "old-sha")]),
            }
        )
        r_dry = freeze.tag_one_repo(
            api, "loom-draft/a", "sha-a", "lp_0.1.0", dry_run=True
        )
        self.assertEqual(r_dry["status"], "would_tag")
        self.assertEqual(api.created_tags, [])

        r_new = freeze.tag_one_repo(
            api, "loom-draft/a", "sha-a", "lp_0.1.0", dry_run=False
        )
        self.assertEqual(r_new["status"], "tagged")
        self.assertEqual(api.created_tags, [("loom-draft/a", "lp_0.1.0", "sha-a")])

        r_same = freeze.tag_one_repo(
            api, "loom-draft/b", "sha-b", "lp_0.1.0", dry_run=False
        )
        self.assertEqual(r_same["status"], "already_tagged")

        r_diff = freeze.tag_one_repo(
            api, "loom-draft/c", "new-sha", "lp_0.1.0", dry_run=False
        )
        self.assertEqual(r_diff["status"], "tag_exists_different_sha")
        self.assertEqual(api.deleted_tags, [])

    def test_extract_v01_strix_metrics_prefers_devlab(self) -> None:
        info = {
            "sources": {
                "local-1": {"kind": "local"},
                "devlab-1": {"kind": "devlab"},
            },
            "devices": {
                "strix-halo": {
                    "performance": {
                        "baseline": {"version": "llamacpp-rocm/b1384"},
                        "sessions": [
                            {
                                "source": "local-1",
                                "programs_sha256": "aaa",
                                "metrics": {
                                    "decode": {"loom": 10.0, "baseline": 8.0},
                                    "prefill_1k": {"loom": 100.0, "baseline": 80.0},
                                },
                            },
                            {
                                "source": "devlab-1",
                                "programs_sha256": "bbb",
                                "metrics": {
                                    "decode": {"loom": 12.0, "baseline": 8.0},
                                },
                            },
                        ],
                    }
                }
            },
        }
        metrics, is_devlab, baseline = freeze.extract_v01_strix_metrics(info)
        self.assertTrue(is_devlab)
        self.assertEqual(baseline, "llamacpp-rocm/b1384")
        self.assertEqual(set(metrics.keys()), {"decode"})
        self.assertAlmostEqual(metrics["decode"]["loom"], 12.0)
        self.assertAlmostEqual(metrics["decode"]["speedup"], 1.5)


class DevlabBenchV02Test(unittest.TestCase):
    def test_extract_checkpoint_sorts_splits_and_skips_mmproj(self) -> None:
        model_json = {
            "origins": {
                "checkpoint": {
                    "kind": "hf",
                    "repository": "bartowski/Example-GGUF",
                    "revision": "rev123",
                }
            }
        }
        lock_json = {
            "files": [
                {
                    "origin": "@checkpoint/Example-Q4_K_M-00002-of-00002.gguf",
                    "size": 200,
                    "sha256": "s2",
                },
                {
                    "origin": "@checkpoint/mmproj-Example-f16.gguf",
                    "size": 50,
                    "sha256": "smm",
                },
                {
                    "origin": "@checkpoint/Example-Q4_K_M-00001-of-00002.gguf",
                    "size": 300,
                    "sha256": "s1",
                },
                {"origin": "tokenizer.json", "size": 10, "sha256": "st"},
            ]
        }
        ckpt = bench.extract_checkpoint_from_v01(model_json, lock_json)
        self.assertEqual(ckpt["repository"], "bartowski/Example-GGUF")
        self.assertEqual(ckpt["revision"], "rev123")
        self.assertEqual(
            [f["path"] for f in ckpt["files"]],
            [
                "Example-Q4_K_M-00001-of-00002.gguf",
                "Example-Q4_K_M-00002-of-00002.gguf",
            ],
        )
        self.assertEqual(ckpt["weights_bytes"], 500)

    def test_choose_capacities_clamps_and_aligns_to_64(self) -> None:
        self.assertEqual(bench.choose_capacities(33280, 512, 131072), (33280, 512))
        self.assertEqual(bench.choose_capacities(33280, 512, 4100), (4096, 512))
        self.assertEqual(bench.choose_capacities(33280, 512, 256), (256, 256))
        self.assertEqual(bench.choose_capacities(33280, 512, None), (33280, 512))

    def test_ensure_gguf_alias_appends_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blob = root / "deadbeefblob"
            blob.write_bytes(b"GGUF")
            alias = bench.ensure_gguf_alias(blob, root / "in", "sub/model-Q4_K_M.gguf")
            self.assertEqual(alias.name, "model-Q4_K_M.gguf")
            self.assertTrue(alias.is_symlink())
            self.assertEqual(alias.resolve(), blob.resolve())

    def test_make_portable_model_json_strips_abs_paths(self) -> None:
        doc = {
            "name": "loom-port-llama",
            "definition": {
                "kind": "text",
                "weights": "/tmp/runner/inputs/Llama-Q4_K_M.gguf",
                "tokenizer": "/tmp/runner/inputs/tokenizer.json",
                "sources": ["model.loombc"],
            },
        }
        portable = bench.make_portable_model_json(doc, "sub/Llama-Q4_K_M.gguf")
        self.assertEqual(portable["definition"]["weights"], "Llama-Q4_K_M.gguf")
        self.assertEqual(portable["definition"]["tokenizer"], "tokenizer.json")
        # Original document is not mutated.
        self.assertTrue(doc["definition"]["weights"].startswith("/tmp/"))

    def test_parse_sse_events_computes_prefill_and_decode(self) -> None:
        t0 = 100.0
        lines = [
            (
                100.5,
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n',
            ),
            (
                100.75,
                b'data: {"choices":[{"delta":{"content":" world"}}]}\n',
            ),
            (
                101.0,
                b'data: {"choices":[{"delta":{"content":"!"}}]}\n',
            ),
            (
                101.0,
                b'data: {"choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":3}}\n',
            ),
            (101.0, b"data: [DONE]\n"),
        ]
        res = bench.parse_sse_events(lines, t0)
        self.assertEqual(res["prompt_tokens"], 1000)
        self.assertEqual(res["completion_tokens"], 3)
        self.assertEqual(res["text"], "Hello world!")
        self.assertAlmostEqual(res["prefill_tok_s"], 2000.0)
        self.assertAlmostEqual(res["decode_tok_s"], 4.0)

    def test_failure_classification_and_retry_backoff(self) -> None:
        now = datetime.datetime(2026, 12, 12, 12, 0, tzinfo=datetime.timezone.utc)
        runs = {
            ("loom-draft/a", "0123456789abcdef"): [
                {"id": 1, "conclusion": "failure", "updated_at": "2026-12-12T11:30:00Z"}
            ],
            ("loom-draft/b", "0123456789abcdef"): [
                {"id": 2, "conclusion": "failure", "updated_at": "2026-12-12T11:30:00Z"}
            ],
            ("loom-draft/c", "0123456789abcdef"): [
                {"id": 3, "conclusion": "failure", "updated_at": "2026-12-12T08:00:00Z"}
            ],
            ("loom-draft/d", "0123456789abcdef"): [
                {"id": 4, "conclusion": "failure", "updated_at": "2026-12-12T11:50:00Z"}
            ],
        }
        jobs = {
            1: [
                {
                    "name": "bench",
                    "conclusion": "failure",
                    "steps": [
                        {"name": "export with loom-port", "conclusion": "failure"}
                    ],
                }
            ],
            2: [
                {
                    "name": "bench",
                    "conclusion": "failure",
                    "steps": [{"name": "bench llama.cpp", "conclusion": "failure"}],
                }
            ],
            3: [
                {
                    "name": "bench",
                    "conclusion": "failure",
                    "steps": [{"name": "bench llama.cpp", "conclusion": "failure"}],
                }
            ],
            4: [
                {"name": "bench", "conclusion": "success", "steps": []},
                {"name": "publish", "conclusion": "failure", "steps": []},
            ],
        }
        states = bench.compute_failure_states(runs, now, lambda rid: jobs[rid])
        self.assertEqual(states[("loom-draft/a", "0123456789abcdef")][0], "blocked")
        self.assertEqual(states[("loom-draft/b", "0123456789abcdef")][0], "wait")
        self.assertEqual(states[("loom-draft/c", "0123456789abcdef")][0], "retry")
        self.assertEqual(states[("loom-draft/d", "0123456789abcdef")][0], "retry")

    def test_is_measured_v02_policies(self) -> None:
        rec = {
            "toolchain": {"sha256": "abc"},
            "metrics": {"decode": {"loom": 50.0, "baseline": 40.0}},
        }
        self.assertTrue(bench.is_measured_v02(rec, "xyz", "missing"))
        self.assertFalse(bench.is_measured_v02(rec, "xyz", "toolchain"))
        self.assertTrue(bench.is_measured_v02(rec, "abc", "toolchain"))
        self.assertFalse(bench.is_measured_v02(None, "abc", "missing"))

    def test_build_bench_record_and_report_summary(self) -> None:
        plan = {
            "repo": "loom-draft/demo-loom",
            "v01_revision": "lp_0.1.0",
            "tags": ["loom-target-set"],
            "checkpoint": {
                "repository": "org/demo-GGUF",
                "revision": "abcdef0123456789",
                "files": [{"path": "demo-Q4_K_M.gguf", "size": 1000, "sha256": "aa"}],
                "weights_bytes": 1000,
            },
            "platform": "amdgpu:gfx1151",
            "format": "bc",
            "context_capacity": 8192,
            "prefill_capacity": 512,
        }
        export = {
            "model_name": "loom-port-llama",
            "artifacts_sha256": "1111222233334444",
            "seconds": 2.5,
        }
        loom_perf = {
            "medians": {"decode": 60.0, "prefill_1k": 1000.0},
            "parity": {"text": "GPUs execute matrix multiplication in tiles."},
            "pool_backing": "fixed",
            "memory_bytes": 80_000_000_000,
            "host": {"gpu": "strix-halo"},
            "cases": {},
        }
        llama_perf = {
            "medians": {"decode": 50.0, "prefill_1k": 500.0},
            "parity": {"text": "GPUs execute matrix multiplication in tiles."},
            "baseline_version": "llamacpp-rocm/b1384",
            "cases": {},
        }
        v01_info = {
            "sources": {"s1": {"kind": "devlab"}},
            "devices": {
                "strix-halo": {
                    "performance": {
                        "baseline": {"version": "llamacpp-rocm/b1374"},
                        "sessions": [
                            {
                                "source": "s1",
                                "metrics": {
                                    "decode": {"loom": 48.0, "baseline": 48.0},
                                    "prefill_1k": {"loom": 800.0, "baseline": 500.0},
                                },
                            }
                        ],
                    }
                }
            },
        }
        toolchain = {
            "package_version": "0.2.0.dev0",
            "loom_port_commit": "b31dc5c000000000",
            "hrx_commit": "5fbb30ba847ffadf",
            "sha256": "feedface00000000",
        }
        rec = bench.build_bench_record(
            plan=plan,
            export=export,
            loom_perf=loom_perf,
            llama_perf=llama_perf,
            toolchain=toolchain,
            v01_info=v01_info,
            run_id="99",
            run_url="https://example.invalid/runs/99",
            branch="lp_0.2.0",
        )
        self.assertTrue(rec["parity"]["exact_text_match"])
        self.assertAlmostEqual(rec["metrics"]["decode"]["speedup"], 1.2)
        self.assertAlmostEqual(rec["metrics"]["prefill_1k"]["speedup"], 2.0)
        self.assertAlmostEqual(
            rec["comparison_v01"]["metrics"]["decode"]["v02_vs_v01"], 1.25
        )
        self.assertAlmostEqual(
            rec["comparison_v01"]["metrics"]["prefill_1k"]["v02_vs_v01"], 1.25
        )

        readme = bench.render_readme(rec, ["loom-target-set"])
        self.assertIn("- loom-port-0.2", readme)
        self.assertIn("- loom-target-set", readme)
        self.assertIn("lp_0.1.0", readme)

        v01_metrics, _, _ = freeze.extract_v01_strix_metrics(v01_info)
        summary = rep.summarize_records(
            {"loom-draft/demo-loom": rec},
            {"loom-draft/demo-loom": {"metrics": v01_metrics}},
        )
        self.assertEqual(summary["measured_v02"], 1)
        self.assertEqual(summary["faster_than_llama"], 1)
        self.assertEqual(summary["faster_than_v01"], 1)
        md = rep.render_markdown(summary)
        self.assertIn("loom-draft/demo-loom", md)

    def test_toolchain_manifest_hashes_repo_and_binaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (bin_dir / "loom-port").write_bytes(b"fake-port")
            (bin_dir / "loom-serve").write_bytes(b"fake-serve")
            (bin_dir / "loom-port.assets").write_bytes(b"fake-assets")

            repo = Path(__file__).resolve().parents[2]
            manifest = bench.build_toolchain_manifest(bin_dir, repo, commit="deadbeef")
            self.assertEqual(manifest["loom_port_commit"], "deadbeef")
            self.assertEqual(
                manifest["hrx_commit"], "5fbb30ba847ffadf872e3f2fe527ad4f36f69180"
            )
            self.assertEqual(len(manifest["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
