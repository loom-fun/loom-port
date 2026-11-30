""".github/scripts/draft_publish.py plan: a target with no verdict keeps its repo, and a plan deleting too much is refused."""
import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("draft_publish", os.path.join(ROOT, ".github", "scripts", "draft_publish.py"))
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)

REFS = {dp.ref_name(slug, m).lower() for slug, m in dp.support.load()["models"].items()}
TARGETS = [m for m in json.load(open(os.path.join(ROOT, "loom_port", "targets.json"), encoding="utf-8"))["models"]
           if dp.draft_name(m["q4_repo"]).lower() not in REFS]


def coverage(tmp_path, rows):
    p = tmp_path / "coverage.json"
    p.write_text(json.dumps({"models": rows}))
    return str(p)


def cov(m, status="ok", ported=True, reason=None, stops=0):
    return {"rank": m["rank"], "model": m["model"], "repo": m["q4_repo"], "status": status, "ported": ported,
            "reason": reason, "stops": stops}


def test_unsettled():
    m = TARGETS[0]
    assert not dp.unsettled(cov(m))
    assert not dp.unsettled(cov(m, "failed", False, "arch", stops=1))
    assert not dp.unsettled(cov(m, "ok", False, "tokenizer"))
    assert dp.unsettled(cov(m, "timeout", False, "other", stops=1))
    assert dp.unsettled(cov(m, "failed", False, "other", stops=0))
    assert dp.unsettled(cov(m, "runner_error", False, "other"))
    assert not dp.unsettled({k: v for k, v in cov(m, "failed", False, "other").items() if k != "stops"})


def test_wanted_holds_a_target_with_no_verdict(tmp_path):
    a, b, c = TARGETS[:3]
    have = {dp.draft_name(m["q4_repo"]).lower() for m in (a, b)}
    rows = [cov(a), cov(b, "failed", False, "other"), cov(c, "failed", False, "other")]
    want = dp.wanted(coverage(tmp_path, rows), have)
    ka, kb, kc = (dp.draft_name(m["q4_repo"]).lower() for m in (a, b, c))
    assert not want[ka]["hold"] and want[kb]["hold"] and kc not in want
    assert dp.T in want[kb]["tags"]


def test_plan_refuses_mass_deletion(tmp_path, monkeypatch):
    names = [dp.draft_name(m["q4_repo"]) for m in TARGETS[:30]]
    monkeypatch.setattr(dp, "live", lambda: {n.lower(): (n, {dp.T}) for n in names})
    monkeypatch.setattr(dp, "DIR", str(tmp_path))
    monkeypatch.setattr(dp, "MANIFEST", str(tmp_path / "manifest.json"))
    args = type("A", (), {})()
    args.coverage = coverage(tmp_path, [cov(m, "failed", False, "arch", stops=1) for m in TARGETS[:30]])
    args.max_delete = 20
    with pytest.raises(SystemExit) as e:
        dp.cmd_plan(args)
    assert e.value.code == 2
    args.coverage = coverage(tmp_path, [cov(m, "timeout", False, "other") for m in TARGETS[:30]])
    dp.cmd_plan(args)
    held = [e for e in json.load(open(dp.MANIFEST)) if e.get("hold")]
    assert len(held) == 30
