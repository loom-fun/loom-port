"""The regression gates of the generator: every change keeps them where they are.

  evaluate --use all   the 52 published GGUF packages rebuilt with every published input: kernels and presets identical, 52/52
  evaluate             the same models built exactly as `port` builds them: 43/52 identical, 9 stops, nothing unexplained
  regress quark        the published safetensors package (Quark MXFP4, its choices) rebuilt from the checkpoint's headers

The 300 loom-draft models (tests/models300.json) are a longer gate: `python -m loom_next regress run` before and after a
change, then `regress compare`.
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def evaluate(tmp_path, use):
    out = tmp_path / ("eval_" + (use or "port"))
    subprocess.run([sys.executable, "-m", "loom_next", "evaluate", "--use", use, "--out", str(out)], cwd=ROOT, check=True)
    return json.load(open(out / "evaluate.json"))


def test_evaluate_all(tmp_path):
    r = evaluate(tmp_path, "all")
    assert len(r) == 52
    assert sorted(s for s, v in r.items() if not v.get("identical")) == []
    assert sorted(s for s, v in r.items() if v.get("presets")) == []


def test_evaluate_as_port(tmp_path):
    r = evaluate(tmp_path, "")
    assert sum(bool(v.get("identical")) for v in r.values()) == 43
    assert sum(bool(v["stops"]) for v in r.values()) == 9
    unexplained = [s for s, v in r.items() if not v.get("identical") and not v["stops"] and not v.get("inputs")]
    assert unexplained == []


@pytest.mark.network
def test_quark(tmp_path):
    subprocess.run([sys.executable, "-m", "loom_next", "regress", "quark", "--out", str(tmp_path / "quark")], cwd=ROOT, check=True)
