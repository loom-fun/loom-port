"""The regression gates of the generator: every change keeps them where they are.

  evaluate --use all   the 70 validated GGUF packages (52 published, 18 loom-next ports) rebuilt with every validated
                       input: kernels and presets identical, 70/70
  evaluate             the same models built exactly as `port` builds them: 54/70 identical, 21 stops, nothing unexplained

The 300 loom-draft models (tests/models300.json) are a longer gate: `python -m loom_next regress run` before and after a
change, then `regress compare`.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def evaluate(tmp_path, use):
    out = tmp_path / ("eval_" + (use or "port"))
    subprocess.run([sys.executable, "-m", "loom_next", "evaluate", "--use", use, "--out", str(out)], cwd=ROOT, check=True)
    return json.load(open(out / "evaluate.json"))


def test_evaluate_all(tmp_path):
    r = evaluate(tmp_path, "all")
    assert len(r) == 70
    assert sorted(s for s, v in r.items() if not v.get("identical")) == []
    assert sorted(s for s, v in r.items() if v.get("presets")) == []


def test_evaluate_as_port(tmp_path):
    r = evaluate(tmp_path, "")
    assert sum(bool(v.get("identical")) for v in r.values()) == 54
    assert sum(bool(v["stops"]) for v in r.values()) == 21
    unexplained = [s for s, v in r.items() if not v.get("identical") and not v["stops"] and not v.get("inputs")]
    assert unexplained == []

