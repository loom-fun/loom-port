"""The regression gates of the generator: every change keeps them where they are.

The gate is the 43 validated GGUF packages loom_next/gate.json doesn't list as covered (of the 70: 52 published, 18
loom-next ports); the 27 it lists reach no generator branch or kernel family the 43 don't. `evaluate --full`, run by
.github/workflows/report.yml, rebuilds all 70 (70/70 with every input; as port builds, 54/70 identical and 21 stops).

  evaluate --use all   the gate rebuilt with every validated input: kernels and presets identical, 43/43
  evaluate             the same models built exactly as `port` builds them: 30/43 identical, 21 stops, nothing unexplained

The 300 loom-draft models (tests/models300.json) are a longer gate: `python -m loom_next regress run` before and after a
change, then `regress compare`.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def evaluate(tmp_path, use):
    out = tmp_path / ("eval_" + (use or "port"))
    subprocess.run([sys.executable, "-m", "loom_next", "evaluate", "--use", use, "--out", str(out)], cwd=ROOT, check=True)
    return json.load(open(out / "evaluate.json"))


def test_gate_list():
    from loom_next import evaluate as ev, support
    models = support.models()
    covered = json.load(open(ev.GATE, encoding="utf-8"))["covered"]
    assert sorted(set(covered) - set(models)) == []
    assert {m["arch"] for m in models.values()} == {models[s]["arch"] for s in ev.gate()}


def test_evaluate_all(tmp_path):
    r = evaluate(tmp_path, "all")
    assert len(r) == 43
    assert sorted(s for s, v in r.items() if not v.get("identical")) == []
    assert sorted(s for s, v in r.items() if v.get("presets")) == []


def test_evaluate_as_port(tmp_path):
    r = evaluate(tmp_path, "")
    assert sum(bool(v.get("identical")) for v in r.values()) == 30
    assert sum(bool(v["stops"]) for v in r.values()) == 21
    unexplained = [s for s, v in r.items() if not v.get("identical") and not v["stops"] and not v.get("inputs")]
    assert unexplained == []
