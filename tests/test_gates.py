"""The regression gates of the generator: every change keeps them where they are.

  evaluate --use all   the 44 validated GGUF packages (25 published, 19 loom-next ports) rebuilt with every validated
                       input: kernels and presets identical, 44/44
  evaluate             the same models built exactly as `port` builds them: 32/44 identical, 30 stops, nothing unexplained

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
    assert len(r) == 44
    assert sorted(s for s, v in r.items() if not v.get("identical")) == []
    assert sorted(s for s, v in r.items() if v.get("presets")) == []


def test_evaluate_as_port(tmp_path):
    r = evaluate(tmp_path, "")
    assert sum(bool(v.get("identical")) for v in r.values()) == 32
    assert sum(bool(v["stops"]) for v in r.values()) == 30
    unexplained = [s for s, v in r.items() if not v.get("identical") and not v["stops"] and not v.get("inputs")]
    assert unexplained == []


def test_post_norm_eps_configs():
    """Sandwich post-norms match llama.cpp's rms_eps on Gemma 3 (and other arches), while Muse-Glimmer keeps 1e-8."""
    hdr = os.path.join(ROOT, "corpus", "headers")
    for slug in ("ggml-org-gemma-3-1b-it-GGUF-loom", "ggml-org-gemma-3-4b-it-GGUF-loom"):
        cfg = json.load(open(os.path.join(hdr, slug, "llm_config.json")))
        assert cfg["post_norms"] is True
        assert cfg["post_norm_eps"] == cfg["rms_eps"]
    g4b = json.load(open(os.path.join(hdr, "ggml-org-gemma-3-4b-it-GGUF-loom", "llm_config.json")))
    assert g4b["rope_freq_factors"] == [8.0] * (g4b["head_dim"] // 2)
    assert g4b["rope_theta_swa"] == 10000.0
    glimmer = json.load(open(os.path.join(hdr, "ggml-org-Muse-Glimmer-30B-loom", "llm_config.json")))
    assert glimmer["post_norms"] is True
    assert glimmer["post_norm_eps"] == 1e-8

