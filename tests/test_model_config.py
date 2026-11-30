"""generator/model_config.py: every published llm_config.json reads as a ModelConfig and serializes back unchanged."""
import glob
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loom_port", "generator"))
import model_config  # noqa: E402

CONFIGS = sorted(glob.glob(os.path.join(ROOT, "hub", "*", "llm_config.json")))
GEOMETRY = {"name": "m", "arch": "llama", "hidden": 64, "layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 16, "vocab": 128}


@pytest.mark.parametrize("path", CONFIGS, ids=[os.path.basename(os.path.dirname(p)) for p in CONFIGS])
def test_published_round_trip(path):
    cfg = json.load(open(path, encoding="utf-8"))
    m = model_config.check(cfg, path)
    assert json.dumps(m.to_dict()) == json.dumps(cfg)
    assert m.hidden == cfg["hidden"]


def test_numbers():
    assert model_config.check(dict(GEOMETRY, rope_theta=1000000)).rope_theta == 1000000   # a JSON integer is a float field's value
    with pytest.raises(model_config.ConfigError, match="hidden"):
        model_config.check(dict(GEOMETRY, hidden=True))


def test_missing_and_chat():
    with pytest.raises(model_config.ConfigError, match="missing: vocab"):
        model_config.check({k: v for k, v in GEOMETRY.items() if k != "vocab"})
    with pytest.raises(model_config.ConfigError, match="chat"):
        model_config.check(dict(GEOMETRY, chat={"bos": 3}))
    m = model_config.check(dict(GEOMETRY, chat={"bos": "<s>", "custom": 1}))
    assert m.chat_block.bos == "<s>" and m.chat_block.extra == {"custom": 1}
