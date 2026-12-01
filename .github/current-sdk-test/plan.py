import hashlib
import json
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
pin = json.loads((root / "pinned-source.json").read_text())
repo, rev = pin["repo"], pin["revision"]
base = Path(sys.argv[1])
target = base / repo / "resolve" / rev
with zipfile.ZipFile(root / "source.zip") as z:
    assert set(z.namelist()) == set(pin["files"])
    for name in z.namelist():
        dst = target / name
        assert dst.resolve().is_relative_to(target.resolve())
        data = z.read(name)
        assert hashlib.sha256(data).hexdigest() == pin["files"][name]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
metadata = base / "api/models" / repo / "revision" / rev
metadata.parent.mkdir(parents=True, exist_ok=True)
metadata.write_text(json.dumps({"sha": rev}))

info = json.loads((target / "info.json").read_text())
cfg = json.loads((target / "llm_config.json").read_text())
assert cfg["sdk"]["hrx_loom"] == "0.3.0" and info["card"]["memory_bytes"] == 49000000000
assert set(info["devices"]) == {"strix-halo"}
card = f"{repo}@{rev}"
job = {"name": "current-sdk", "runner": "strix", "card": card, "memory_bytes": info["card"]["memory_bytes"],
       "sdk": "0.3.0", "variants": [{"name": "fun", "card": card, "sdk": "card"},
                                   {"name": "funnd", "card": card, "sdk": "card", "execution": {"draft_depth": 0}}],
       "steps": ["perf:fun:1"] * 3 + ["perf:fun:1:long"] * 3 + ["c4:funnd"] * 2 + ["func:fun", "ktest:fun", "gates:fun:full"]}
document = {"runner": "strix", "card": card, "memory_bytes": info["card"]["memory_bytes"], "kit": None,
            "llamacpp": "b1374", "llama_spec": "matched", "jobs": [job]}
(base / "experiment.json").write_text(json.dumps(document, indent=1))
