"""The serve command `port` ends with, and the origins and lock that let loom-fetch install the package."""
import json
import os
import types

import pytest

from loom_port import serving

QS = {"preset": "chat", "device": "amdgpu://?completion_spin_ns=4294967295", "args": ["--pool_backing=fixed"]}


def test_command_fetches_then_serves_posix():
    model_json = serving.quote(os.path.join("out/m/pkg", "model.json"), windows=False)
    fetch, serve = serving.command("out/m/pkg", "out/m/serve", QS, windows=False).split(" && ")
    assert fetch == f"loom-fetch {model_json} --preset=chat --output=out/m/serve"
    assert serve == "loom-serve --model=out/m/serve '--device=amdgpu://?completion_spin_ns=4294967295' --pool_backing=fixed"


def test_command_windows_runs_in_cmd():
    line = serving.command(r"out\m\pkg", r"out\m\serve", QS, windows=True)
    assert line == (r'cmd /c "loom-fetch out\m\pkg\model.json --preset=chat --output=out\m\serve && '
                    r'loom-serve --model=out\m\serve --device=amdgpu://?completion_spin_ns=4294967295 --pool_backing=fixed"')


def test_command_ready_serves_pkg():
    line = serving.command("w/pkg", "w/serve", QS, ready=True, windows=False)
    assert line.startswith("loom-serve --model=w/pkg --preset=chat ") and "loom-fetch" not in line


@pytest.mark.parametrize("arg,posix,win", [("a b", "'a b'", '"a b"'), ("it's", "'it'\"'\"'s'", "\"it's\""),
                                           (r"C:\x\y.json", r"'C:\x\y.json'", r"C:\x\y.json"),
                                           ("--d=amdgpu://?x=1", "'--d=amdgpu://?x=1'", "--d=amdgpu://?x=1")])
def test_quote(arg, posix, win):
    assert serving.quote(arg, windows=False) == posix and serving.quote(arg, windows=True) == win


def test_device_default_and_alias():
    assert serving.device()[0] == "strix-halo"
    assert serving.device("gfx1201")[0] == "radeon-r9700"
    with pytest.raises(SystemExit, match="unknown GPU"):
        serving.device("gfx9999")


def test_pin(tmp_path, monkeypatch):
    card = {"variants": {"gguf": {"services": {"chat": {"parameters": {
        "model": {"files": [{"path": "parameter/m-Q4_K_M.gguf", "format": "gguf"}]},
        "draft": {"files": [{"path": "parameter/d.gguf", "format": "gguf"}]},
        "vision": {"files": [{"path": "parameter/mmproj-F16.gguf", "format": "gguf"}]}}}}}}}
    (tmp_path / "model.json").write_text(json.dumps(card))
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    sizes = {"q/m-Q4_K_M.gguf": 10, "mmproj-F16.gguf": 3, "d.gguf": 5}

    class Api:
        def get_paths_info(self, repo, paths, revision):
            assert revision == {"org/m-GGUF": "c1", "other/d-GGUF": "c2"}[repo]
            return [types.SimpleNamespace(path=p, size=sizes[p], lfs=types.SimpleNamespace(sha256="s" + p)) for p in paths]
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    where = {"m-Q4_K_M.gguf": ("org/m-GGUF", "q/m-Q4_K_M.gguf"), "mmproj-F16.gguf": ("org/m-GGUF", "mmproj-F16.gguf"),
             "d.gguf": ("other/d-GGUF", "d.gguf")}
    got = serving.pin(str(tmp_path), where, {"org/m-GGUF": "c1", "other/d-GGUF": "c2"}, "org/m-GGUF")
    assert got == {"m-Q4_K_M.gguf": 10, "d.gguf": 5, "mmproj-F16.gguf": 3}
    out = json.loads((tmp_path / "model.json").read_text())
    params = out["variants"]["gguf"]["services"]["chat"]["parameters"]
    assert params["model"]["files"][0]["origin"] == "@checkpoint/q/m-Q4_K_M.gguf"
    assert params["draft"]["files"][0]["origin"] == "@drafter/d.gguf"
    assert params["vision"]["files"][0]["origin"] == "@checkpoint/mmproj-F16.gguf"
    assert out["origins"] == {"checkpoint": {"kind": "hf", "repository": "org/m-GGUF", "revision": "c1"},
                              "drafter": {"kind": "hf", "repository": "other/d-GGUF", "revision": "c2"}}
    lock = json.loads((tmp_path / "model.json.lock").read_text())
    assert lock["origins"]["drafter"]["resolved"] == {"revision": "c2"}
    assert [f["origin"] for f in lock["files"]] == ["@checkpoint/q/m-Q4_K_M.gguf", "@drafter/d.gguf",
                                                     "@checkpoint/mmproj-F16.gguf", "tokenizer.json"]
    assert lock["files"][0] == {"origin": "@checkpoint/q/m-Q4_K_M.gguf", "size": 10, "sha256": "sq/m-Q4_K_M.gguf"}
