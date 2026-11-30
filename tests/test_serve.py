"""serve.py: llama-server style arguments, and the friendly messages of a port that stops."""
import pytest

from loom_next import serve


def test_parse_llama_server_flags():
    a, spec, ignored, extra = serve.parse(["-hf", "org/repo-GGUF:Q4_K_M", "-c", "4096", "-ngl", "99", "--jinja",
                                           "--port", "9000", "--", "--workers=4"])
    assert spec == "org/repo-GGUF:Q4_K_M"
    assert (a.port, a.host) == (9000, "127.0.0.1")
    assert ignored == ["-c 4096", "-ngl 99", "--jinja"]
    assert extra == ["--workers=4"]


def test_parse_needs_one_model():
    with pytest.raises(SystemExit):
        serve.parse([])
    with pytest.raises(SystemExit):
        serve.parse(["org/a", "-hf", "org/b"])


def test_spec():
    assert serve.parse_spec("org/repo") == ("org/repo", None)
    assert serve.parse_spec("org/repo:Q8_0") == ("org/repo", "Q8_0")
    with pytest.raises(serve.Stop):
        serve.parse_spec("repo")


def test_stop_message():
    lines = ["[2] config from inspect_gguf.py (kit none)", "    stop: port op arch:olmoe",
             "    stop: generator warning: arch 'olmoe' is unknown to the generator: rope_type 'neox' is a guess (neox pairs"]
    msg = serve.stop_message("org/repo", "Q4_K_M", lines, "    -> needs an LLM, stopping")
    assert "the olmoe architecture: no model of it was validated on hardware" in msg
    assert "arch 'olmoe' is unknown to the generator: rope_type 'neox' is a guess\n" in msg
    assert "llama-server -hf org/repo:Q4_K_M" in msg
    assert "no Q9 GGUF" in serve.stop_message("org/repo", "Q9", [], "org/repo: no Q9 GGUF")
