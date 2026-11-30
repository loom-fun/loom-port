"""The CLI: `loom-port ORG/REPO` is `loom-port port ORG/REPO`, and the other commands are unchanged."""
import pytest

from loom_port import cli


@pytest.fixture
def ran(monkeypatch):
    calls = []
    import loom_port.port
    import loom_port.triage
    monkeypatch.setattr(loom_port.port, "port", lambda a: calls.append(("port", a)))
    monkeypatch.setattr(loom_port.triage, "triage", lambda spec: calls.append(("triage", spec)))
    return calls


@pytest.mark.parametrize("argv", [["org/repo-GGUF", "--quant", "Q8_0"], ["port", "org/repo-GGUF", "--quant", "Q8_0"],
                                  ["--quant", "Q8_0", "org/repo-GGUF"]])
def test_port_is_the_default(ran, argv):
    cli.main(argv)
    (cmd, a), = ran
    assert cmd == "port" and a.repo == "org/repo-GGUF" and a.quant == "Q8_0"


def test_subcommands_still_dispatch(ran):
    cli.main(["triage", "org/a-GGUF", "org/b-GGUF"])
    assert ran == [("triage", "org/a-GGUF"), ("triage", "org/b-GGUF")]


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert "loom-port ORG/REPO" in out and "triage" in out
