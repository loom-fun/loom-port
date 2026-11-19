"""Build workspaces: the generator, copied into WORK/kit with an overlay on top, run on header-only GGUF stubs.

  loom_next/generator/          the generator: inspect_gguf.py (GGUF header -> draft cfg.json) and build.py (cfg.json -> package)
  loom_next/overlays/<name>/    what an architecture adds: files copied over the generator, and generator.patch applied to it
  loom_next/choices/            the generator choices build.py resolves per model (scope.json rules, device registry)

The generator runs in a copy because an overlay edits it. Every model of an architecture in OVERLAY_OF uses that overlay.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(HERE, "generator")
OVERLAYS = os.path.join(HERE, "overlays")
CHOICES = os.path.join(HERE, "choices")
_NOT_COPIED = ("README.md", "generator.patch")
OVERLAY_OF = {"flint": "flint", "gemma4": "gemma4", "muse-glimmer": "glimmer", "gpt-oss": "gpt-oss", "lfm2moe": "lfm2moe",
              "lfm2": "lfm2moe", "lfm3": "lfm2moe", "qwen4exp": "qwen4exp"}


def sh(cmd, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def env():
    """The build environment: programs for both GPU targets (gfx11 and the gfx12 twins), the choices of loom_next/choices."""
    return dict(os.environ, LOOM_RDNA4="1", LOOM_CHOICES=CHOICES)


def _provenance():
    spec = importlib.util.spec_from_file_location("loom_next_provenance", os.path.join(GENERATOR, "provenance.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make(work, overlay=None):
    """WORK/kit: the generator + the overlay's files + its generator.patch, and the PROVENANCE.json build.py stamps."""
    kit = os.path.join(work, "kit")
    shutil.copytree(GENERATOR, kit, ignore=shutil.ignore_patterns("__pycache__"))
    if overlay:
        src = os.path.join(OVERLAYS, overlay)
        for root, _, files in os.walk(src):
            for f in files:
                if f in _NOT_COPIED:
                    continue
                dst = os.path.join(kit, os.path.relpath(os.path.join(root, f), src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(os.path.join(root, f), dst)
        patch = os.path.join(src, "generator.patch")
        if os.path.exists(patch):
            # outside any repository (a work dir inside this checkout would make git apply resolve paths from its top),
            # and with LF endings whatever core.autocrlf says
            rc, o = sh(["git", "-c", "core.autocrlf=false", "apply", "-p1", "--whitespace=nowarn", patch], kit,
                       dict(os.environ, GIT_CEILING_DIRECTORIES=os.path.dirname(kit)))
            if rc:
                raise RuntimeError(f"{overlay}/generator.patch: " + o[-300:])
    _provenance().write(kit, overlay, CHOICES)
    return kit


def inspect(kit, work, gguf_name):
    """inspect_gguf.py on WORK/GGUF_NAME -> (draft config or None, its WARNING / chat FAIL lines, or its last line on failure)."""
    rc, o = sh([sys.executable, os.path.join(kit, "inspect_gguf.py"), gguf_name, "fresh.json"], work)
    if rc:
        return None, o.strip().splitlines()[-1:]
    with open(os.path.join(work, "fresh.json"), encoding="utf-8") as f:
        return json.load(f), [ln for ln in o.splitlines() if ln.startswith(("WARNING", "chat FAIL"))]


def build(kit, work, cfg, args):
    """build.py on CFG (written to WORK/cfg.json) -> WORK/pkg. -> (exit code, output)."""
    with open(os.path.join(work, "cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    return sh([sys.executable, os.path.join(kit, "build.py"), "cfg.json", "pkg"] + args, work, env())
