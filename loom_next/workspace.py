"""Build workspaces: the generator, run in place on header-only GGUF stubs in a work directory.

  loom_next/generator/          the generator: inspect_gguf.py (GGUF header -> draft cfg.json) and build.py (cfg.json -> package);
                                its code for particular architectures is gated on KIT (generator/kits.py)
  loom_next/catalogs/<arch>/    hand-written catalog packages served instead of generated programs (generator/catalog.py)
  loom_next/choices/            the generator choices build.py resolves per model (scope.json rules, device registry)

The generator writes only into the work directory, so concurrent builds share it.
"""
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(HERE, "generator")
CATALOGS = os.path.join(HERE, "catalogs")
CHOICES = os.path.join(HERE, "choices")


def sh(cmd, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def kit_of(arch, header_sha=None):
    """What the generator does for ARCH: its kit (generator/kits.py), "catalog" (a catalog package matching the GGUF
    header, catalog.json "match"), or None (the base)."""
    cj = os.path.join(CATALOGS, arch or "-", "catalog", "catalog.json")
    if os.path.isfile(cj):
        with open(cj, encoding="utf-8") as f:
            shas = (json.load(f).get("match") or {}).get("header_sha256")
        if not shas or header_sha is None or header_sha in shas:
            return "catalog"
    spec = importlib.util.spec_from_file_location("loom_next_kits", os.path.join(GENERATOR, "kits.py"))
    kits = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kits)
    return kits.of(arch)


def catalog_meta(arch):
    with open(os.path.join(CATALOGS, arch, "catalog", "catalog.json"), encoding="utf-8") as f:
        return json.load(f)


def build_memory_gib():
    """The default preset device's build budget (device.json build_memory_gib): not the build machine's RAM."""
    sys.path.insert(0, CHOICES)
    import registry
    return next(d["build_memory_gib"] for d in registry.devices().values() if d.get("build_memory_gib"))


def env():
    """The build environment: programs for both GPU targets (gfx11 and the gfx12 twins), the choices of loom_next/choices,
    and the default device's memory budget for `--memory-gib auto`."""
    return dict(os.environ, LOOM_RDNA4="1", LOOM_CHOICES=CHOICES, LOOM_MEMORY_CAP_GIB=str(build_memory_gib()))


def inspect(work, gguf_name):
    """inspect_gguf.py on WORK/GGUF_NAME -> (draft config or None, its WARNING / chat FAIL lines, or its last line on failure)."""
    rc, o = sh([sys.executable, os.path.join(GENERATOR, "inspect_gguf.py"), gguf_name, "fresh.json"], work)
    if rc:
        return None, o.strip().splitlines()[-1:]
    with open(os.path.join(work, "fresh.json"), encoding="utf-8") as f:
        return json.load(f), [ln for ln in o.splitlines() if ln.startswith(("WARNING", "chat FAIL"))]


def vision(work, cfg, repo, mmproj_name):
    """vision/add_vision.py on the projector stub WORK/MMPROJ_NAME: CFG with its "vision" block from the projector's header
    (family, image markers, M-RoPE, DeepStack), or unchanged and the reason it stays text-only. -> (cfg, note)."""
    path = os.path.join(work, "vision_cfg.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    rc, o = sh([sys.executable, os.path.join(GENERATOR, "vision", "add_vision.py"), path, repo, mmproj_name], work)
    res = next((json.loads(ln[len("VISION_RESULT "):]) for ln in o.splitlines() if ln.startswith("VISION_RESULT ")), None)
    if rc or not res or not res.get("vision"):
        return cfg, (res or {}).get("reason") or o.strip()[-200:]
    with open(path, encoding="utf-8") as f:
        return json.load(f), f"{res['family']}, encoder {res['encoder']}"


def build(work, cfg, args):
    """build.py on CFG (written to WORK/cfg.json) -> WORK/pkg. -> (exit code, output)."""
    with open(os.path.join(work, "cfg.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    return sh([sys.executable, os.path.join(GENERATOR, "build.py"), "cfg.json", "pkg"] + args, work, env())
