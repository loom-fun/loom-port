"""What makes a `port` package serve with Loom's own tools: Hugging Face origins for its parameter files in pkg/model.json,
and the model.json.lock loom-fetch requires. loom-fetch then installs the package next to pkg/ with the real weights (from
the Hugging Face cache, downloading the missing ones), and loom-serve serves that installation."""
import hashlib
import json
import ntpath
import os
import posixpath
import re
import shlex
import sys

from . import workspace

INSTALL = "serve"   # loom-fetch's installation, next to pkg/: it refuses to install into the card's own directory


def commit(repo, revision):
    """The commit REVISION (a branch, tag or commit) of REPO is at."""
    from huggingface_hub import HfApi
    return HfApi().model_info(repo, revision=revision).sha


def pin(pkg, where, revs, repo):
    """Every parameter file of PKG/model.json gets its origin (checkpoint: REPO's files; drafter, or the parameter's name:
    another repo's), and PKG/model.json.lock their sizes and sha256 from the LFS metadata, with the tokenizer's.
    where: file name -> (repo, path in it); revs: repo -> commit. -> {parameter file name: size}."""
    from huggingface_hub import HfApi
    api = HfApi()
    card = json.load(open(os.path.join(pkg, "model.json"), encoding="utf-8"))
    origins, wanted = {}, {}
    for variant in card.get("variants", {}).values():
        for service in variant.get("services", {}).values():
            for pname, param in service.get("parameters", {}).items():
                for entry in param.get("files", []):
                    frepo, path = where[os.path.basename(entry["path"])]
                    name = "checkpoint" if frepo == repo else ("drafter" if pname in ("draft", "drafter") else pname)
                    origins[name] = {"kind": "hf", "repository": frepo, "revision": revs[frepo]}
                    entry["origin"] = f"@{name}/{path}"
                    wanted.setdefault(entry["origin"], (frepo, path))
    meta = {}
    for frepo in dict.fromkeys(r for r, _ in wanted.values()):
        for info in api.get_paths_info(frepo, [p for r, p in wanted.values() if r == frepo], revision=revs[frepo]):
            meta[frepo, info.path] = info.size, info.lfs.sha256 if info.lfs else None
    files = [{"origin": o, "size": meta[w][0], "sha256": meta[w][1]} for o, w in wanted.items()]
    card["origins"] = origins
    with open(os.path.join(pkg, "model.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)
        f.write("\n")
    tok = os.path.join(pkg, "tokenizer.json")
    if os.path.exists(tok):
        data = open(tok, "rb").read()
        files.append({"origin": "tokenizer.json", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    lock = {"schema_version": 2, "scope": "assets",
            "origins": {n: {"requested": o, "resolved": {"revision": o["revision"]}} for n, o in origins.items()}, "files": files}
    with open(os.path.join(pkg, "model.json.lock"), "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
        f.write("\n")
    return {os.path.basename(p): meta[r, p][0] for r, p in wanted.values()}


def device(gpu=None):
    """(key, short name) of GPU (a device key or alias of choices/device/), else of the default device (Strix Halo, the
    one packages are sized for)."""
    sys.path.insert(0, workspace.CHOICES)
    import registry
    devs = registry.devices()
    if gpu:
        key = next((k for k, d in devs.items() if gpu.lower() in [k] + [x.lower() for x in d.get("aliases", [])]), None)
        if not key:
            sys.exit(f"--gpu {gpu}: unknown GPU; known: {', '.join(devs)}")
    else:
        key = next(k for k, d in devs.items() if d.get("build_memory_gib"))
    return key, devs[key].get("short") or key


def quote(arg, windows=None):
    """ARG for the shell the user pastes into: a POSIX shell, or on Windows cmd.exe (the line runs in `cmd /c`)."""
    if not (os.name == "nt" if windows is None else windows):
        return shlex.quote(arg)
    return arg if re.fullmatch(r"[\w@+=:,./\\?-]+", arg) else f'"{arg}"'


def command(pkg, inst, qs, ready=False, windows=None):
    """The one line that serves the package PKG with the flags QS (its info.json's quick_start for a GPU): loom-fetch
    installs it into INST (a second run reuses the weights and takes a second), then loom-serve serves it.
    READY: PKG already holds every real parameter file (--weights), so loom-serve reads it directly.
    On Windows the pair runs in `cmd /c "..."`: the same line then works in cmd.exe, Windows PowerShell 5.1 (which has no
    &&) and PowerShell 7."""
    windows = os.name == "nt" if windows is None else windows
    cmds = commands(pkg, inst, qs, ready, windows)
    if len(cmds) == 1:
        return cmds[0]
    fetch, serve = cmds
    return f'cmd /c "{fetch} && {serve}"' if windows else f"{fetch} && {serve}"


def commands(pkg, inst, qs, ready=False, windows=None):
    """command()'s lines one by one: [loom-fetch ..., loom-serve ...], or [loom-serve ...] when READY."""
    windows = os.name == "nt" if windows is None else windows
    pathmod = ntpath if windows else posixpath
    line = lambda *args: " ".join(quote(a, windows) for a in args)
    flags = [f"--device={qs['device']}", *qs["args"]]
    if ready:
        return [line("loom-serve", f"--model={pkg}", f"--preset={qs['preset']}", *flags)]
    return [line("loom-fetch", pathmod.join(pkg, "model.json"), f"--preset={qs['preset']}", f"--output={inst}"),
            line("loom-serve", f"--model={inst}", *flags)]
