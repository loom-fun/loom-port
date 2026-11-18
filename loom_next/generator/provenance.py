"""Where a package's programs came from: the loom-next commit of the generator and the Loom SDK that built them.

build.py stamps generator_stamp() into llm_config.json["generator"]:
  {"commit": full sha or "unknown", "dirty": bool or null, "overlay": NAME or null, "modified": bool,
   "hrx_loom": $LOOM_ROOT/loom-install.json, else {"hrx_loom": version, "fingerprint": first 16 hex of sha256(dist-info RECORD),
               "verified": false}, else "unknown"}

A build workspace (loom_next/workspace.py) is a copy of this directory plus an overlay; write() records in its PROVENANCE.json
the loom-next commit, whether the checkout had local changes under loom_next/, the overlay, where the choices live, and a hash
of the workspace's files, so a build can tell whether the workspace was edited since. Run in place, the commit comes from git.
Standard library only.
"""
import glob
import hashlib
import json
import os
import subprocess

# The SDK the generated programs need, written to llm_config.json "sdk". 0.2.0 is on PyPI: the wheel is pinned by sha256 and
# the commit is the v0.2.0 tag of ROCm/hrx-system.
SDK_PIN = {"hrx_loom": "0.2.0", "source": "pypi",
           "wheel_sha256": "5148f9e3a264af400ec4bae38bd7b06bf551d28cc33b7a61d67f7bcefa590438",
           "hrx_system_sha": "0cd370f2baaa0cfef47cc23007f1a109906f8a52"}

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = "PROVENANCE.json"


def files_sha256(kit):
    """sha256 over the workspace's files (relative path and content), without PROVENANCE.json and Python caches."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(kit):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f == FILE or f.endswith(".pyc"):
                continue
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, kit).replace(os.sep, "/").encode() + b"\0")
            with open(p, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def git_commit(path=HERE):
    """(commit, dirty) of the loom-next checkout containing path, or (None, None)."""
    def git(*args):
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        top = git("rev-parse", "--show-toplevel")
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", os.path.join(top, "loom_next")))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def write(kit, overlay, choices_root):
    commit, dirty = git_commit()
    rec = {"commit": commit or "unknown", "dirty": dirty, "overlay": overlay, "files_sha256": files_sha256(kit),
           "choices_root": choices_root}
    with open(os.path.join(kit, FILE), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def read(kit=HERE):
    try:
        with open(os.path.join(kit, FILE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def hrx_loom_identity():
    root = os.environ.get("LOOM_ROOT")
    venv = os.environ.get("VENV") or (os.path.join(root, ".venv") if root else None)
    if root and os.path.isfile(os.path.join(root, "loom-install.json")):
        with open(os.path.join(root, "loom-install.json"), encoding="utf-8") as f:
            return json.load(f)
    if venv:
        found = sorted(glob.glob(os.path.join(venv, "lib", "python*", "site-packages", "hrx_loom-*.dist-info"))
                       + glob.glob(os.path.join(venv, "Lib", "site-packages", "hrx_loom-*.dist-info")))
        if found:
            with open(os.path.join(found[0], "RECORD"), "rb") as f:
                fp = hashlib.sha256(f.read()).hexdigest()[:16]
            return {"hrx_loom": os.path.basename(found[0])[len("hrx_loom-"):-len(".dist-info")], "fingerprint": fp,
                    "verified": False}
    return "unknown"


def generator_stamp(kit=HERE):
    rec = read(kit)
    if rec:
        stamp = {"commit": rec.get("commit") or "unknown", "dirty": rec.get("dirty"), "overlay": rec.get("overlay"),
                 "modified": files_sha256(kit) != rec.get("files_sha256")}
    else:
        commit, dirty = git_commit(kit)
        stamp = {"commit": commit or "unknown", "dirty": dirty, "overlay": None, "modified": False}
    stamp["hrx_loom"] = hrx_loom_identity()
    return stamp
