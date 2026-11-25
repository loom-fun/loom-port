"""Where a package's programs came from: the loom-next commit of the generator and the Loom SDK that built them.

build.py stamps generator_stamp(arch) into llm_config.json["generator"]:
  {"commit": full sha or "unknown", "dirty": bool or null (local changes under loom_next/),
   "kit": the architecture's kit (kits.py), "catalog" for a catalog package (catalog.py), or null,
   "hrx_loom": $LOOM_ROOT/loom-install.json, else {"hrx_loom": version, "fingerprint": first 16 hex of sha256(dist-info RECORD),
               "verified": false}, else "unknown"}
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


def git_commit(path=HERE):
    """(commit, dirty) of the loom-next checkout containing path, or (None, None)."""
    def git(*args):
        return subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, check=True).stdout.strip()
    try:
        top = git("rev-parse", "--show-toplevel")
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", os.path.join(top, "loom_next")))
    except (OSError, subprocess.CalledProcessError):
        return None, None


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


def generator_stamp(kit=None):
    commit, dirty = git_commit()
    return {"commit": commit or "unknown", "dirty": dirty, "kit": kit, "hrx_loom": hrx_loom_identity()}
