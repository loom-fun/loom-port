"""Paths and helpers shared by every command: the loom-port-llm kit, GGUF header stubs and Loom IR hashing."""
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.path.join(HERE, "..", "loom-skills")
FLEET = os.path.join(SK, "fleet")
PORT = os.path.join(SK, "skills", "loom-port-llm")
HUB = os.path.join(HERE, "..", "hub")
CORPUS = os.path.join(HERE, "corpus.json")
sys.path.insert(0, FLEET)
sys.path.insert(0, PORT)
import gguf_stub  # noqa: E402
from build_fleet import build_args, normalize  # noqa: E402,F401

BLOBS = gguf_stub.BLOBS   # large header values (tokenizer vocabularies), shared with the fleet's dumps


def sh(cmd, cwd, env=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def build_env():
    return dict(os.environ, LOOM_RDNA4="1", LOOM_KB_ROOT=os.path.abspath(os.path.join(SK, "skills", "loom-kb")))


def manifest():
    return json.load(open(os.path.join(FLEET, "manifest.json")))["models"]


def published():
    """slug -> manifest entry of every model loom-next learns from: a GGUF checkpoint whose package is mirrored in hub/
    (a safetensors source or a package not yet on loom-fun is skipped)."""
    return {s: m for s, m in manifest().items() if os.path.isdir(os.path.join(HUB, s, "program"))
            and not any(f.get("kind") == "safetensors" for f in m["files"].values())}


def kit_dir(example, work):
    """reference/apply_example.sh without bash: the starter + the example's files + its starter.patch + KIT_SOURCE."""
    kit = os.path.join(work, "kit")
    shutil.copytree(os.path.join(PORT, "starter"), kit)
    if example:
        apply_example(example, kit)
    rc, o = sh([sys.executable, os.path.join(kit, "kit_source.py"), "write", kit, "--skills-dir", PORT]
               + (["--example", example.removesuffix("-example")] if example else []), work)
    if rc:
        raise RuntimeError("kit_source: " + o[-300:])
    return kit


def apply_example(example, kit):
    ex = os.path.join(PORT, "reference", example.removesuffix("-example") + "-example")
    for root, _, files in os.walk(ex):
        for f in files:
            if f in ("README.md", "cfg.json", "starter.patch"):
                continue
            src = os.path.join(root, f)
            dst = os.path.join(kit, os.path.relpath(src, ex))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
    patch = os.path.join(ex, "starter.patch")
    if os.path.exists(patch) and os.path.getsize(patch):
        rc, o = sh(["git", "apply", "-p1", "--whitespace=nowarn", patch], kit)
        if rc:   # GNU patch's fuzz, approximated: less context
            rc, o = sh(["git", "apply", "-p1", "-C1", "--recount", "--ignore-whitespace", "--whitespace=nowarn", patch], kit)
        if rc and shutil.which("wsl"):   # GNU patch itself
            w = lambda p: "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")  # noqa: E731
            rc, o = sh(["wsl", "patch", "-p1", "--forward", "--no-backup-if-mismatch", "-s", "-d", w(os.path.abspath(kit)),
                        "-i", w(os.path.abspath(patch))], kit)
        if rc:
            raise RuntimeError("starter.patch: " + o[-300:])


def write_stub(d, path, blobs=None):
    """gguf_stub.write_stub, but NTFS-sparse: a plain seek+write zero-fills every byte before it (tens of GB per model),
    and so does truncate() when it grows a file on Windows, so the size is set by writing the last byte."""
    h = gguf_stub.header_bytes(d, blobs or gguf_stub.BLOBS)
    open(path, "wb").close()
    if os.name == "nt":
        subprocess.run(["fsutil", "sparse", "setflag", path], capture_output=True, check=True)
    with open(path, "r+b") as fo:
        fo.write(h)
        for v in d["data"].values():
            fo.seek(d["data_start"] + v["offset"])
            fo.write(base64.b64decode(v["b64"]))
        if fo.seek(0, 2) < d["size"]:
            fo.seek(d["size"] - 1)
            fo.write(b"\0")
    return path


# Loom IR: a .loom file is a sequence of top-level blocks starting at column 0. A block's L0 hash is its text with
# comments and blank lines stripped: two packages share a kernel exactly when they share its L0 hash.
_START = re.compile(r"^(kernel\.def|func\.def|func\.decl|template\.def|template\.decl|global\.rodata|"
                    r"command\.program|config\.def|config\.decl|target\.decl|amdgpu\.target)\b")
_SYM = re.compile(r"@([A-Za-z_][\w.]*)")
_KINDS = ("kernel.def", "command.program", "func.def", "template.def")


def _blocks(text):
    cur, out = [], []
    for line in text.splitlines():
        if _START.match(line) and cur:
            out.append(cur)
            cur = []
        cur.append(line)
    if cur:
        out.append(cur)
    return [b for b in out if _START.match(b[0])]


def _name(first, kind):
    tgt = re.search(r"target\(@(\w+)\)", first)
    names = [n for n in _SYM.findall(first) if not (tgt and n == tgt.group(1))]
    if kind.startswith("template.def"):
        names = _SYM.findall(first)
    return names[-1] if names else None


def l0set(d):
    """L0 hash -> (block name, lines) of every kernel, function, template and command program under directory d."""
    s = {}
    for root, _, files in os.walk(d):
        for f in files:
            if not f.endswith(".loom") or "parameter" in root:
                continue
            for b in _blocks(normalize(open(os.path.join(root, f), encoding="utf-8").read())):
                kind = _START.match(b[0]).group(1)
                if kind not in _KINDS:
                    continue
                body = [ln for ln in (re.sub(r"//.*$", "", x).rstrip() for x in b) if ln.strip()]
                s[hashlib.sha1("\n".join(body).encode()).hexdigest()[:16]] = (_name(b[0], kind), len(b))
    return s
