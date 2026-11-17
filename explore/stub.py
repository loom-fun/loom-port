"""GGUF header stubs that stay cheap on Windows."""
import base64
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom-skills", "fleet"))
import gguf_stub  # noqa: E402


def write_stub_sparse(d, path, blobs=None):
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
