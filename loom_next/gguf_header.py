#!/usr/bin/env python3
"""GGUF header dumps and header-only stub files (stdlib only).

The programs a build generates depend on a GGUF's metadata, tensor infos and file size, and on the data of a few tiny tensors
(rope_freqs.weight, Phi-3's rope_factors_long/short.weight), never on the weights. A dump keeps exactly that:

    {"version", "alignment", "size", "header_sha256", "kv": [{"key", "type", "raw" | "blob"}],
     "tensors": [[name, dims, type, offset]], "data": {name: {"offset", "b64"}}}

`raw` is the KV value's bytes (base64); values over BLOB_MIN bytes (vocab arrays, merges, chat templates) go to a shared
content-addressed store <blobs>/<sha>.xz so the models of one vocabulary share one copy: corpus/blobs/ for the corpus's
dumps, CACHE (~/.cache/loom-next/blobs, or $LOOM_NEXT_CACHE/blobs) for the headers port and triage read.  write_stub() rebuilds a sparse
file whose first data_start bytes are the original header byte for byte (checked against header_sha256), zeros elsewhere,
the original size, and the saved tensor data.

usage: python -m loom_next.gguf_header dump SOURCE OUT.json.gz [--blobs DIR]     SOURCE: file path, or URL (HTTP range reads)
       python -m loom_next.gguf_header stub DUMP.json.gz OUT.gguf [--blobs DIR]
"""
import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
import lzma
import os
import struct
import threading
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BLOBS = os.path.abspath(os.path.join(HERE, "..", "corpus", "blobs"))
CACHE = os.path.join(os.environ.get("LOOM_NEXT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "loom-next"), "blobs")
BLOB_MIN = 4096
# tensors whose data the generators read (inspect_gguf.py, draft/gen_assist.py)
KEEP_DATA = ("rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight")
F32 = 0   # the only type a KEEP_DATA tensor has today


def _gguf_file():
    """generator/gguf_file.py, the one GGUF parser, as the module the generator's scripts import (sys.modules["gguf_file"])."""
    m = sys.modules.get("gguf_file")
    if m is None:
        spec = importlib.util.spec_from_file_location("gguf_file", os.path.join(HERE, "generator", "gguf_file.py"))
        m = sys.modules["gguf_file"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    return m


gguf_file = _gguf_file()
fetcher = gguf_file.fetcher
_PARSED = {}   # header_sha256 -> the GGUF dump() parsed it from, for parsed()


def blob_put(data, blobs):
    sha = hashlib.sha256(data).hexdigest()[:24]
    p = os.path.join(blobs, sha + ".xz")
    if not os.path.exists(p):
        os.makedirs(blobs, exist_ok=True)
        tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as fo:
            fo.write(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
        os.replace(tmp, p)
    return sha


def blob_get(sha, blobs):
    with open(os.path.join(blobs, sha + ".xz"), "rb") as fh:
        return lzma.decompress(fh.read())


def dump(source, blobs=BLOBS):
    g = gguf_file.read(source)
    kvs = []
    for f in g.kv.values():
        raw = g.header[f.start:f.end]
        e = {"key": f.key, "type": int(f.types[0])}
        if len(raw) > BLOB_MIN:
            e["blob"] = blob_put(raw, blobs)
        else:
            e["raw"] = base64.b64encode(raw).decode()
        kvs.append(e)
    tensors = [[t.name, list(t.shape), int(t.tensor_type), t.offset] for t in g.tensors]
    header_sha = hashlib.sha256(g.header).hexdigest()
    _PARSED[header_sha] = g
    data = {}
    for t in g.tensors:
        if t.name in KEEP_DATA:
            assert t.tensor_type == F32, f"{t.name}: type {t.tensor_type}"
            data[t.name] = {"offset": t.offset, "b64": base64.b64encode(fetcher_range(source, t.data_offset, t.n_bytes)).decode()}
    return {"version": g.version, "alignment": g.alignment, "size": g.size, "data_start": g.data_start, "header_sha256": header_sha,
            "kv": kvs, "tensors": tensors, "data": data}


def parsed(d, blobs=BLOBS):
    """The gguf_file.GGUF of dump d's header: the one dump() parsed when this process made d, else parsed from its bytes."""
    g = _PARSED.get(d["header_sha256"])
    if g is None:
        g = _PARSED[d["header_sha256"]] = gguf_file.parse(header_bytes(d, blobs), size=d["size"])
    return g


def fetcher_range(source, lo, n):
    if os.path.exists(source):
        with open(source, "rb") as fh:
            fh.seek(lo)
            return fh.read(n)
    req = urllib.request.Request(source, headers={"Range": f"bytes={lo}-{lo + n - 1}"})
    return urllib.request.urlopen(req, timeout=600).read()


def header_bytes(d, blobs=BLOBS):
    out = [b"GGUF", struct.pack("<IQQ", d["version"], len(d["tensors"]), len(d["kv"]))]
    for e in d["kv"]:
        k = e["key"].encode()
        raw = blob_get(e["blob"], blobs) if "blob" in e else base64.b64decode(e["raw"])
        out += [struct.pack("<Q", len(k)), k, struct.pack("<I", e["type"]), raw]
    for name, dims, tt, off in d["tensors"]:
        nb = name.encode()
        out += [struct.pack("<Q", len(nb)), nb, struct.pack("<I", len(dims))] + [struct.pack("<Q", x) for x in dims]
        out += [struct.pack("<IQ", tt, off)]
    h = b"".join(out)
    if hashlib.sha256(h).hexdigest() != d["header_sha256"]:
        raise ValueError("header does not match header_sha256")
    return h


def write_stub(d, path, blobs=BLOBS):
    """A sparse file of the GGUF's full size. On Windows the file is flagged sparse first: there a seek+write zero-fills every
    byte before it (tens of GB per model), and so does truncate() when it grows a file, so the size is set by writing the
    last byte."""
    h = header_bytes(d, blobs)
    open(path, "wb").close()
    if os.name == "nt":
        import subprocess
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


def save(d, path):
    with gzip.GzipFile(path, "wb", mtime=0) as fo:
        fo.write(json.dumps(d, separators=(",", ":")).encode())


def load(path):
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "stub"])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--blobs", default=BLOBS)
    a = ap.parse_args()
    if a.cmd == "dump":
        save(dump(a.src, a.blobs), a.out)
    else:
        write_stub(load(a.src), a.out, a.blobs)


if __name__ == "__main__":
    main()
