"""generator/gguf_file.py reads every GGUF header exactly as gguf.GGUFReader does (the reference, a test-only dependency):
every metadata value and type, every tensor's name, type, shape, size, offset and data view. The files are header-only
stubs (gguf_header.write_stub) of corpus dumps, plus small synthetic files for the edge cases."""
import os
import struct
import sys

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loom_next import gguf_header  # noqa: E402

gguf_file = gguf_header.gguf_file
HEADERS = os.path.join(ROOT, "corpus", "headers")
CASES = {   # corpus dump -> what it covers
    "unsloth-gemma-4-12B-it-loom/gguf/gemma-4-12b-it-Q4_K_M.gguf": "262k vocabulary, rope_freqs.weight",
    "unsloth-gemma-4-12B-it-loom/gguf/gemma4-12B-it-DFlash-Q4_K_M.gguf": "DFlash drafter",
    "bartowski-Ornith-1.5-122B-loom/gguf/Ornith-1.5-122B-Q4_K_M-00001-of-00002.gguf": "split GGUF, first part",
    "bartowski-Ornith-1.5-122B-loom/gguf/Ornith-1.5-122B-Q4_K_M-00002-of-00002.gguf": "split GGUF, second part",
    "ggml-org-Muse-Glimmer-30B-loom/gguf/mmproj-Muse-Glimmer-30B-BF16.gguf": "mmproj",
    "unsloth-Llama-3.2-3B-Instruct-loom/gguf/Llama-3.2-3B-Instruct-Q4_K_M.gguf": "rope_freqs.weight, BPE merges",
}


@pytest.fixture(scope="module", params=sorted(CASES), ids=lambda c: c.split("/")[-1])
def stub(request, tmp_path_factory):
    p = os.path.join(HEADERS, request.param + ".json.gz")
    if not os.path.exists(p):
        pytest.skip(f"no corpus dump {request.param}")
    d = gguf_header.load(p)
    path = str(tmp_path_factory.mktemp("stub") / os.path.basename(p)[:-len(".json.gz")])
    gguf_header.write_stub(d, path)
    return d, path, gguf.GGUFReader(path)


def _replace(f):
    if f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8", "replace")
    return [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]


def test_fields_as_gguf_reader(stub):
    d, path, ref = stub
    got = gguf_file.read(path)
    keys = [k for k in ref.fields if not k.startswith("GGUF.")]
    assert list(got.keys()) == keys
    assert got.version == ref.fields["GGUF.version"].contents()
    for k in keys:
        f = ref.fields[k]
        assert [int(t) for t in got.types(k)] == [int(t) for t in f.types], k
        try:
            want = f.contents()
        except UnicodeDecodeError:
            with pytest.raises(UnicodeDecodeError):
                got.get(k)
        else:
            v = got.get(k)
            assert v == want and type(v) is type(want), k
            if isinstance(v, list) and v:
                assert type(v[0]) is type(want[0]), k
        if gguf.GGUFValueType.STRING in f.types:
            assert got.get(k, errors="replace") == _replace(f), k


def test_tensors_as_gguf_reader(stub):
    d, path, ref = stub
    got = gguf_file.read(path)
    assert got.data_start == ref.data_offset and got.alignment == ref.alignment
    assert [t.name for t in got.tensors] == [t.name for t in ref.tensors]
    for a, b in zip(got.tensors, ref.tensors):
        assert a.tensor_type == b.tensor_type and a.tensor_type.name == b.tensor_type.name, a.name
        assert list(a.shape) == b.shape.tolist() and all(type(x) is int for x in a.shape), a.name
        assert (a.n_elements, a.n_bytes, a.data_offset) == (b.n_elements, b.n_bytes, b.data_offset), a.name
        assert (a.data.dtype, a.data.shape) == (b.data.dtype, b.data.shape), a.name
    for name in d["data"]:   # the tensors whose data a stub keeps
        assert np.array_equal(np.asarray(got.tensor(name).data), np.asarray(ref.tensors[[t.name for t in ref.tensors].index(name)].data))
        assert np.asarray(got.tensor(name).data).any(), name


def test_dump_round_trip(stub, tmp_path):
    """gguf_header.dump of the stub is the corpus dump: same KV spans, tensor infos, data_start and header hash."""
    d, path, _ = stub
    again = gguf_header.dump(path, str(tmp_path))
    assert again == d
    assert gguf_header.parsed(d) is gguf_file.read(path)   # dump() leaves its parse for parsed()


def test_dump_over_http(stub, tmp_path):
    """A URL is read with range requests (a redirect first, as Hugging Face's resolve/ URLs): the same dump, and the
    prefix is fetched once (no re-reads of bytes already read)."""
    import http.server
    import threading
    d, path, _ = stub
    log = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/resolve":
                self.send_response(302); self.send_header("Location", "/cdn"); self.end_headers(); return
            lo, hi = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            size = os.path.getsize(path)
            hi = min(hi, size - 1)
            log.append((lo, hi))
            with open(path, "rb") as fh:
                fh.seek(lo)
                body = fh.read(hi - lo + 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert gguf_header.dump(f"http://127.0.0.1:{srv.server_port}/resolve", str(tmp_path)) == d
    finally:
        srv.shutdown()
    header = [r for r in log if r[0] < d["data_start"]]
    assert all(a[1] < b[0] for a, b in zip(header, header[1:])), log   # each header byte fetched once


def test_parsed_from_dump(stub):
    d, path, _ = stub
    g = gguf_file.parse(gguf_header.header_bytes(d), size=d["size"])
    ref = gguf_file.read(path)
    assert [(t.name, t.shape, t.tensor_type, t.data_offset) for t in g.tensors] == \
           [(t.name, t.shape, t.tensor_type, t.data_offset) for t in ref.tensors]
    assert all(g.get(k, errors="replace") == ref.get(k, errors="replace") for k in ref.keys())


def test_small_prefixes(stub):
    """The parse is the same however the prefix grows (the vocabulary loop re-reads across many boundaries)."""
    d, path, _ = stub
    ref = gguf_file.read(path)
    fetch, size = gguf_file.fetcher(path)
    g = gguf_file.GGUF(path, gguf_file.Cursor(fetch, 64), size)
    assert g.header == ref.header and g.data_start == ref.data_start
    assert all(g.kv[k].value == ref.kv[k].value for k in ref.keys())


def test_read_is_memoized(stub):
    d, path, _ = stub
    assert gguf_file.read(path) is gguf_file.read(path)


def test_vocabulary(stub):
    """port.py's added_tokens / gguf_vocab: tokens decoded "replace", as tokenizer_min.json has them."""
    d, path, ref = stub
    ref = ref.fields
    if "tokenizer.ggml.tokens" not in ref:
        pytest.skip("no vocabulary")
    from loom_next import port
    toks, types = ref["tokenizer.ggml.tokens"], ref["tokenizer.ggml.token_type"]
    want = [{"content": bytes(toks.parts[ti]).decode("utf-8", "replace"), "id": i}
            for i, (ti, yi) in enumerate(zip(toks.data, types.data)) if int(types.parts[yi][0]) in (3, 4)]
    assert port.added_tokens(path) == want
    tokens, merges = port.gguf_vocab(path)
    assert tokens == _replace(toks)
    assert merges == (_replace(ref["tokenizer.ggml.merges"]) if "tokenizer.ggml.merges" in ref else None)


def _gguf(kvs, tensors=(), version=3, data=b""):
    """A GGUF file's bytes: kvs [(key, type, value bytes)], tensors [(name, dims, type, offset)]."""
    s = lambda b: struct.pack("<Q", len(b)) + b
    out = [b"GGUF", struct.pack("<IQQ", version, len(tensors), len(kvs))]
    out += [s(k.encode()) + struct.pack("<I", t) + v for k, t, v in kvs]
    out += [s(n.encode()) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", t, o)
            for n, dims, t, o in tensors]
    h = b"".join(out)
    align = next((struct.unpack_from("<I", v)[0] for k, t, v in kvs if k == "general.alignment"), 32)
    return h + b"\0" * (-len(h) % align) + data


def _write(tmp_path, data, name="x.gguf"):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def _strs(*xs):
    return struct.pack("<IQ", 8, len(xs)) + b"".join(struct.pack("<Q", len(x)) + x for x in xs)


def test_invalid_utf8(tmp_path):
    p = _write(tmp_path, _gguf([("tokenizer.ggml.tokens", 9, _strs(b"ok", b"\xff\xfe", b"\xe2\x82")),
                                ("general.name", 8, struct.pack("<Q", 2) + b"\xc3(")]))
    g, ref = gguf_file.read(p), gguf.GGUFReader(p)
    with pytest.raises(UnicodeDecodeError):
        g.get("tokenizer.ggml.tokens")
    with pytest.raises(UnicodeDecodeError):
        ref.fields["tokenizer.ggml.tokens"].contents()
    assert g.strings("tokenizer.ggml.tokens") == _replace(ref.fields["tokenizer.ggml.tokens"]) == ["ok", "\ufffd\ufffd", "\ufffd"]
    assert g.get("general.name", errors="replace") == "\ufffd("


def test_scalar_and_array_types(tmp_path):
    kvs = [("u8", 0, struct.pack("<B", 7)), ("i8", 1, struct.pack("<b", -7)), ("u16", 2, struct.pack("<H", 700)),
           ("i16", 3, struct.pack("<h", -700)), ("u32", 4, struct.pack("<I", 70000)), ("i32", 5, struct.pack("<i", -70000)),
           ("f32", 6, struct.pack("<f", 0.1)), ("bool", 7, struct.pack("<?", True)), ("u64", 10, struct.pack("<Q", 1 << 40)),
           ("i64", 11, struct.pack("<q", -(1 << 40))), ("f64", 12, struct.pack("<d", 0.1)),
           ("af32", 9, struct.pack("<IQ3f", 6, 3, 0.5, 1e-6, 3.0)), ("abool", 9, struct.pack("<IQ2?", 7, 2, True, False)),
           ("ai32", 9, struct.pack("<IQ", 5, 0)), ("nested", 9, struct.pack("<IQ", 9, 2) + struct.pack("<IQ2i", 5, 2, 1, 2)
                                                    + struct.pack("<IQ1i", 5, 1, 3))]
    p = _write(tmp_path, _gguf(kvs))
    g, ref = gguf_file.read(p), gguf.GGUFReader(p)
    for k, _, _ in kvs:
        assert [int(t) for t in g.types(k)] == [int(t) for t in ref.fields[k].types], k
        if k != "nested":   # GGUFReader.contents() of nested arrays is not a value
            assert g.get(k) == ref.fields[k].contents() and type(g.get(k)) is type(ref.fields[k].contents()), k
    assert g.get("nested") == [[1, 2], [3]]
    v = g.get("af32"); v.append(0)
    assert g.get("af32") == [0.5, np.float32(1e-6).item(), 3.0]   # a new list per call


def test_alignment_and_tensor_data(tmp_path):
    rows = np.arange(64, dtype=np.float32)
    q = bytes(range(34)) * 2   # two Q8_0 blocks: one row of 64 values
    kvs = [("general.alignment", 4, struct.pack("<I", 64))]
    tensors = [("a", (32, 2), 0, 0), ("q", (64, 1), 8, 256)]
    data = rows.tobytes() + q
    p = _write(tmp_path, _gguf(kvs, tensors, data=data))
    g, ref = gguf_file.read(p), gguf.GGUFReader(p)
    assert g.alignment == 64 and g.data_start % 64 == 0 and g.data_start == ref.data_offset
    for a, b in zip(g.tensors, ref.tensors):
        assert a.data_offset == b.data_offset and a.data.shape == b.data.shape and a.data.dtype == b.data.dtype
        assert np.array_equal(a.data, b.data)
    assert g.tensor("a").data.shape == (2, 32) and g.tensor("q").data.shape == (1, 68)


@pytest.mark.parametrize("bad, match", [
    (lambda b: b[:4] + struct.pack(">I", 3) + b[8:], "big-endian"),
    (lambda b: b[:4] + struct.pack("<I", 1) + b[8:], "version 0x1"),
    (lambda b: b"GGUX" + b[4:], "not a GGUF"),
])
def test_rejects(tmp_path, bad, match):
    p = _write(tmp_path, bad(_gguf([("general.name", 8, struct.pack("<Q", 1) + b"m")])))
    with pytest.raises(ValueError, match=match):
        gguf_file.read(p)


def test_rejects_bad_headers(tmp_path):
    with pytest.raises(ValueError, match="alignment"):
        gguf_file.read(_write(tmp_path, _gguf([("general.alignment", 10, struct.pack("<Q", 64))]), "a.gguf"))
    with pytest.raises(ValueError, match="power of two"):
        gguf_file.read(_write(tmp_path, _gguf([("general.alignment", 4, struct.pack("<I", 48))]), "b.gguf"))
    with pytest.raises(ValueError, match="duplicated"):
        gguf_file.read(_write(tmp_path, _gguf([], [("t", (1,), 0, 0), ("t", (1,), 0, 32)]), "c.gguf"))
    with pytest.raises(ValueError):   # an unknown tensor type, as GGMLQuantizationType(raw) raises
        gguf_file.read(_write(tmp_path, _gguf([], [("t", (1,), 99, 0)]), "d.gguf"))
    with pytest.raises(EOFError):
        gguf_file.read(_write(tmp_path, _gguf([("general.name", 8, struct.pack("<Q", 1) + b"m")])[:30], "e.gguf"))


def test_memo_sees_rewrites(tmp_path):
    p = _write(tmp_path, _gguf([("general.name", 8, struct.pack("<Q", 1) + b"a")]))
    assert gguf_file.read(p).get("general.name") == "a"
    _write(tmp_path, _gguf([("general.name", 8, struct.pack("<Q", 1) + b"b")]))
    os.utime(p, ns=(1, 1))   # same size: the mtime tells the files apart
    assert gguf_file.read(p).get("general.name") == "b"


def test_type_tables_match_gguf():
    assert {t.name: t.value for t in gguf_file.GGMLQuantizationType} == {t.name: t.value for t in gguf.GGMLQuantizationType}
    assert {int(t): v for t, v in gguf_file.QUANT_SIZES.items()} == {int(t): v for t, v in gguf.GGML_QUANT_SIZES.items()}
    assert {t.name: t.value for t in gguf_file.GGUFValueType} == {t.name: t.value for t in gguf.GGUFValueType}
