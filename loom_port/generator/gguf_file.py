"""GGUF headers: metadata and tensor infos, read with struct over one growing prefix of the file (standard library;
numpy only when a tensor's .data is read). The one GGUF parser of loom-port: the generator's scripts import it,
loom_port/gguf_header.py (header dumps and stubs) walks files with the same Cursor.

    g = gguf_file.read(path_or_url)       # memoized per process (path, size, mtime)
    g.get("general.architecture")         # what gguf.GGUFReader's fields[k].contents() returns: strings decoded strict,
    g.get(k, default)                     #   numbers as Python numbers, arrays as lists
    g.strings("tokenizer.ggml.tokens", errors="replace")
    g.types(k)                            # (GGUFValueType, ...): [ARRAY, element type] for arrays, as ReaderField.types
    g.tensors / g.tensor(name)            # Tensor: name, tensor_type, shape (file order), n_elements, n_bytes, data_offset, data

Tensor.data is GGUFReader's view: a memmap of the file shaped as the reversed dims (F16/F32/F64/I8/I16/I32/I64 as their
dtype, every other type as uint8 rows of the quantized bytes). A header-only stub (gguf_header.write_stub) reads as zeros
there, except the tensors whose data the stub keeps (rope_freqs.weight). A split GGUF is one file per part: read() each
part (formats.split_parts); the metadata is the first part's. Big-endian files and versions other than 2 and 3 are
rejected, as GGUFReader rejects them (it byte-swaps big-endian ones; nothing loom-port reads is big-endian).
"""
import enum
import os
import struct
import urllib.request

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
FIRST = 1 << 23   # the first prefix read; doubled while the header is longer


class GGUFValueType(enum.IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLQuantizationType(enum.IntEnum):   # names and values as gguf.GGMLQuantizationType (gguf 0.19)
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41


Q = GGMLQuantizationType
QUANT_SIZES = {  # (block size in values, bytes per block), as gguf.GGML_QUANT_SIZES
    Q.F32: (1, 4), Q.F16: (1, 2), Q.Q4_0: (32, 18), Q.Q4_1: (32, 20), Q.Q5_0: (32, 22), Q.Q5_1: (32, 24),
    Q.Q8_0: (32, 34), Q.Q8_1: (32, 40), Q.Q2_K: (256, 84), Q.Q3_K: (256, 110), Q.Q4_K: (256, 144),
    Q.Q5_K: (256, 176), Q.Q6_K: (256, 210), Q.Q8_K: (256, 292), Q.IQ2_XXS: (256, 66), Q.IQ2_XS: (256, 74),
    Q.IQ3_XXS: (256, 98), Q.IQ1_S: (256, 50), Q.IQ4_NL: (32, 18), Q.IQ3_S: (256, 110), Q.IQ2_S: (256, 82),
    Q.IQ4_XS: (256, 136), Q.I8: (1, 1), Q.I16: (1, 2), Q.I32: (1, 4), Q.I64: (1, 8), Q.F64: (1, 8),
    Q.IQ1_M: (256, 56), Q.BF16: (1, 2), Q.TQ1_0: (256, 54), Q.TQ2_0: (256, 66), Q.MXFP4: (32, 17),
    Q.NVFP4: (64, 36), Q.Q1_0: (128, 18),
}
NATIVE = {Q.F16: "float16", Q.F32: "float32", Q.F64: "float64", Q.I8: "int8", Q.I16: "int16", Q.I32: "int32",
          Q.I64: "int64"}   # the types whose .data has their own dtype; the others are bytes
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SCALAR_SIZE = {t: struct.calcsize("<" + c) for t, c in SCALAR.items()}
STRING, ARRAY = GGUFValueType.STRING, GGUFValueType.ARRAY
_U32 = struct.Struct("<I").unpack_from
_U64 = struct.Struct("<Q").unpack_from


def fetcher(source):
    """(fetch, size): fetch(lo, n) returns the n bytes at offset lo (fewer at EOF) of a local file or of a URL. A URL's
    first FIRST bytes and its size come from one range request, whose redirect (Hugging Face's CDN) the later range
    requests go to directly."""
    if os.path.exists(source):
        def f(lo, n):
            with open(source, "rb") as fh:
                fh.seek(lo)
                return fh.read(n)
        return f, os.path.getsize(source)
    r = urllib.request.urlopen(urllib.request.Request(source, headers={"Range": f"bytes=0-{FIRST - 1}"}), timeout=600)
    head, url, size = r.read(), r.geturl(), int(r.headers["Content-Range"].split("/")[1])

    def f(lo, n):
        if lo + n <= len(head) or len(head) >= size or lo >= size:
            return head[lo:lo + n]
        req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{lo + n - 1}"})
        return urllib.request.urlopen(req, timeout=600).read()
    return f, size


class Cursor:
    """Sequential little-endian reader over a growing prefix: `fetch(lo, n)` returns the n bytes at lo (fewer at EOF).
    The prefix at least doubles each time it grows."""

    def __init__(self, fetch, first=FIRST):
        self.fetch, self.pos = fetch, 0
        self.buf = fetch(0, first)
        self.eof = len(self.buf) < first

    def need(self, end):
        while end > len(self.buf):
            if self.eof:
                raise EOFError("truncated GGUF")
            n = max(len(self.buf), end - len(self.buf))
            chunk = self.fetch(len(self.buf), n)
            self.eof = len(chunk) < n
            self.buf += chunk

    def take(self, k):
        self.need(self.pos + k)
        b = self.buf[self.pos:self.pos + k]
        self.pos += k
        return b

    def u32(self):
        self.need(self.pos + 4)
        self.pos += 4
        return _U32(self.buf, self.pos - 4)[0]

    def u64(self):
        self.need(self.pos + 8)
        self.pos += 8
        return _U64(self.buf, self.pos - 8)[0]

    def string(self):
        return self.take(self.u64())

    def strings(self, n):
        """n GGUF strings (bytes): the vocabulary loop, so inlined."""
        out, buf, pos = [], self.buf, self.pos
        add = out.append
        for _ in range(n):
            if pos + 8 > len(buf):
                self.need(pos + 8)
                buf = self.buf
            k = _U64(buf, pos)[0]
            end = pos + 8 + k
            if end > len(buf):
                self.need(end)
                buf = self.buf
            add(buf[pos + 8:end])
            pos = end
        self.pos = pos
        return out

    def value(self, t):
        """One value of type t: numbers as Python numbers, strings as bytes, arrays as lists."""
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et, n = self.u32(), self.u64()
            if et in SCALAR:
                k = n * SCALAR_SIZE[et]
                self.need(self.pos + k)
                v = list(struct.unpack_from(f"<{n}{SCALAR[et]}", self.buf, self.pos))
                self.pos += k
                return v
            if et == STRING:
                return self.strings(n)
            return [self.value(et) for _ in range(n)]
        if t not in SCALAR:
            raise ValueError(f"GGUF value type {t}: unknown")
        k = SCALAR_SIZE[t]
        self.need(self.pos + k)
        self.pos += k
        return struct.unpack_from("<" + SCALAR[t], self.buf, self.pos - k)[0]

    def types_of(self, t, start):
        """The type chain (as ReaderField.types: element types from the first element, none for an empty array) of the
        value of type t that starts at start, without reading it again."""
        types = [GGUFValueType(t)]
        while t == ARRAY and _U64(self.buf, start + 4)[0]:
            t = _U32(self.buf, start)[0]
            start += 12
            types.append(GGUFValueType(t))
        return tuple(types)


class Field:
    __slots__ = ("key", "types", "value", "start", "end")

    def __init__(self, key, types, value, start, end):
        self.key, self.types, self.value, self.start, self.end = key, types, value, start, end


def _decode(v, errors):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors)
    if isinstance(v, list):
        return [_decode(x, errors) for x in v]
    return v


class Tensor:
    __slots__ = ("name", "tensor_type", "shape", "n_elements", "n_bytes", "offset", "data_offset", "_gguf")

    def __init__(self, name, dims, raw_type, offset, data_start, owner):
        self.name = name
        self.tensor_type = GGMLQuantizationType(raw_type)   # an unknown type raises, as in GGUFReader
        self.shape = tuple(dims)
        n = 1
        for d in dims:
            n *= d
        block, size = QUANT_SIZES[self.tensor_type]
        self.n_elements, self.n_bytes = n, n * size // block
        self.offset, self.data_offset, self._gguf = offset, data_start + offset, owner

    @property
    def data(self):
        import numpy as np
        dims = tuple(reversed(self.shape))
        dt = NATIVE.get(self.tensor_type)
        if dt is None:
            block, size = QUANT_SIZES[self.tensor_type]
            if dims[-1] % block:
                raise ValueError(f"{self.name}: row of {dims[-1]} values is not a multiple of block size {block}")
            dims, dt, count = dims[:-1] + (dims[-1] // block * size,), "uint8", self.n_bytes
        else:
            count = self.n_elements
        mm = self._gguf.memmap()
        k = np.dtype(dt).itemsize * count
        return mm[self.data_offset:self.data_offset + k].view(dt)[:count].reshape(dims)

    def __repr__(self):
        return f"Tensor({self.name!r}, {self.tensor_type.name}, {list(self.shape)})"


class GGUF:
    """One parsed header. kv: {key: Field} in file order; tensors: [Tensor] in file order; end: the end of the tensor
    infos; data_start: end rounded up to the alignment; header: the file's first `end` bytes; fetch(lo, n): more of the
    file (fetcher())."""

    def __init__(self, source, cur, size):
        self.source, self.size, self.fetch = source, size, cur.fetch
        if cur.take(4) != MAGIC:
            raise ValueError(f"{source}: not a GGUF")
        version, ntensors, nkv = cur.u32(), cur.u64(), cur.u64()
        if version not in (2, 3):   # a big-endian GGUF reads as version 0x03000000 here
            raise ValueError(f"{source}: GGUF version {version:#x}: big-endian or unknown format, not readable here")
        self.version, self.kv = version, {}
        for _ in range(nkv):
            key = cur.string().decode("utf-8")
            t = cur.u32()
            start = cur.pos
            v = cur.value(t)
            self.kv[key] = Field(key, cur.types_of(t, start), v, start, cur.pos)
        infos = []
        for _ in range(ntensors):
            name = cur.string().decode("utf-8")
            nd = cur.u32()
            cur.need(cur.pos + 8 * nd)
            dims = struct.unpack_from(f"<{nd}Q", cur.buf, cur.pos)
            cur.pos += 8 * nd
            tt, off = cur.u32(), cur.u64()
            infos.append((name, dims, tt, off))
        self.end = cur.pos
        self.alignment = DEFAULT_ALIGNMENT
        a = self.kv.get("general.alignment")
        if a is not None:
            if a.types != (GGUFValueType.UINT32,):
                raise ValueError(f"{source}: general.alignment is {a.types[0].name}, not UINT32")
            if a.value == 0 or a.value & (a.value - 1):
                raise ValueError(f"{source}: general.alignment {a.value} is not a power of two")
            self.alignment = a.value
        self.data_start = -(-self.end // self.alignment) * self.alignment
        self.header = bytes(cur.buf[:self.end])
        self.tensors, self.by_name = [], {}
        for name, dims, tt, off in infos:
            if name in self.by_name:
                raise ValueError(f"{source}: duplicated tensor {name}")
            t = self.by_name[name] = Tensor(name, dims, tt, off, self.data_start, self)
            self.tensors.append(t)
        self._decoded, self._mm = {}, None

    def __contains__(self, key):
        return key in self.kv

    def keys(self):
        return self.kv.keys()

    def types(self, key):
        return self.kv[key].types

    def get(self, key, default=None, errors="strict"):
        """The value of key (strings decoded with `errors`), default when the header has no such key. An array is a new
        list on every call, as contents() returns."""
        f = self.kv.get(key)
        if f is None:
            return default
        v = f.value
        if STRING in f.types:
            v = self._decoded.get((key, errors))
            if v is None:
                v = self._decoded[(key, errors)] = _decode(f.value, errors)
        return list(v) if isinstance(v, list) else v

    def strings(self, key, errors="replace"):
        return self.get(key, errors=errors)

    def tensor(self, name):
        return self.by_name[name]

    def memmap(self):
        if self._mm is None:
            if not os.path.exists(self.source):
                raise ValueError(f"{self.source}: tensor data is only read from local files")
            import numpy as np
            self._mm = np.memmap(self.source, mode="r")
        return self._mm


_CACHE = {}


def read(source):
    """The parsed header of a local GGUF file (memoized on path, size and mtime) or of a URL (range reads, not memoized)."""
    if os.path.exists(source):
        st = os.stat(source)
        key = (os.path.abspath(source), st.st_size, st.st_mtime_ns)
        g = _CACHE.get(key)
        if g is None:
            fetch, size = fetcher(source)
            g = _CACHE[key] = GGUF(source, Cursor(fetch), size)
        return g
    fetch, size = fetcher(source)
    return GGUF(source, Cursor(fetch), size)


def parse(data, source="<bytes>", size=None):
    """The header in data (a GGUF's first bytes, e.g. gguf_header.header_bytes())."""
    return GGUF(source, Cursor(lambda lo, n: data[lo:lo + n], len(data) + 1), len(data) if size is None else size)
