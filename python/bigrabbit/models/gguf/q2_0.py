"""Q2_0 routed experts for an MTP GGUF, made once from its Q8_0 ones. Q2_0 (ggml type 42) packs 64
values in 18 bytes: an fp16 scale d, then 2-bit codes c (low bits first) worth (c - 1) * d.

The per-block scale search is adapted from Strata's tools/mtp_pack.py (MIT): d = amax * f for 17
values of f in [0.5, 1], keeping the least squared error. ggml's reference (d = amax) rounds most
weights to zero."""

from __future__ import annotations

import os
import struct

import numpy as np

Q8_0, Q2_0 = 8, 42
QUANTIZER = "bigrabbit Q2_0: per-block least-squares scale over amax * [0.5, 1] (17 steps), after Strata tools/mtp_pack.py (MIT)"


def _dequantize_q8_0(raw: np.ndarray) -> np.ndarray:
    blocks = raw.reshape(-1, 34)
    return blocks[:, :2].copy().view(np.float16).astype(np.float32) * blocks[:, 2:].view(np.int8)


def quantize_q2_0(x: np.ndarray) -> np.ndarray:
    x = x.reshape(-1, 64)
    amax = np.abs(x).max(axis=1, keepdims=True)
    unit = np.where(amax > 0, amax, 1)
    best, error = amax, np.full_like(amax, np.inf)
    for f in np.linspace(0.5, 1.0, 17, dtype=np.float32):
        e = ((np.clip(np.rint(x / (unit * f)), -1, 2) * (unit * f) - x) ** 2).sum(axis=1, keepdims=True)
        best, error = np.where(e < error, amax * f, best), np.minimum(e, error)
    d16 = best.astype(np.float16)
    d = d16.astype(np.float32)
    c = (np.clip(np.rint(x / np.where(d > 0, d, 1)), -1, 2) + 1).astype(np.uint8).reshape(-1, 16, 4)
    out = np.empty((len(x), 18), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8)
    out[:, 2:] = c[..., 0] | c[..., 1] << 2 | c[..., 2] << 4 | c[..., 3] << 6
    return out.reshape(-1)


def source_stamp(path: str) -> str:
    """What a converted file records of its source: absolute path, size and modification time."""
    st = os.stat(path)
    return f"{os.path.abspath(path)} {st.st_size} {st.st_mtime_ns}"


def made_from(path: str) -> str | None:
    """The source stamp a converted file records, None for any other GGUF. A conversion writes it
    as the first metadata pair, so only the file's head is read (afresh: the file may have been
    replaced since an earlier read in this process)."""
    key = b"bigrabbit.requant.source"
    with open(path, "rb") as f:
        head = f.read(24 + 8 + len(key) + 4 + 8)
        if len(head) < len(key) + 44 or head[24:32] != struct.pack("<Q", len(key)) or head[32:32 + len(key)] != key:
            return None
        return f.read(struct.unpack_from("<Q", head, len(head) - 8)[0]).decode()


def _string(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def convert_experts(src: str, dst: str, names: set[str]) -> None:
    """Write ``dst``: ``src`` with the Q8_0 tensors ``names`` (one expert per [K, N] slice) as Q2_0,
    every other tensor and KV pair byte for byte, and two provenance pairs. Written under a
    temporary name and renamed at the end, so an interrupted run leaves nothing a search finds."""
    from bigrabbit.models.gguf.reader import _reader

    r = _reader(src)
    raw, tensors = r.data, r.tensors
    align = int(r.fields["general.alignment"].contents()) if "general.alignment" in r.fields else 32
    pad = lambda n: -n % align
    magic, n_tensors, n_kv = raw[:8].tobytes(), *struct.unpack_from("<QQ", raw, 8)
    kv = b"".join(  # provenance first: made_from() reads only the head
        _string(k) + struct.pack("<I", 8) + _string(v)  # 8: a string value
        for k, v in (("bigrabbit.requant.source", source_stamp(src)), ("bigrabbit.requant.quantizer", QUANTIZER))
    ) + raw[24:tensors[0].field.offset].tobytes()
    infos, offset = b"", 0
    for t in tensors:
        ggml_type, nbytes = (Q2_0, t.n_elements // 64 * 18) if t.name in names else (int(t.tensor_type), int(t.n_bytes))
        infos += _string(t.name) + struct.pack(f"<I{len(t.shape)}QIQ", len(t.shape), *map(int, t.shape), ggml_type, offset)
        offset += nbytes + pad(nbytes)
    tmp = f"{dst}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            head = magic + struct.pack("<QQ", n_tensors, n_kv + 2) + kv + infos
            f.write(head + b"\0" * pad(len(head)))
            for t in tensors:
                data = raw[t.data_offset:t.data_offset + t.n_bytes]
                if t.name in names:
                    if t.tensor_type != Q8_0 or int(t.shape[0]) % 64:
                        raise ValueError(f"{src}: {t.name} is not Q8_0 rows of a multiple of 64")
                    for expert in np.split(data, int(t.shape[-1])):  # one expert at a time
                        f.write(quantize_q2_0(_dequantize_q8_0(expert)).tobytes())
                    nbytes = t.n_elements // 64 * 18
                else:
                    f.write(data.tobytes())
                    nbytes = int(t.n_bytes)
                f.write(b"\0" * pad(nbytes))
        os.replace(tmp, dst)
    except BaseException:
        os.remove(tmp)
        raise
