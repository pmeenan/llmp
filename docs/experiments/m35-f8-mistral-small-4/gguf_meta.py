#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite the metadata of a GGUF shard that holds no tensor data (a split
GGUF's first shard), setting or adding float32/uint32 keys, for the
reference arms of README section 2 (llama.cpp with Mistral's plain softmax
scale, and with the Llama 4 query scaling the converter drops).

    gguf_meta.py IN OUT KEY=f32:VALUE|u32:VALUE ...
"""
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def main() -> int:
    src, dst, *edits = sys.argv[1:]
    data = open(src, "rb").read()
    pos = 0

    def take(fmt):
        nonlocal pos
        size = struct.calcsize("<" + fmt)
        value = struct.unpack_from("<" + fmt, data, pos)
        pos += size
        return value

    def take_str():
        (n,) = take("Q")
        nonlocal pos
        s = data[pos:pos + n]
        pos += n
        return s

    def skip_value(t):
        nonlocal pos
        if t == 8:
            take_str()
        elif t == 9:
            et, n = take("IQ")
            for _ in range(n):
                skip_value(et)
        else:
            take(SCALAR[t])

    assert data[:4] == b"GGUF"
    pos = 4
    (version,) = take("I")
    n_tensors, n_kv = take("QQ")
    if n_tensors != 0:
        raise SystemExit("only a shard without tensors is rewritten")
    kvs = []  # (key bytes, raw encoded value incl. type)
    for _ in range(n_kv):
        key = take_str()
        start = pos
        (t,) = take("I")
        skip_value(t)
        kvs.append([key, data[start:pos]])
    alignment = 32
    for key, raw in kvs:
        if key == b"general.alignment":
            alignment = struct.unpack_from("<I", raw, 4)[0]
    for edit in edits:
        name, spec = edit.split("=", 1)
        kind, value = spec.split(":", 1)
        raw = struct.pack("<If", 6, float(value)) if kind == "f32" else struct.pack("<II", 4, int(value))
        for kv in kvs:
            if kv[0] == name.encode():
                kv[1] = raw
                break
        else:
            kvs.append([name.encode(), raw])
    out = bytearray(b"GGUF" + struct.pack("<IQQ", version, 0, len(kvs)))
    for key, raw in kvs:
        out += struct.pack("<Q", len(key)) + key + raw
    out += b"\0" * ((-len(out)) % alignment)
    open(dst, "wb").write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
