#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes a GGUF's tokenizer.chat_template bytes to a file and prints their SHA-256.

    extract_template.py MODEL.gguf OUT.jinja
"""
import hashlib
import struct
import sys

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def main() -> int:
    f = open(sys.argv[1], "rb")
    assert f.read(4) == b"GGUF"
    _, _, count = struct.unpack("<IQQ", f.read(20))

    def string():
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n)

    def value(kind):
        if kind in SCALAR:
            return struct.unpack("<" + SCALAR[kind], f.read(struct.calcsize(SCALAR[kind])))[0]
        if kind == 8:
            return string()
        assert kind == 9
        inner, n = struct.unpack("<IQ", f.read(12))
        return [value(inner) for _ in range(n)]

    for _ in range(count):
        key = string().decode()
        (kind,) = struct.unpack("<I", f.read(4))
        v = value(kind)
        if key == "tokenizer.chat_template":
            open(sys.argv[2], "wb").write(v)
            print(hashlib.sha256(v).hexdigest(), len(v))
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
