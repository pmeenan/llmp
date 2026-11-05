#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Writes the adversarial image fixtures of image_preprocess_test (slice P3a review).

    make_adversarial.py OUT_DIR

- png-inflates-past-rows.png: a 1x1 RGB PNG whose IDAT is zlib-9 of 64 MiB
  of zeros (its rows hold 4 bytes): stb_image would inflate it all.
- jpeg-empty-scans.jpg: a 16x16 grayscale baseline JPEG (1-bit DC and AC
  codes) with its one coded scan followed by 1000 scans coding nothing.
- jpeg-one-scan.jpg: the same image with its one scan alone (decodes).
- jpeg-component-twice.jpg: its scan repeated (a sequential component
  coded twice).
"""
import struct
import sys
import zlib
from pathlib import Path


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(64 << 20), 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def seg(marker: int, body: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(body) + 2) + body


def jpeg(scans: int, coded: int) -> bytes:
    dqt = seg(0xDB, bytes([0]) + bytes([1] * 64))
    sof = seg(0xC0, bytes([8]) + struct.pack(">HH", 16, 16) + bytes([1, 1, 0x11, 0]))
    # One code of length 1 each: DC category 0, AC end of block.
    dht = seg(0xC4, bytes([0x00]) + bytes([1] + [0] * 15) + bytes([0]) +
              bytes([0x10]) + bytes([1] + [0] * 15) + bytes([0]))
    sos = seg(0xDA, bytes([1, 1, 0x00, 0, 63, 0]))
    out = b"\xff\xd8" + dqt + sof + dht
    for i in range(coded):
        out += sos + bytes([0x00])  # four blocks, two zero bits each
    for _ in range(scans):
        out += sos
    return out + b"\xff\xd9"


out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "png-inflates-past-rows.png").write_bytes(png())
(out / "jpeg-empty-scans.jpg").write_bytes(jpeg(1000, 1))
(out / "jpeg-one-scan.jpg").write_bytes(jpeg(0, 1))
(out / "jpeg-component-twice.jpg").write_bytes(jpeg(0, 2))
