#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2023-2026 The ggml authors
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: MIT AND Apache-2.0
"""Slice P3a's preprocessing golden: Pillow's resampling of committed images.

llama.cpp mtmd (the pinned reference processor) resizes an image with a
port of Pillow's ``ImagingResample`` (tools/mtmd/mtmd-image.cpp
``resize_pillow``) and, for Gemma 3's fixed-size preprocessor, keeps the
aspect ratio and centres it on black (``PAD_CEIL``). Pillow itself is the
independent reference for the resampling: this script decodes each committed
PNG with Pillow (lossless, so the same pixels as stb_image), resizes it with
``Image.resize`` under each case's filter, pads as mtmd's ``img_tool::resize``
does (its float32 scale arithmetic, reproduced with numpy float32), and
records the fitted image's SHA-256, its per-channel sums and a fixed sample
of pixels.

    vision_preprocess_golden.py images --out-dir DIR
    vision_preprocess_golden.py golden --inputs DIR --out-dir DIR --container IMAGE@DIGEST
                                       --command TEXT
    vision_preprocess_golden.py jpegs --out-dir DIR
    vision_preprocess_golden.py decode --inputs DIR --out-dir DIR --container IMAGE@DIGEST
                                       --command TEXT

Slice P3a-3c's JPEG decode and fit goldens. ``jpegs`` writes small JPEG
fixtures with Pillow covering its decoder's paths (grayscale, CMYK, 4:4:4,
4:2:2, progressive, an odd 4:2:0 size, restart intervals), the stream
conditions libjpeg warns about and decodes (extraneous bytes before the EOI
marker or between header segments, an APP segment inside a baseline and a
progressive scan, a progressive scan repeated) or Pillow refuses (a body cut
short, a missing EOI, an oversubscribed Huffman table, an unknown marker in
a scan, a sequential frame's second scan), a YCCK frame (the CMYK fixture
with its Adobe transform set to YCCK: libjpeg then converts it), EXIF
orientations (2 to 8 in little-endian EXIF, 6 in big-endian, 8 in XMP only,
and 8 in a PNG's eXIf chunk) and Orientation fields Pillow reads its own way
(a BYTE value, a count of 0 beside an XMP orientation, the 8-byte types 17
and 18). ``decode`` records, for each
committed input, what transformers' ``load_image`` makes of it with Pillow:
``ImageOps.exif_transpose`` then ``convert("RGB")`` (their SHA-256 and
size: Pillow decodes JPEGs with its bundled libjpeg-turbo at its default
settings), or Pillow's refusal; at full scale and at each DCT scale its
``draft`` takes (1/2, 1/4, 1/8, requested as each stored side floored over
it). A phone-style input is derived, not committed: ``large.jpg`` with a
big-endian EXIF APP1 segment (orientation 6, as a phone's camera writes a
portrait shot) inserted after its SOI marker; the segment is recorded and
the test rebuilds the file. It also records, for each JPEG Gemma 4's fit
can decode reduced at its three limits, the fit of the full decode and the
fit of Pillow's draft decode (resized from the source's size, as serving's
reduced decode is) with their difference, and llama.cpp mtmd's
``calc_size_preserved_ratio`` (tools/mtmd/mtmd-image.cpp, ported here in
numpy float32) over a sweep of source sizes at three pixel limits (Gemma
4's 1,120 and 70 cells of 48 pixels, and 300 between), the fit serving
takes for each detail and the context's scale.

``images`` writes the committed inputs (PNG, drawn by fixed rules, no
randomness; ``shapes.png`` is slice I3's 448x336 input, copied by the
runner script): ``tall.png``
(300x700 RGB), ``wide.png`` (900x500 RGB), ``small.png`` (100x60 RGB),
``alpha.png`` (320x240 RGBA), ``gray.png`` (200x500 grayscale) and
``palette.png`` (250x250 indexed) cover upscales, downscales, both aspect
directions and stb_image's channel conversions (alpha dropped, grayscale
and palette expanded), and ``photo.jpg`` (640x480, Pillow quality 90) is a
JPEG input for the mtmd runs (a JPEG's pixels are decoder-specific, so it
has no Pillow case here).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import sys
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import golden  # noqa: E402

OUTPUT = "vision_preprocess.json"
PNG_INPUTS = ["shapes.png", "tall.png", "wide.png", "small.png", "alpha.png", "gray.png",
              "palette.png"]
# (name, target width, target height, filter, pad): Gemma 3's mtmd
# preprocessor (896, bilinear, ceil pad) and a stretched bicubic resize.
CASES = [("gemma3", 896, 896, "bilinear", "ceil"), ("bicubic_stretch", 448, 448, "bicubic", "none")]
SAMPLES = 256


def png(width: int, height: int, color_type: int, rows: list[bytes], palette: bytes = b"") -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + r for r in rows)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8,
                                                              color_type, 0, 0, 0))
    if palette:
        out += chunk(b"PLTE", palette)
    return out + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def pattern(width: int, height: int, channels: int, seed: int) -> list[bytes]:
    """Gradients, rings and stripes: every resampling weight matters."""
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            ring = int(127.5 + 127.5 * math.sin(math.hypot(x - width / 3, y - height / 2) / 7.0 + seed))
            stripe = 255 if ((x // (3 + seed)) + (y // 5)) % 2 else 0
            grad = (x * 255) // max(1, width - 1)
            values = (ring, stripe, grad, (y * 255) // max(1, height - 1))
            row += bytes(values[:channels])
        rows.append(bytes(row))
    return rows


def make_images(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "tall.png").write_bytes(png(300, 700, 2, pattern(300, 700, 3, 1)))
    (out / "wide.png").write_bytes(png(900, 500, 2, pattern(900, 500, 3, 2)))
    (out / "small.png").write_bytes(png(100, 60, 2, pattern(100, 60, 3, 3)))
    (out / "alpha.png").write_bytes(png(320, 240, 6, pattern(320, 240, 4, 4)))
    (out / "gray.png").write_bytes(png(200, 500, 0, pattern(200, 500, 1, 5)))
    palette = bytes(v for i in range(256) for v in ((i * 7) % 256, (i * 13) % 256, 255 - i))
    (out / "palette.png").write_bytes(png(250, 250, 3, pattern(250, 250, 1, 6), palette))
    from PIL import Image  # the reference image's Pillow
    img = Image.frombytes("RGB", (640, 480), b"".join(pattern(640, 480, 3, 7)))
    img.save(out / "photo.jpg", format="JPEG", quality=90)


def make_large(out: Path) -> None:
    """Slice P3a-2's client-sized inputs: a 4032x3024 phone-sized JPEG and
    three 1920x1080 screenshots (smooth fields and flat panels, so the
    committed files stay small)."""
    import numpy as np
    from PIL import Image, ImageDraw  # the reference image's Pillow
    out.mkdir(parents=True, exist_ok=True)
    w, h = 4032, 3024
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 128 + 100 * np.sin(x / 400.0) * np.cos(y / 300.0)
    g = 255 * x / (w - 1)
    b = 255 * y / (h - 1)
    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse((800, 700, 1800, 1700), fill=(220, 30, 30))
    draw.rectangle((2300, 900, 3200, 1800), fill=(30, 60, 220))
    img.save(out / "large.jpg", format="JPEG", quality=85)
    for i, (bg, fg) in enumerate([((245, 245, 245), (40, 40, 40)),
                                  ((30, 30, 36), (220, 220, 220)),
                                  ((250, 250, 235), (20, 90, 160))], start=1):
        shot = Image.new("RGB", (1920, 1080), bg)
        d = ImageDraw.Draw(shot)
        d.rectangle((0, 0, 1919, 60), fill=fg)
        for row in range(8):
            d.rectangle((120, 140 + row * 100, 120 + 300 + 150 * ((row + i) % 7), 180 + row * 100),
                        fill=fg)
        d.ellipse((1400, 300 + 40 * i, 1700, 600 + 40 * i), outline=fg, width=12)
        shot.save(out / f"screen{i}.png", format="PNG", optimize=True)


def fit(image, width: int, height: int, filt: str, pad: str, source=None):
    """mtmd's img_tool::resize; ``source``: the size the scale is computed
    from when ``image`` is a reduced decode of it (serving's FitImage)."""
    import numpy as np
    from PIL import Image
    resample = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
                "lanczos": Image.LANCZOS}[filt]
    src = source or image.size
    if src == (width, height) and image.size == src:
        return image
    if pad == "none":
        return image.resize((width, height), resample=resample)
    f32 = np.float32
    scale = min(f32(width) / f32(src[0]), f32(height) / f32(src[1]))
    sw, sh = f32(src[0]) * scale, f32(src[1]) * scale
    nw = min(int(np.ceil(sw) if pad == "ceil" else np.round(sw)), width)
    nh = min(int(np.ceil(sh) if pad == "ceil" else np.round(sh)), height)
    resized = image.resize((nw, nh), resample=resample)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    ox = (width - nw) // 2 if pad == "ceil" else int(np.round(f32(width - nw) / f32(2)))
    oy = (height - nh) // 2 if pad == "ceil" else int(np.round(f32(height - nh) / f32(2)))
    canvas.paste(resized, (ox, oy))
    return canvas


def make_golden(inputs: Path, out: Path, container: str, command: str) -> None:
    import PIL
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    input_records = {}
    for name in PNG_INPUTS:
        path = inputs / name
        input_records[name] = {"path": f"docs/experiments/m35-p3a-vision/inputs/{name}",
                               "sha256": golden.sha256_file(path)}
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
        decoded = rgb.tobytes()
        cases = []
        for case, width, height, filt, pad in CASES:
            fitted = fit(rgb, width, height, filt, pad).tobytes()
            plane = width * height
            sums = [sum(fitted[c::3]) for c in range(3)]
            step = max(1, plane // SAMPLES)
            sample = [list(fitted[i * 3:(i * 3) + 3]) for i in range(0, plane, step)][:SAMPLES]
            cases.append({"case": case, "width": width, "height": height, "filter": filt,
                          "pad": pad, "sha256": hashlib.sha256(fitted).hexdigest(),
                          "channel_sums": sums, "sample_step": step, "sample": sample})
        entries.append({"input": name, "width": rgb.size[0], "height": rgb.size[1],
                        "decoded_sha256": hashlib.sha256(decoded).hexdigest(), "cases": cases})
    (out / OUTPUT).write_text(json.dumps({"images": entries}, sort_keys=True) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/vision_preprocess_golden.py", command=command,
        image=container,
        source_pin=f"Pillow {PIL.__version__} (Image.resize: ImagingResample; Image.convert)",
        checkpoints=[], outputs=[OUTPUT], inputs=input_records)


ORIENTED = [f"orient{n}.jpg" for n in range(2, 9)] + ["orient6be.jpg", "xmp8.jpg", "orient8.png"]
# EXIF Orientation fields Pillow reads its own way: a BYTE value, a count of
# 0 beside an XMP orientation, and the 8-byte types 17 (SLONG8) and 18 (IFD8).
EXIF_SHAPES = ["exifbyte.jpg", "exifempty.jpg", "exif17.jpg", "exif18.jpg"]
# Streams libjpeg warns about and decodes (Pillow loads them): an APP
# segment inside a baseline and a progressive scan, a progressive scan
# repeated, and bytes between header segments.
WARNED = ["appscan.jpg", "appscanp.jpg", "dupscan.jpg", "junkhdr.jpg"]
JPEG_FIXTURES = ["gray.jpg", "cmyk.jpg", "s444.jpg", "s422.jpg", "progressive.jpg", "odd.jpg",
                 "restart.jpg", "extraneous.jpg", "ycck.jpg"] + ORIENTED + EXIF_SHAPES + WARNED
# Pillow's refusals: a body cut short, a missing EOI, a Huffman table with
# more codes than its lengths hold (libjpeg's error exit, mid-decode), an
# unknown marker inside a scan, and a sequential frame's second scan (a
# thousand scans coding nothing, or its component coded twice: libjpeg
# expects its EOI after the one scan it buffers nothing for).
REFUSED_FIXTURES = ["truncated.jpg", "noeoi.jpg", "huffover.jpg", "badmarker.jpg",
                    "emptyscans.jpg", "twicescan.jpg"]
JPEG_INPUTS = ["photo.jpg", "large.jpg"] + JPEG_FIXTURES
# Inputs derived from a committed one: (name, source, orientation, big-endian).
DERIVED = [("phone6.jpg", "large.jpg", 6, True)]
# Gemma 4's limits (cells of 48 pixels) whose fits a reduced decode is
# compared at.
REDUCED_CELLS = [1120, 300, 70]
DECODE_OUTPUT = "jpeg_decode.json"
CELL = 48
FIT_LIMITS = [1120 * CELL * CELL, 70 * CELL * CELL, 300 * CELL * CELL]


def make_jpegs(out: Path) -> None:
    """Small JPEGs over Pillow's encoder options (fixed patterns, no randomness)."""
    import numpy as np
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)

    def rgb(w: int, h: int) -> Image.Image:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = 128 + 120 * np.sin(x / 17.0) * np.cos(y / 23.0)
        g = 255 * x / max(1, w - 1)
        b = 255 * ((x + y) % 64) / 63
        return Image.fromarray(np.stack([r, g, b], -1).clip(0, 255).astype(np.uint8), "RGB")

    rgb(200, 150).convert("L").save(out / "gray.jpg", quality=90)
    rgb(160, 120).convert("CMYK").save(out / "cmyk.jpg", quality=90)
    rgb(176, 144).save(out / "s444.jpg", quality=92, subsampling=0)
    rgb(176, 144).save(out / "s422.jpg", quality=92, subsampling=1)
    rgb(320, 240).save(out / "progressive.jpg", quality=85, progressive=True)
    rgb(333, 217).save(out / "odd.jpg", quality=80, subsampling=2)
    rgb(256, 192).save(out / "restart.jpg", quality=85, restart_marker_blocks=4)
    # libjpeg's warnings and Pillow's refusals.
    buf = io.BytesIO()
    rgb(120, 90).save(buf, format="JPEG", quality=90)
    body = buf.getvalue()
    assert body.endswith(b"\xff\xd9")
    (out / "extraneous.jpg").write_bytes(body[:-2] + bytes(10) + body[-2:])
    (out / "truncated.jpg").write_bytes(body[:len(body) // 2])
    (out / "noeoi.jpg").write_bytes(body[:-2])
    # YCCK: the CMYK fixture's Adobe APP14 transform flag (its last byte) set
    # to 2, so libjpeg reads its first three components as YCC.
    cmyk = (out / "cmyk.jpg").read_bytes()
    at = cmyk.index(b"Adobe") - 4  # FFEE, its length, "Adobe"
    assert cmyk[at:at + 2] == b"\xff\xee"
    length = (cmyk[at + 2] << 8) | cmyk[at + 3]
    flag = at + 2 + length - 1
    assert cmyk[flag] == 0, "Pillow's CMYK JPEG has no Adobe transform"
    (out / "ycck.jpg").write_bytes(cmyk[:flag] + b"\x02" + cmyk[flag + 1:])
    # EXIF orientations on an odd-sized image (each turn and mirror differs).
    for n in range(2, 9):
        exif = Image.Exif()
        exif[0x0112] = n
        rgb(45, 31).save(out / f"orient{n}.jpg", quality=95, exif=exif)
    exif = Image.Exif()
    exif.endian = ">"
    exif[0x010F] = "llmp"
    exif[0x0112] = 6
    rgb(45, 31).save(out / "orient6be.jpg", quality=95, exif=exif)
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf='
           b'"http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
           b'xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="8"/></rdf:RDF>'
           b'</x:xmpmeta>')
    rgb(45, 31).save(out / "xmp8.jpg", quality=95, xmp=xmp)
    exif = Image.Exif()
    exif[0x0112] = 8
    rgb(45, 31).save(out / "orient8.png", exif=exif)

    def tiff(typ: int, count: int, value: bytes) -> bytes:
        """An APP1 Exif block, little-endian, IFD0 one Orientation entry."""
        data = b""
        if len(value) > 4:
            data, value = value, struct.pack("<I", 8 + 2 + 12 + 4)
        entry = struct.pack("<HHI", 0x0112, typ, count) + value.ljust(4, b"\0")
        return b"Exif\0\0II*\0" + struct.pack("<IH", 8, 1) + entry + struct.pack("<I", 0) + data

    rgb(45, 31).save(out / "exifbyte.jpg", quality=95, exif=tiff(1, 1, b"\x06"))
    rgb(45, 31).save(out / "exifempty.jpg", quality=95, exif=tiff(3, 0, b""), xmp=xmp)
    rgb(45, 31).save(out / "exif17.jpg", quality=95, exif=tiff(17, 1, struct.pack("<q", 6)))
    rgb(45, 31).save(out / "exif18.jpg", quality=95, exif=tiff(18, 1, struct.pack("<Q", 6)))

    # Streams libjpeg warns about, and Pillow's refusals, from Pillow's own.
    def segments(b: bytes):
        """(marker, offset, length) of each segment and ("ecs", ...) of each scan's data."""
        at, found = 2, []
        while at < len(b):
            assert b[at] == 0xFF
            m = b[at + 1]
            if m == 0xD9:
                found.append((m, at, 2))
                break
            n = (b[at + 2] << 8) | b[at + 3]
            found.append((m, at, n + 2))
            at += n + 2
            if m == 0xDA:
                e = at
                while not (b[e] == 0xFF and b[e + 1] != 0 and not 0xD0 <= b[e + 1] <= 0xD7):
                    e += 1
                found.append(("ecs", at, e - at))
                at = e
        return found

    def first(b: bytes, kind):
        return next((at, n) for m, at, n in segments(b) if m == kind)

    buf = io.BytesIO()
    rgb(176, 144).save(buf, format="JPEG", quality=92, subsampling=0)
    baseline = buf.getvalue()
    buf = io.BytesIO()
    rgb(320, 240).save(buf, format="JPEG", quality=85, progressive=True)
    progressive = buf.getvalue()
    app5 = b"\xff\xe5\x00\x04ab"
    for name, body in (("appscan.jpg", baseline), ("appscanp.jpg", progressive)):
        at, n = first(body, "ecs")
        (out / name).write_bytes(body[:at + n // 2] + app5 + body[at + n // 2:])
    scans = [(at, n) for m, at, n in segments(progressive) if m in (0xDA, "ecs")]
    last = progressive[scans[-2][0]:scans[-1][0] + scans[-1][1]]  # its SOS and data
    eoi = progressive.rindex(b"\xff\xd9")
    (out / "dupscan.jpg").write_bytes(progressive[:eoi] + last + progressive[eoi:])
    at, _ = first(baseline, 0xDB)
    (out / "junkhdr.jpg").write_bytes(baseline[:at] + bytes(4) + baseline[at:])
    at, n = first(baseline, 0xC4)
    counts = at + 5  # FFC4, its length, its class and slot
    over = bytearray(baseline)
    over[counts] = min(sum(baseline[counts:counts + 16]), 255)  # every code one bit long
    over[counts + 1:counts + 16] = bytes(15)
    (out / "huffover.jpg").write_bytes(bytes(over))
    at, n = first(baseline, "ecs")
    (out / "badmarker.jpg").write_bytes(baseline[:at + n // 2] + b"\xff\x02" +
                                        baseline[at + n // 2:])

    # A 16x16 grayscale baseline JPEG built by hand (1-bit DC and AC codes):
    # its one coded scan, then a thousand scans coding nothing; or its scan
    # twice (a sequential component coded by two scans).
    def seg(marker: int, body: bytes) -> bytes:
        return bytes((0xFF, marker)) + struct.pack(">H", len(body) + 2) + body

    def built(scans: int, coded: int) -> bytes:
        dqt = seg(0xDB, bytes([0]) + bytes([1] * 64))
        sof = seg(0xC0, bytes([8]) + struct.pack(">HH", 16, 16) + bytes([1, 1, 0x11, 0]))
        dht = seg(0xC4, bytes([0x00]) + bytes([1] + [0] * 15) + bytes([0]) +
                  bytes([0x10]) + bytes([1] + [0] * 15) + bytes([0]))
        sos = seg(0xDA, bytes([1, 1, 0x00, 0, 63, 0]))
        body = b"\xff\xd8" + dqt + sof + dht
        for _ in range(coded):
            body += sos + bytes([0x00])  # four blocks, two zero bits each
        for _ in range(scans):
            body += sos
        return body + b"\xff\xd9"

    (out / "emptyscans.jpg").write_bytes(built(1000, 1))
    (out / "twicescan.jpg").write_bytes(built(0, 2))


def calc_size_preserved_ratio(width: int, height: int, align: int, min_pixels: int,
                              max_pixels: int) -> tuple[int, int]:
    """mtmd-image.cpp img_tool::calc_size_preserved_ratio (v0.6.0), float32."""
    import numpy as np
    f32 = np.float32
    f = align

    def by(x, op):
        return int(op(f32(x) / f32(f))) * f

    def cround(x):
        # std::round: half away from zero (numpy rounds half to even).
        lower = np.floor(x)
        return lower + (1 if f32(x - lower) >= f32(0.5) else 0)

    w_bar = max(f, by(f32(width), cround))
    h_bar = max(f, by(f32(height), cround))
    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        beta = np.sqrt(f32(f32(height) * f32(width)) / f32(max_pixels))
        h_bar = max(f, by(f32(height) / beta, np.floor))
        w_bar = max(f, by(f32(width) / beta, np.floor))
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = np.sqrt(f32(min_pixels) / f32(f32(height) * f32(width)))
        h_bar = by(f32(height) * beta, np.ceil)
        w_bar = by(f32(width) * beta, np.ceil)
    return w_bar, h_bar


def phone_app1(orientation: int, big_endian: bool) -> bytes:
    """An APP1 Exif segment as a phone's camera writes one (its make, model
    and orientation), by Pillow's Exif.tobytes."""
    from PIL import Image
    exif = Image.Exif()
    if big_endian:
        exif.endian = ">"
    exif[0x010F] = "llmp"
    exif[0x0110] = "phone-style"
    exif[0x0112] = orientation
    data = exif.tobytes()
    assert data.startswith(b"Exif\x00\x00")
    return b"\xff\xe1" + (len(data) + 2).to_bytes(2, "big") + data


def load_image(data: bytes, draft=None):
    """transformers' load_image on Pillow: exif_transpose, then convert("RGB"),
    after Pillow's draft when one is asked for (its stored size)."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as opened:
        stored, mode = opened.size, opened.mode
        # The orientation exif_transpose applies (its methods' keys, 2 to 8,
        # looked up by hash: a BYTE field's bytes is none of them).
        value = opened.getexif().get(0x0112, 1)
        try:
            orientation = {k: k for k in range(2, 9)}.get(value, 1)
        except TypeError:
            orientation = 1
        if draft is not None:
            opened.draft(opened.mode, draft)
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
    return stored, mode, orientation, rgb


def difference(a, b) -> dict:
    import numpy as np
    x = np.asarray(a, dtype=np.int16)
    y = np.asarray(b, dtype=np.int16)
    d = np.abs(x - y)
    mse = float(np.mean((x - y).astype(np.float64) ** 2))
    return {"max_abs": int(d.max()), "mean_abs": round(float(d.mean()), 6),
            "differ": int(np.count_nonzero(d)),
            "psnr_db": round(10 * math.log10(255 * 255 / mse), 4) if mse > 0 else None}


def make_decode(inputs: Path, out: Path, container: str, command: str) -> None:
    import PIL
    from PIL import features
    out.mkdir(parents=True, exist_ok=True)
    images, refused, reduced, input_records = [], [], [], {}
    sources = []
    for name in JPEG_INPUTS + REFUSED_FIXTURES:
        path = inputs / name
        input_records[name] = {"path": f"docs/experiments/m35-p3a-vision/inputs/{name}",
                               "sha256": golden.sha256_file(path)}
        sources.append((name, path.read_bytes(), None))
    for name, source, orientation, big_endian in DERIVED:
        app1 = phone_app1(orientation, big_endian)
        base = (inputs / source).read_bytes()
        data = base[:2] + app1 + base[2:]
        derived = {"from": source, "insert_after_soi": app1.hex()}
        input_records[name] = {"derived": derived, "sha256": hashlib.sha256(data).hexdigest()}
        sources.append((name, data, derived))
    for name, data, derived in sources:
        if name in REFUSED_FIXTURES:
            try:
                load_image(data)
            except OSError as e:
                refused.append({"input": name, "error": str(e)})
                continue
            raise AssertionError(f"Pillow decodes {name}")
        (w, h), mode, orientation, full = load_image(data)
        turned = orientation in (5, 6, 7, 8)
        scales = []
        for denom in (1, 2, 4, 8):
            draft = None if denom == 1 else (max(1, w // denom), max(1, h // denom))
            _, _, _, rgb = load_image(data, draft)
            sw, sh = -(-w // denom), -(-h // denom)
            if rgb.size != ((sh, sw) if turned else (sw, sh)):
                continue  # Pillow took another scale for this size
            least = None if draft is None else ([draft[1], draft[0]] if turned else list(draft))
            scales.append({"denominator": denom, "width": rgb.size[0], "height": rgb.size[1],
                           "least": least, "sha256": hashlib.sha256(rgb.tobytes()).hexdigest()})
        entry = {"input": name, "mode": mode, "width": full.size[0], "height": full.size[1],
                 "orientation": orientation, "scales": scales}
        if derived is not None:
            entry["derived"] = derived
        images.append(entry)
        if name.endswith(".png"):
            continue
        # Gemma 4's fit of the full decode and of Pillow's draft decode.
        W, H = full.size
        for cells in REDUCED_CELLS:
            fw, fh = calc_size_preserved_ratio(W, H, CELL, 70 * CELL * CELL, cells * CELL * CELL)
            import numpy as np
            f32 = np.float32
            scale = min(f32(fw) / f32(W), f32(fh) / f32(H))
            nw = min(int(np.ceil(f32(W) * scale)), fw)
            nh = min(int(np.ceil(f32(H) * scale)), fh)
            draft = (nh, nw) if turned else (nw, nh)
            _, _, _, small = load_image(data, draft)
            if small.size == full.size:
                continue  # no reduced scale for this fit
            whole = fit(full, fw, fh, "bicubic", "ceil")
            part = fit(small, fw, fh, "bicubic", "ceil", source=(W, H))
            reduced.append({"input": name, "max_pixels": cells * CELL * CELL,
                            "fitted": [fw, fh], "resized": [nw, nh],
                            "decoded": list(small.size),
                            "full_sha256": hashlib.sha256(whole.tobytes()).hexdigest(),
                            "reduced_sha256": hashlib.sha256(part.tobytes()).hexdigest(),
                            "difference": difference(whole, part)})
    sizes = sorted({(w, h) for w in (1, 7, 48, 100, 333, 640, 1000, 1920, 4032, 6000)
                    for h in (1, 9, 48, 120, 480, 1080, 3024, 4000)
                    if max(w, h) <= 20 * min(w, h)})
    fits = []
    for limit in FIT_LIMITS:
        for w, h in sizes:
            fw, fh = calc_size_preserved_ratio(w, h, CELL, 70 * CELL * CELL, limit)
            fits.append({"width": w, "height": h, "max_pixels": limit, "fitted": [fw, fh]})
    (out / DECODE_OUTPUT).write_text(json.dumps(
        {"images": images, "refused": refused, "reduced": reduced,
         "fit": {"align": CELL, "min_pixels": 70 * CELL * CELL, "cases": fits}},
        sort_keys=True) + "\n")
    golden.write_provenance(
        out, generator="tools/reference/vision_preprocess_golden.py", command=command,
        image=container,
        source_pin=(f"Pillow {PIL.__version__} with libjpeg-turbo "
                    f"{features.version_feature('libjpeg_turbo')} (Image.open, draft, "
                    "ImageOps.exif_transpose, convert('RGB'), resize: transformers' load_image); "
                    "llama.cpp v0.6.0 d8123504 tools/mtmd/mtmd-image.cpp "
                    "calc_size_preserved_ratio, ported in numpy float32"),
        checkpoints=[], outputs=[DECODE_OUTPUT], inputs=input_records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("images")
    a.add_argument("--out-dir", type=Path, required=True)
    c = sub.add_parser("large")
    c.add_argument("--out-dir", type=Path, required=True)
    b = sub.add_parser("golden")
    b.add_argument("--inputs", type=Path, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--container", required=True)
    b.add_argument("--command", required=True)
    j = sub.add_parser("jpegs")
    j.add_argument("--out-dir", type=Path, required=True)
    d = sub.add_parser("decode")
    d.add_argument("--inputs", type=Path, required=True)
    d.add_argument("--out-dir", type=Path, required=True)
    d.add_argument("--container", required=True)
    d.add_argument("--command", required=True)
    args = parser.parse_args()
    if args.mode == "jpegs":
        make_jpegs(args.out_dir)
    elif args.mode == "decode":
        make_decode(args.inputs, args.out_dir, args.container, args.command)
    elif args.mode == "images":
        make_images(args.out_dir)
    elif args.mode == "large":
        make_large(args.out_dir)
    else:
        make_golden(args.inputs, args.out_dir, args.container, args.command)


if __name__ == "__main__":
    main()
