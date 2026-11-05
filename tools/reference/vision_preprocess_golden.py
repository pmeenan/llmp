#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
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


def fit(image, width: int, height: int, filt: str, pad: str):
    import numpy as np
    from PIL import Image
    resample = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
                "lanczos": Image.LANCZOS}[filt]
    if image.size == (width, height):
        return image
    if pad == "none":
        return image.resize((width, height), resample=resample)
    f32 = np.float32
    scale = min(f32(width) / f32(image.size[0]), f32(height) / f32(image.size[1]))
    sw, sh = f32(image.size[0]) * scale, f32(image.size[1]) * scale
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
    args = parser.parse_args()
    if args.mode == "images":
        make_images(args.out_dir)
    elif args.mode == "large":
        make_large(args.out_dir)
    else:
        make_golden(args.inputs, args.out_dir, args.container, args.command)


if __name__ == "__main__":
    main()
