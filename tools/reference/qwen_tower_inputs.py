#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3b-1b's tower inputs: committed images cut to the tower's cell.

Each is a crop (no resampling) of a committed P3a input to a multiple of
Qwen3-VL's 32-pixel cell (16-pixel patches merged 2 x 2), written as an
RGB PNG, so mtmd's fit is the identity (calc_size_preserved_ratio keeps an
aligned size and img_tool::resize copies an image of the target size) and
the native tower and mtmd's encode the same pixels: the tower gate
compares the towers alone. photo.jpg is decoded by Pillow once here; its
PNG is the input from then on.

    qwen_tower_inputs.py --source docs/experiments/m35-p3a-vision/inputs \\
        --out docs/experiments/m35-p3b1-tower/inputs
"""

import argparse
import hashlib
import json
from pathlib import Path

import PIL
from PIL import Image

# name: (source, width, height), the crop from the top-left corner.
CROPS = {
    "shapes-a.png": ("shapes.png", 448, 320),  # 14 x 10 cells
    "photo-a.png": ("photo.jpg", 640, 480),    # 20 x 15, the whole photo
    "tall-a.png": ("tall.png", 288, 672),      # 9 x 21: taller than wide
    "wide-a.png": ("wide.png", 896, 480),      # 28 x 15: 56 patches across,
                                               # past the 48 x 48 table
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {"pillow": PIL.__version__, "images": {}}
    for name, (source, width, height) in CROPS.items():
        with Image.open(Path(args.source) / source) as image:
            image = image.convert("RGB")
            if image.width < width or image.height < height:
                raise SystemExit(f"{source} is smaller than {width} x {height}")
            image.crop((0, 0, width, height)).save(out / name, format="PNG")
        record["images"][name] = {
            "source": source,
            "source_sha256": hashlib.sha256((Path(args.source) / source).read_bytes()).hexdigest(),
            "width": width, "height": height,
            "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()}
    (out / "inputs.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps(record, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
