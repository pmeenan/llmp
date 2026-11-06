#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P3a-3b's encoder bounds (v2) for a Gemma 4 tower, from transformers alone.

    bounds_gemma4_v2.py --tower NAME --f32 DIR --bf16 DIR --experiment NAME --file NAME
                        [--qat-f32 DIR --qat-bf16 DIR --qat-experiment NAME --qat-file NAME]
                        --out FILE

Written before any v2 native run, from transformers' own runs
(tools/reference/vision_hf_gemma4_golden.py, the same fitted pixels each):
the truth is transformers' tower in F32 on the release's weights (``--f32``,
the golden), and the bound on each image is that truth's own precision
spread on that image: its BF16 forward (``--bf16``) against its F32 one,
relative RMS over the image's rows and the least row cosine, once (not
twice). A native run feeds the tower the golden's pixels, so the gate
compares the towers alone. The QAT and Google mmprojs (one tower) are held
to the QAT release's BF16 weights the same way (``--qat-*``).
"""
import argparse
import array
import json
import math
from pathlib import Path

NAMES = ["photo", "tall", "wide", "shapes", "small", "screen1", "large"]


def rows(run: Path, i: int, width: int) -> list[array.array]:
    data = array.array("f")
    data.frombytes((run / f"embd.{i}.f32").read_bytes())
    return [data[r * width:(r + 1) * width] for r in range(len(data) // width)]


def spread(f32: Path, bf16: Path) -> dict:
    s32 = json.loads((f32 / "settings.json").read_text())
    s16 = json.loads((bf16 / "settings.json").read_text())
    if s32["dtype"] != "float32" or s16["dtype"] != "bfloat16":
        raise SystemExit("the runs are not F32 and BF16")
    if [r["fitted"] for r in s32["images"]] != [r["fitted"] for r in s16["images"]]:
        raise SystemExit("the runs fitted other sizes")
    for i in range(len(NAMES)):
        if (f32 / f"pixels.{i}.u8").read_bytes() != (bf16 / f"pixels.{i}.u8").read_bytes():
            raise SystemExit(f"image {i}: the runs fed other pixels")
    width = s32["n_embd"]
    images = {}
    for i, name in enumerate(NAMES):
        a, b = rows(f32, i, width), rows(bf16, i, width)
        num = den = 0.0
        least = 1.0
        for x, y in zip(a, b):
            dot = nx = ny = 0.0
            for u, v in zip(x, y):
                num += (v - u) ** 2
                den += u * u
                dot += u * v
                nx += u * u
                ny += v * v
            least = min(least, dot / math.sqrt(nx * ny))
        images[name] = {"max_rel_rms": math.sqrt(num / den), "min_row_cosine": least,
                        "rows": len(a)}
    return images


p = argparse.ArgumentParser()
p.add_argument("--tower", required=True)
p.add_argument("--f32", required=True)
p.add_argument("--bf16", required=True)
p.add_argument("--experiment", required=True)
p.add_argument("--file", required=True)
p.add_argument("--qat-f32")
p.add_argument("--qat-bf16")
p.add_argument("--qat-experiment")
p.add_argument("--qat-file")
p.add_argument("--out", required=True)
a = p.parse_args()
out = {
    "format": "llmp-p3a3-bounds/2",
    "tower": a.tower,
    "rule": "Written before" + __doc__.split("Written before", 1)[1].rstrip(),
    "hf": {"experiment": a.experiment, "file": a.file,
           "images": spread(Path(a.f32), Path(a.bf16))},
}
if a.qat_f32:
    out["hf_qat"] = {"experiment": a.qat_experiment, "file": a.qat_file,
                     "images": spread(Path(a.qat_f32), Path(a.qat_bf16))}
Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out, indent=1, sort_keys=True))
