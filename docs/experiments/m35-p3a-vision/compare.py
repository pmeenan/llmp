#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Every geometry against every other: mtmd's settings and the native tower.

    compare.py encoder --run NAME=DIR... --images N --width W --out FILE
    compare.py logits --run NAME=DIR... --near-tie X [--after P] --out FILE

``encoder``: each run directory holds embd.<i>.f32 (F32 [rows, width]) for
images 0..N-1 in one order (or, as DIR@I,J, a subset) (the native dump's names are mapped to indexes
by the runner). Per pair and image: the largest |difference|, the RMS
difference relative to the second run's RMS, the least per-row cosine.
``logits``: each run holds rows.jsonl (tools/reference/llamacpp_mtmd_vision.cc's
format); per ordered pair, slice I3's comparison (gemma3_mtmd_golden.compare),
over the rows at positions after P when given (P3a-3's answer rows, after
the last image).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "reference"))

import gemma3_mtmd_golden as i3  # noqa: E402


def floats(path: Path) -> list[float]:
    data = path.read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}f", data))


def spread(a: list[float], b: list[float], width: int) -> dict:
    diff2 = ref2 = 0.0
    worst = 0.0
    cos = 1.0
    for r in range(len(a) // width):
        xa, xb = a[r * width:(r + 1) * width], b[r * width:(r + 1) * width]
        dot = na = nb = 0.0
        for p, q in zip(xa, xb):
            d = p - q
            diff2 += d * d
            ref2 += q * q
            worst = max(worst, abs(d))
            dot += p * q
            na += p * p
            nb += q * q
        cos = min(cos, dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 1.0)
    return {"max_abs": worst, "rel_rms": math.sqrt(diff2 / ref2), "min_row_cosine": cos}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["encoder", "logits"])
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--images", type=int, default=0)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--near-tie", type=float, default=0.05)
    parser.add_argument("--after", type=int, default=-1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs = dict(item.partition("=")[::2] for item in args.run)
    report = {"mode": args.mode, "pairs": {}}
    names = list(runs)
    if args.mode == "encoder":
        # A run may hold a subset of the images: DIR@I,J,... names the image
        # index of its embd.0, embd.1, ... (slice P3a-3's CPU runs, one
        # image a job); a pair is compared over the images both hold, each
        # entry naming its image.
        data = {}
        for n in names:
            directory, _, held = runs[n].partition("@")
            indexes = [int(i) for i in held.split(",")] if held else list(range(args.images))
            data[n] = {i: floats(Path(directory) / f"embd.{k}.f32") for k, i in enumerate(indexes)}
        for x in names:
            for y in names:
                if x < y:
                    common = sorted(set(data[x]) & set(data[y]))
                    report["pairs"][f"{x}_vs_{y}"] = [
                        dict(spread(data[x][i], data[y][i], args.width), image=i) for i in common]
    else:
        rows = {n: [r for line in (Path(runs[n]) / "rows.jsonl").read_text().splitlines()
                    if (r := json.loads(line))["position"] > args.after]
                for n in names}
        report["after"] = args.after
        for x in names:
            for y in names:
                if x != y:
                    report["pairs"][f"{x}_vs_{y}"] = i3.compare(rows[x], rows[y], args.near_tie)
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
