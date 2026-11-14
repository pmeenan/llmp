#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J3's unequal-reads cell (README.md, the review's plan-churn lead),
run by arms.py per arm: C prompts of unequal lengths (2,048 + 2,048 i IDs,
i = 0..C-1, distinct windows of the IDs) released together, once with
max_tokens 1 (the wave's prefill wall) and once with GEN; aggregate decode
tok/s = sum(tokens - 1) / (wall_gen - wall_1). Twice, the first untimed
(plans), the second recorded to $LLMP_ARM_OUT/bench.json in bench.py
batch's layout (cell C), so summarize.py reads it.

    mixed.py --ids IDS.i32 --cells 8 [--gen 64]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m35-qwen38-27b"))
from bench import read_ids, together  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=pathlib.Path, required=True)
    parser.add_argument("--cells", type=lambda s: [int(x) for x in s.split(",")], required=True)
    parser.add_argument("--gen", type=int, default=64)
    args = parser.parse_args()
    ids = read_ids(args.ids)
    base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
    cells = []
    for cell in args.cells:
        for timed in (False, True):
            shift = 0 if timed else 389
            prompts = [ids[shift + 997 * i: shift + 997 * i + 2048 * (i + 1)] for i in range(cell)]
            if any(len(p) != 2048 * (i + 1) for i, p in enumerate(prompts)):
                raise SystemExit("too few IDs for the cell")
            wall1, _ = together("llmp", base, model, prompts, 1)
            wall, results = together("llmp", base, model, prompts, args.gen)
            tokens = sum(r["count"] - 1 for r in results)
            row = {"cell": cell, "timed": timed, "prefill_wall_s": wall1, "wall_s": wall,
                   "tokens": tokens, "decode_tok_s": tokens / (wall - wall1), "greedy_ok": None}
            print(json.dumps(row), flush=True)
            if timed:
                cells.append(row)
    out = pathlib.Path(os.environ["LLMP_ARM_OUT"]) / "bench.json"
    out.write_text(json.dumps({"mode": "mixed", "result": {"cells": cells}}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
