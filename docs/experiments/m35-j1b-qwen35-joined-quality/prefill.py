#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1b's prefill-side client (README.md), run by arms.py per arm.

    prefill.py --ids IDS.i32 --lengths 64,256,1024 --cells 2,4,8 [--gen 16] [--no-e2e]

For each prompt length L and cell C: C distinct L-ID prompts released
together (a barrier, then each its own HTTP connection), three times, each
time with prompts no earlier run used (distinct start offsets, so no shared
prefix is reusable):
  - warm: max_tokens 1, untimed (the step shapes' plans and graphs);
  - ttft: max_tokens 1, each request's wall time is its time to first token
    (a literal completion returns after its prompt's head row); the wave's
    wall is the longest, aggregate prefill tok/s = C * L / that wall;
  - e2e (unless --no-e2e): max_tokens GEN, each request's end-to-end wall.
Rows go to $LLMP_ARM_OUT/prefill.json and, one a run, to stdout. Literal
completions, greedy, exact IDs (../m35-qwen38-27b/bench.py's client).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m35-qwen38-27b"))
from bench import read_ids, together  # noqa: E402

STEP = 997  # start offset between successive prompts (prime, so starts never repeat)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=pathlib.Path, required=True)
    parser.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")], required=True)
    parser.add_argument("--cells", type=lambda s: [int(x) for x in s.split(",")], required=True)
    parser.add_argument("--gen", type=int, default=16)
    parser.add_argument("--no-e2e", action="store_true")
    args = parser.parse_args()
    base, model = os.environ["LLMP_BASE"], os.environ["LLMP_MODEL"]
    ids = read_ids(args.ids)
    used = 0

    def prompts(length, count):
        nonlocal used
        span = len(ids) - length
        if span <= 0:
            raise SystemExit("not enough IDs for this length")
        out = []
        for _ in range(count):
            start = (used * STEP) % span
            used += 1
            out.append(ids[start:start + length])
        return out

    rows = []
    for length in args.lengths:
        for cell in args.cells:
            row = {"length": length, "cell": cell}
            runs = [("warm", 1), ("ttft", 1)] + ([] if args.no_e2e else [("e2e", args.gen)])
            for name, gen in runs:
                wall, results = together("llmp", base, model, prompts(length, cell), gen)
                walls = [r["wall"] for r in results]
                row[name] = {"wave_s": wall, "max_s": max(walls), "mean_s": statistics.mean(walls),
                             "walls": walls, "tokens": [r["count"] for r in results]}
            row["prefill_tok_s"] = cell * length / row["ttft"]["max_s"]
            print(json.dumps({"length": length, "cell": cell,
                              "ttft_max_s": row["ttft"]["max_s"],
                              "ttft_mean_s": row["ttft"]["mean_s"],
                              "prefill_tok_s": row["prefill_tok_s"],
                              "e2e_max_s": row.get("e2e", {}).get("max_s"),
                              "e2e_mean_s": row.get("e2e", {}).get("mean_s")}), flush=True)
            rows.append(row)
    out = pathlib.Path(os.environ["LLMP_ARM_OUT"]) / "prefill.json"
    out.write_text(json.dumps({"gen": args.gen, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
