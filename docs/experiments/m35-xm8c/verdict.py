#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""prereg.json "quality.int8_mode": each arm's distance to the BF16 truth, per chunk.

    verdict.py --root DIR --f17 F17Q --chunk 1 --chunk 8 [--json OUT]

Per chunk and metric (mean |dNLL|, hard mismatches near tie 0.5, |PPL delta|):
d_truth(int8) <= d_truth(off) + the reference's worst self-pair (F17's
variance-q38-27b-nvfp4-depth.json), Q35-C8's rule; closer to truth always passes.
Dumps: DIR/q-ARM/native-q38-27b-nvfp4-depth-cCHUNK.jsonl (chunk 512 has no suffix).
"""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "m35-f17-qwen35"))
from truth_verdict import distance  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=pathlib.Path, required=True)
    p.add_argument("--f17", type=pathlib.Path, required=True)
    p.add_argument("--chunk", type=int, action="append", required=True)
    p.add_argument("--json")
    a = p.parse_args()
    truth = a.f17 / "truth-Qwen3.8-27B-depth.jsonl"
    pairs = json.loads((a.f17 / "variance-q38-27b-nvfp4-depth.json").read_text())["pairs"]
    self_pair = {"mean": max(x["mean_abs_nll_diff"] for x in pairs),
                 "hard": max(len(x["hard"]) for x in pairs),
                 "ppl": max(abs(x["ppl_delta_pct"]) for x in pairs)}
    out = {"self_pair": self_pair, "cells": {}}
    ok = True
    for chunk in a.chunk:
        d = {arm: distance(a.root / f"q-{arm}" / f"native-q38-27b-nvfp4-depth-c{chunk}.jsonl", truth)
             for arm in ("off", "int8")}
        verdict = {m: d["int8"][m] <= d["off"][m] + self_pair[m] for m in self_pair}
        out["cells"][str(chunk)] = {"off": d["off"], "int8": d["int8"], "per_metric_pass": verdict,
                                    "pass": all(verdict.values())}
        ok &= all(verdict.values())
    out["pass"] = ok
    print(json.dumps(out, indent=1))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
