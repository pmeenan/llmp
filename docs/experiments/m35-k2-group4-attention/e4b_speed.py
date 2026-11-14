# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""K2's E4B speed summary: medians of the old and new arms' bench.json (ABBA runs).

  e4b_speed.py DATA   (DATA holds k2-speed-{old,new}{1,2}/ and k2-batch-{old,new}{1,2}/)
"""
import json
import pathlib
import statistics
import sys

data = pathlib.Path(sys.argv[1])


def runs(prefix, label):
    return [json.loads((data / f"{prefix}-{label}{i}" / "bench.json").read_text()) for i in (1, 2)]


def speed(label):
    cells = {}
    for b in runs("k2-speed", label):
        for r in b["result"]:
            for metric in ("prefill_tok_s", "decode_tok_s"):
                cells.setdefault((r["depth"], metric), []).append(r[metric])
    return {k: statistics.median(v) for k, v in cells.items()}


def batch(label):
    cells = {}
    for b in runs("k2-batch", label):
        for r in b["result"]["cells"]:
            if not all(g["equal"] or g["parts_at"] is not None for g in r["greedy"]):
                raise KeyError(f"greedy record C{r['cell']}")
            cells.setdefault((f"C{r['cell']}", "aggregate_decode_tok_s"), []).append(r["decode_tok_s"])
            cells.setdefault((f"C{r['cell']}", "greedy_ok"), []).append(float(r["greedy_ok"]))
    return {k: statistics.median(v) for k, v in cells.items()}


ok = True
for kind in (speed, batch):
    try:
        old, new = kind("old"), kind("new")
    except (KeyError, FileNotFoundError) as e:
        print(kind.__name__, "unreadable:", e)
        ok = False
        continue
    for key in sorted(old, key=str):
        ratio = new[key] / old[key]
        good = ratio >= 1 / 1.10
        ok &= good
        print(f"{'pass' if good else 'FAIL'} {key[0]!s:6} {key[1]:24} old {old[key]:9.1f} new {new[key]:9.1f} new/old {ratio:.3f}")
sys.exit(0 if ok else 1)
