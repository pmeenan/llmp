#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Applies prereg.json's greedy rule to a bench.py batch result (README.md section 4).

    greedy_rule.py BENCH.json [--margin NATS]

Every request of every cell, and of the same4 and permuted contamination runs, must equal its
solo run or part at a step whose solo top-1 minus top-2 margin is below the margin (default:
prereg.json's greedy_margin_nats). Prints the per-cell counts and the largest parting margin;
exits 1 if any request breaks the rule.
"""
import argparse
import json
import pathlib

here = pathlib.Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("bench")
p.add_argument("--margin", type=float)
args = p.parse_args()
margin = args.margin or json.loads((here / "../m35-qwen38-27b/prereg.json").read_text())["bounds"]["near_tie_margin_nats"]
r = json.loads(pathlib.Path(args.bench).read_text())["result"]
bad = 0
largest = 0.0
def ok(g):
    global largest
    if g["equal"]:
        return True
    m = g["solo_margin"]
    if m is not None:
        largest = max(largest, m)
    return m is not None and m < margin
for c in r["cells"]:
    parted = [g for g in c["greedy"] if not g["equal"]]
    fails = [g for g in c["greedy"] if not ok(g)]
    bad += len(fails)
    print(f"C{c['cell']}: {c['decode_tok_s']:.2f} tok/s, equal {len(c['greedy']) - len(parted)}, parted {len(parted)}, rule breaks {len(fails)}")
k = r.get("contamination")
if k:
    s = [ok(g) for g in k["same4"]["requests"]]
    pm = [ok(g) for run in k["permuted"]["runs"] for g in run["requests"]]
    bad += s.count(False) + pm.count(False)
    print(f"same4: identical to each other {k['same4']['identical']}, rule breaks {s.count(False)}")
    print(f"permuted: same output in every order per prompt {k['permuted']['same_in_every_order']}, rule breaks {pm.count(False)}")
print(f"largest parting margin {largest:.3f} against {margin}; rule breaks {bad}")
raise SystemExit(1 if bad else 0)
