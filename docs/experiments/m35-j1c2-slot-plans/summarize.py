#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""The J1c follow-up's old/new comparisons and rules (prereg-j1c2.json, README.md).

    summarize.py c1 OLD NEW         c1gate.py (DIR/joined/c1.json) per arm
    summarize.py chat OLD NEW       bench.py batch (DIR/joined/bench.json), per cell
    summarize.py prefill OLD NEW    prefill.py (DIR/joined/prefill.json), per wave
    summarize.py cap DIR            K1's cap waves (DIR/<cap>-<shape>/summary.json)

Prints JSON; exit 1 when a rule fails.
"""
import json
import pathlib
import statistics
import sys

SLOWER = 1.10  # D-085's coarse rule
C1 = 1.03      # J1c's lone-prompt rule


def load(d, name):
    return json.loads((pathlib.Path(d) / "joined" / name).read_text())


def runner(d):
    final = json.loads((pathlib.Path(d) / "joined" / "final.json").read_text())["final"] or {}
    return (final.get("runner") or {}).get("shared_plans")


def c1(old, new):
    out = {}
    for arm, d in (("old", old), ("new", new)):
        doc = load(d, "c1.json")
        out[arm] = {"warm_median_s": doc["median_s"], "first_use": doc["warm_s"],
                    "first_use_median_s": statistics.median(doc["warm_s"][1:]),
                    "process_first_s": doc["cold_first_s"], "shared_plans": runner(d)}
        out[arm]["first_use_cost_s"] = out[arm]["first_use_median_s"] - doc["median_s"]
    out["warm_ratio"] = out["new"]["warm_median_s"] / out["old"]["warm_median_s"]
    out["saved_per_slot_s"] = out["old"]["first_use_cost_s"] - out["new"]["first_use_cost_s"]
    out["pass"] = out["warm_ratio"] <= C1
    return out


def chat(old, new):
    cells = {}
    for arm, d in (("old", old), ("new", new)):
        for row in load(d, "bench.json")["result"]["cells"]:
            cells.setdefault(row["cell"], {}).setdefault(arm, []).append(row)
    out, ok = {}, True
    for cell, arms in sorted(cells.items()):
        e = {arm: {"decode_tok_s": statistics.median(r["decode_tok_s"] for r in rows),
                   "wall_1tok_s": statistics.median(r["prefill_wall_s"] for r in rows),
                   "greedy_ok": all(r["greedy_ok"] for r in rows)} for arm, rows in arms.items()}
        e["decode_ratio"] = e["new"]["decode_tok_s"] / e["old"]["decode_tok_s"]
        e["wall_ratio"] = e["new"]["wall_1tok_s"] / e["old"]["wall_1tok_s"]
        e["pass"] = (e["decode_ratio"] >= 1 / SLOWER and e["wall_ratio"] <= SLOWER
                     and e["new"]["greedy_ok"])
        ok &= e["pass"]
        out[cell] = e
    return {"cells": out, "pass": ok}


def prefill(old, new):
    rows = {}
    for arm, d in (("old", old), ("new", new)):
        for r in load(d, "prefill.json")["rows"]:
            rows.setdefault((r["length"], r["cell"]), {})[arm] = r
    out, ok = [], True
    for (length, cell), arms in sorted(rows.items()):
        e = {"length": length, "cell": cell}
        for metric, key in (("ttft", "max_s"), ("e2e", "max_s")):
            o, n = arms["old"][metric][key], arms["new"][metric][key]
            e[f"{metric}_old_s"], e[f"{metric}_new_s"] = o, n
            e[f"{metric}_ratio"] = round(n / o, 4)
            ok &= n / o <= SLOWER
        out.append(e)
    return {"waves": out, "pass": ok}


def cap(d):
    walls = {}
    for path in sorted(pathlib.Path(d).glob("*/summary.json")):
        c, shape = path.parent.name.split("-")
        doc = json.loads(path.read_text())
        walls.setdefault(shape, {})[c] = {"median_s": doc["rows"][0]["median_s"],
                                          "walls": doc["rows"][0]["walls"],
                                          "counts": doc["rows"][0]["counts"]}
    ratios = {shape: w["0"]["median_s"] / w["2048"]["median_s"] for shape, w in walls.items()}
    best = min(ratios.values())
    drop = best <= 0.97 and all(r <= 1.01 for r in ratios.values())
    return {"walls": walls, "unbounded_over_2048": ratios, "drop_cap": drop}


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    result = {"c1": c1, "chat": chat, "prefill": prefill, "cap": cap}[mode](*args)
    print(json.dumps(result, indent=1))
    return 0 if result.get("pass", True) else 1


if __name__ == "__main__":
    sys.exit(main())
