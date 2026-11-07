#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J2's medians and the rules of prereg-j2.json (README.md).

    summarize.py cap OUT...       job.sh cap's arms (OUT/r<N>-<k>/prefill.json; the runs of
                                  one candidate pooled): per candidate the median wave TTFT
                                  per cell, the geometric mean over cells and the choice
    summarize.py prefill OUT...   job.sh speed's prefill.py rows, alone against joined
    summarize.py c1 OUT...        job.sh speed's c1gate.py
    summarize.py chat OUT...      job.sh speed's bench.py batch; greedy agreement printed only
Prints JSON; exit 1 when a rule fails. The prefill and c1 rules are J1c's
(../m35-j1c-qwen35-joined-adopt/summarize.py); the chat rule is J1c's without
its greedy-agreement gate (AGENTS.md rule 11).
"""
import json
import math
import pathlib
import statistics
import sys

NOISE_WALL, NOISE_DECODE, NOISE_C1, CAP_BAND = 1.05, 0.95, 1.03, 1.03


def arms_of(outs, name, arms=("alone", "joined")):
    for out in outs:
        for arm in arms:
            path = pathlib.Path(out) / arm / name
            if path.exists():
                yield arm, json.loads(path.read_text())


def cap(outs):
    runs = {}
    for out in outs:
        for path in sorted(pathlib.Path(out).glob("r*/prefill.json")):
            arm = path.parent.name.split("-")[0]
            for row in json.loads(path.read_text())["rows"]:
                runs.setdefault(int(arm[1:]), {}).setdefault(
                    (row["length"], row["cell"]), []).append(row["ttft"]["max_s"])
    table = {}
    for rows, cells in runs.items():
        medians = {f"{l}x{c}": statistics.median(v) for (l, c), v in sorted(cells.items())}
        table[rows] = {"cells": medians, "runs": min(len(v) for v in cells.values()),
                       "geomean_s": math.exp(statistics.mean(math.log(v)
                                                             for v in medians.values()))}
    best = min(t["geomean_s"] for t in table.values())
    widest = lambda r: math.inf if r == 0 else r  # noqa: E731
    within = [r for r, t in table.items() if t["geomean_s"] <= CAP_BAND * best]
    choice = max(within, key=widest)
    for r, t in table.items():
        t["ratio_to_best"] = round(t["geomean_s"] / best, 4)
    print(json.dumps({"candidates": table, "choice": choice}, indent=1))
    return 0


def prefill(outs):
    data = {}
    for arm, doc in arms_of(outs, "prefill.json"):
        for row in doc["rows"]:
            data.setdefault((row["length"], row["cell"]), {}).setdefault(arm, []).append(row)
    table, ok = [], True
    for (length, cell), arms in sorted(data.items()):
        entry = {"length": length, "cell": cell}
        for arm, rows in arms.items():
            entry[arm] = {"runs": len(rows),
                          "ttft_wave_s": statistics.median(r["ttft"]["max_s"] for r in rows),
                          "ttft_mean_s": statistics.median(r["ttft"]["mean_s"] for r in rows),
                          "e2e_wave_s": statistics.median(r["e2e"]["max_s"] for r in rows),
                          "prefill_tok_s": statistics.median(r["prefill_tok_s"] for r in rows)}
        for metric in ("ttft_wave_s", "e2e_wave_s", "ttft_mean_s"):
            ratio = entry["joined"][metric] / entry["alone"][metric]
            entry[f"{metric}_ratio"] = round(ratio, 4)
            if metric != "ttft_mean_s" and ratio > NOISE_WALL:
                ok = False
        table.append(entry)
    print(json.dumps({"cells": table, "pass": ok}, indent=1))
    return 0 if ok else 1


def chat(outs):
    by = {}
    for arm, doc in arms_of(outs, "bench.json"):
        for row in doc["result"]["cells"]:
            by.setdefault(row["cell"], {}).setdefault(arm, []).append(row)
    table, ok = {}, True
    for cell, arms in sorted(by.items()):
        entry = {}
        for arm, rows in arms.items():
            entry[arm] = {"runs": len(rows),
                          "decode_tok_s": statistics.median(r["decode_tok_s"] for r in rows),
                          "prefill_wall_s": statistics.median(r["prefill_wall_s"] for r in rows),
                          "greedy_equal_solo_runs": sum(r["greedy_ok"] for r in rows)}
        entry["decode_ratio"] = entry["joined"]["decode_tok_s"] / entry["alone"]["decode_tok_s"]
        entry["prefill_wall_ratio"] = (entry["joined"]["prefill_wall_s"]
                                       / entry["alone"]["prefill_wall_s"])
        passed = entry["decode_ratio"] >= NOISE_DECODE
        if cell != 1:  # C1's bench prefill wall is reported, not gated (c1_rule)
            passed = passed and entry["prefill_wall_ratio"] <= NOISE_WALL
        entry["pass"] = passed
        ok &= passed
        table[cell] = entry
    print(json.dumps({"cells": table, "pass": ok}, indent=1))
    return 0 if ok else 1


def c1(outs):
    per = {"alone": [], "joined": []}
    cold = {"alone": [], "joined": []}
    for arm, doc in arms_of(outs, "c1.json"):
        per[arm].append(doc["median_s"])
        cold[arm].append(doc["cold_first_s"])
    result = {arm: {"jobs": len(v), "median_s": statistics.median(v), "per_job": v,
                    "cold_first_median_s": statistics.median(cold[arm])}
              for arm, v in per.items()}
    result["ratio"] = result["joined"]["median_s"] / result["alone"]["median_s"]
    result["pass"] = result["ratio"] <= NOISE_C1
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.exit({"cap": cap, "prefill": prefill, "chat": chat, "c1": c1}[mode](rest))
