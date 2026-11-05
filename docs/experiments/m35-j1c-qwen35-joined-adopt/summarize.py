#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1c's medians and the rules of prereg-j1c.json (README.md).

    summarize.py prefill OUT...        prefill.py's rows (OUT/<arm>/prefill.json) over the jobs
    summarize.py chat OUT...           bench.py batch (OUT/<arm>/bench.json), runs pooled per arm
    summarize.py c1 OUT...             c1gate.py (OUT/<arm>/c1.json)
    summarize.py dec LOG...            DecisionServingGpu job logs (job.sh dec): per test and arm
                                       the 'one batch of 4' seconds; the arm is the log's
                                       'arm: prompts ...' line, or joined (the default) without one
Prints JSON; exit 1 when a rule fails.
"""
import json
import pathlib
import re
import statistics
import sys

NOISE_WALL, NOISE_DECODE, NOISE_C1 = 1.05, 0.95, 1.03


def arms_of(outs, name):
    for out in outs:
        for arm in ("alone", "joined"):
            path = pathlib.Path(out) / arm / name
            if path.exists():
                yield arm, json.loads(path.read_text())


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
                          "greedy_ok": all(r["greedy_ok"] for r in rows)}
        entry["decode_ratio"] = entry["joined"]["decode_tok_s"] / entry["alone"]["decode_tok_s"]
        entry["prefill_wall_ratio"] = (entry["joined"]["prefill_wall_s"]
                                       / entry["alone"]["prefill_wall_s"])
        passed = entry["decode_ratio"] >= NOISE_DECODE and entry["joined"]["greedy_ok"]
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


def dec(logs):
    pattern = re.compile(r"one batch of 4 ([0-9.]+) s")
    runs = {}
    for log in logs:
        text = pathlib.Path(log).read_text(errors="replace")
        # One log holds one or two `job.sh dec` invocations (a Flash pair); split at each
        # invocation's prereg hash line.
        for part in re.split(r"\n(?=[0-9a-f]{64}  \S*prereg-j1c\.json)", text):
            arm = "alone" if "arm: prompts alone" in part else "joined"
            test = None
            for line in part.splitlines():
                m = re.search(r"\[ RUN      \] (DecisionServingGpu\.\w+)", line)
                if m:
                    test = m.group(1)
                b = pattern.search(line)
                if b and test:
                    runs.setdefault(test, {}).setdefault(arm, []).append(float(b.group(1)))
    table, ok = {}, True
    for test, arms in sorted(runs.items()):
        if "alone" not in arms or "joined" not in arms:
            continue
        alone, joined = statistics.median(arms["alone"]), statistics.median(arms["joined"])
        table[test] = {"alone_s": alone, "joined_s": joined, "runs": {a: len(v) for a, v in arms.items()},
                       "ratio": joined / alone}
        ok &= joined / alone <= NOISE_WALL
    print(json.dumps({"tests": table, "pass": ok}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    sys.exit({"prefill": prefill, "chat": chat, "c1": c1, "dec": dec}[mode](rest))
