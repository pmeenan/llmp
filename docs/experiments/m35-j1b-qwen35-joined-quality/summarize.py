#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice J1b's medians and the speed rules of prereg-j1b.json (README.md).

    summarize.py prefill JOB_OUT...   prefill.py's rows over the jobs given (each
                                      OUT/<arm>/prefill.json): per (L, C) and arm the
                                      median of the jobs' wave TTFT, wave end-to-end,
                                      mean TTFT, mean end-to-end and prefill tok/s;
                                      joined / alone and the gain/regression verdicts
    summarize.py chat ALONE_OUT JOINED_OUT
                                      bench.py batch per arm (each OUT/<arm>/bench.json,
                                      one job an arm or both in one): per cell the median
                                      of five aggregate decode tok/s and prefill walls;
                                      joined / alone, greedy_ok of every joined run
Prints JSON; exit 1 when a regression rule fails.
"""
import json
import pathlib
import statistics
import sys

GAIN, REGRESSION, DECODE_FLOOR = 0.95, 1.10, 0.90


def prefill(outs):
    data = {}
    for out in outs:
        for arm in ("alone", "joined"):
            path = pathlib.Path(out) / arm / "prefill.json"
            for row in json.loads(path.read_text())["rows"]:
                cell = data.setdefault((row["length"], row["cell"]), {}).setdefault(arm, [])
                cell.append(row)
    table, ok, gains = [], True, []
    for (length, cell), arms in sorted(data.items()):
        entry = {"length": length, "cell": cell}
        for arm, rows in arms.items():
            entry[arm] = {
                "runs": len(rows),
                "ttft_wave_s": statistics.median(r["ttft"]["max_s"] for r in rows),
                "ttft_mean_s": statistics.median(r["ttft"]["mean_s"] for r in rows),
                "prefill_tok_s": statistics.median(r["prefill_tok_s"] for r in rows)}
            if all("e2e" in r for r in rows):
                entry[arm]["e2e_wave_s"] = statistics.median(r["e2e"]["max_s"] for r in rows)
                entry[arm]["e2e_mean_s"] = statistics.median(r["e2e"]["mean_s"] for r in rows)
        for metric in ("ttft_wave_s", "e2e_wave_s", "ttft_mean_s", "e2e_mean_s"):
            if metric in entry.get("alone", {}) and metric in entry.get("joined", {}):
                ratio = entry["joined"][metric] / entry["alone"][metric]
                entry[f"{metric}_ratio"] = ratio
                if metric in ("ttft_wave_s", "e2e_wave_s"):  # governing (prereg)
                    if ratio > REGRESSION:
                        ok = False
                    if ratio <= GAIN:
                        gains.append(f"L{length} C{cell} {metric} {ratio:.3f}")
        table.append(entry)
    print(json.dumps({"cells": table, "gains": gains, "no_regression": ok}, indent=1))
    return 0 if ok else 1


def chat(outs):
    medians, ok = {}, True
    for arm, out in zip(("alone", "joined"), outs):
        cells = json.loads((pathlib.Path(out) / arm / "bench.json").read_text())["result"]["cells"]
        by = {}
        for row in cells:
            by.setdefault(row["cell"], []).append(row)
        medians[arm] = {c: {"runs": len(rows),
                            "decode_tok_s": statistics.median(r["decode_tok_s"] for r in rows),
                            "prefill_wall_s": statistics.median(r["prefill_wall_s"] for r in rows),
                            "greedy_ok": all(r["greedy_ok"] for r in rows)}
                        for c, rows in sorted(by.items())}
    table = {}
    for c, joined in medians["joined"].items():
        alone = medians["alone"][c]
        ratio = joined["decode_tok_s"] / alone["decode_tok_s"]
        passed = ratio >= DECODE_FLOOR and joined["greedy_ok"]
        ok &= passed
        table[c] = {"alone": alone, "joined": joined, "decode_ratio": ratio,
                    "prefill_wall_ratio": joined["prefill_wall_s"] / alone["prefill_wall_s"],
                    "pass": passed}
    print(json.dumps({"cells": table, "pass": ok}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(prefill(sys.argv[2:]) if sys.argv[1] == "prefill" else chat(sys.argv[2:4]))
