#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D2f-2d's speed tables from bench.py's outputs under OUT (prereg.json, prereg-addendum2.json).

    summarize.py OUT [--json SUMMARY.json]

Runs are named PREFIX-MODEL-ARM-LETTER (PREFIX s1/s2: context 40,960; d: the default context
8,192, one start an arm): the rows of every start of an arm are pooled per depth. Per depth:
prefill and decode tok/s medians and [min, max] for main and new, new/main, the prefill pass
(>= 1.05x with ranges apart), the decode pass (>= 0.97 or ranges overlapping), peak
MemAvailable drops; ExLlamaV3's exl3-MODEL/speed-DEPTH.json prefill beside them; sw-g41-CHUNK:
the chunk sweep.
"""
import argparse, json, pathlib, re, statistics, sys


def load(path):
    return json.loads((path / "bench.json").read_text())


def stats(values):
    return {"median": round(statistics.median(values), 2), "min": round(min(values), 2),
            "max": round(max(values), 2), "n": len(values)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--json", type=pathlib.Path)
    a = p.parse_args()
    runs = {d.name: d for d in a.out.iterdir() if (d / "bench.json").is_file()}
    groups = {}
    for n in runs:
        m = re.fullmatch(r"(s1|s2|d)-(.+)-(main|new)(?:-[a-z])?", n)
        if m:
            groups.setdefault((m.group(1) == "d", m.group(2)), {}).setdefault(m.group(3), []).append(n)
    summary = {"c1": {}, "sweep": {}, "exl3": {}}
    for (default_ctx, model), arms in sorted(groups.items()):
        key = f"{model}@8192" if default_ctx else model
        rows = {arm: [r for n in names for r in load(runs[n])["result"]] for arm, names in arms.items()}
        peaks = {arm: max(load(runs[n])["peak_gib"] for n in names) for arm, names in arms.items()}
        if len(rows) < 2:
            continue
        cells = []
        for depth in sorted({r["depth"] for r in rows["main"]} | {r["depth"] for r in rows["new"]}):
            cell = {"depth": depth}
            for arm in ("main", "new"):
                rs = [r for r in rows[arm] if r["depth"] == depth]
                if rs:
                    cell[arm] = {"prefill_tok_s": stats([r["prefill_tok_s"] for r in rs]),
                                 "decode_tok_s": stats([r["decode_tok_s"] for r in rs])}
            if "main" in cell and "new" in cell:
                m, n = cell["main"], cell["new"]
                cell["prefill_x"] = round(n["prefill_tok_s"]["median"] / m["prefill_tok_s"]["median"], 3)
                cell["decode_x"] = round(n["decode_tok_s"]["median"] / m["decode_tok_s"]["median"], 3)
                cell["prefill_pass"] = cell["prefill_x"] >= 1.05 and \
                    n["prefill_tok_s"]["min"] > m["prefill_tok_s"]["max"]
                cell["decode_pass"] = cell["decode_x"] >= 0.97 or \
                    n["decode_tok_s"]["max"] >= m["decode_tok_s"]["min"]
            cells.append(cell)
        limit = max(2.0, 0.10 * peaks["main"])
        summary["c1"][key] = {"cells": cells, "peak_gib": peaks, "memory_pass": peaks["new"] - peaks["main"] <= limit}
        print(f"{key}: peak GiB main {peaks['main']:.1f} new {peaks['new']:.1f}")
        for c in cells:
            if "prefill_x" not in c:
                continue
            print(f"  {c['depth']:>6}  prefill main {c['main']['prefill_tok_s']['median']} "
                  f"[{c['main']['prefill_tok_s']['min']}-{c['main']['prefill_tok_s']['max']}] new "
                  f"{c['new']['prefill_tok_s']['median']} [{c['new']['prefill_tok_s']['min']}-"
                  f"{c['new']['prefill_tok_s']['max']}] x{c['prefill_x']} {'PASS' if c['prefill_pass'] else 'FAIL'}"
                  f" | decode {c['main']['decode_tok_s']['median']} -> {c['new']['decode_tok_s']['median']}"
                  f" x{c['decode_x']} {'ok' if c['decode_pass'] else 'FAIL'}")
    for n, d in sorted(runs.items()):
        m = re.fullmatch(r"sw-(.+)-(\d+)", n)
        if m:
            b = load(d)
            by = {}
            for r in b["result"]:
                by.setdefault(r["depth"], []).append(r["prefill_tok_s"])
            summary["sweep"].setdefault(m.group(1), {})[m.group(2)] = {
                str(k): stats(v) for k, v in by.items()} | {"peak_gib": b["peak_gib"]}
    for model, chunks in summary["sweep"].items():
        print(f"sweep {model}: " + ", ".join(f"{c}: {v}" for c, v in sorted(chunks.items(), key=lambda kv: int(kv[0]))))
    for d in sorted(a.out.glob("exl3-*/speed-*.json")):
        rs = json.loads(d.read_text())["result"]
        e = {"prefill_tok_s": stats([r["prefill_tok_s"] for r in rs]),
             "decode_tok_s": stats([r["decode_tok_s"] for r in rs])}
        summary["exl3"].setdefault(d.parent.name[5:], {})[d.stem[6:]] = e
        print(d.parent.name, d.stem[6:], "prefill", e["prefill_tok_s"], "decode", e["decode_tok_s"]["median"])
    if a.json:
        a.json.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
