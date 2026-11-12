#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""D3a-h's decode-path quality verdict (README.md, "D3a-h"; prereg-d3ah-quality.json).

    d3ah_quality.py baseline --truth R1 --truth-batched R2 --exact A [--json]
    d3ah_quality.py gate --prereg PREREG.json --family F --truth R1 --truth-batched R2
                         --exact A --candidate B [--report OUT.json]

Each argument is a `tools/reference/logits.py` dump (llmp-logits/1) of the same prompts
file: R1 llama.cpp with one-row batches (the truth), R2 llama.cpp with 512-row batches
(the truth's own arithmetic spread on this axis: the same weights and activations through
its batched products), A llmp-runtime's exact-F32 decode-row products, B the block32
signed-16 candidate. `baseline` prints the measured quantities the pre-registration's
bounds are computed from; `gate` recomputes them, applies the family's registered bounds
and exits 0 when every bound holds, 1 when one fails, 2 on refused input.

The quantities, over the same (document, position) targets:
  spread      mean |NLL_R2 - NLL_R1|            the truth's own spread
  exact_dist  mean |NLL_A - NLL_R1|             the exact path's distance from the truth
  cand_dist   mean |NLL_B - NLL_R1|             the candidate's distance from the truth
  cand_exact  mean |NLL_B - NLL_A|              the candidate's move from the exact path
  ppl deltas  100 (PPL_x / PPL_R1 - 1) for x in R2, A, B
  excess      cand_dist - exact_dist, with a paired bootstrap 95% interval (2,000
              resamples of targets, seed 20261112)
  hard        greedy mismatches against R1 that are not near ties (0.25 nats)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import sys

NEAR_TIE = 0.25


def load(path: str) -> tuple[dict, dict]:
    rows = {}
    header = None
    with open(path) as f:
        for line in f:
            obj = json.loads(line)
            if header is None:
                header = obj
                if header.get("format") != "llmp-logits/1":
                    raise SystemExit(f"{path}: not llmp-logits/1")
                continue
            key = (obj["document"], obj["position"])
            if key in rows:
                raise SystemExit(f"{path}: duplicate {key}")
            rows[key] = obj
    return header, rows


def mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def ppl(rows: dict, keys: list) -> float:
    return math.exp(mean([rows[k]["nll"] for k in keys]))


def hard(cand: dict, ref: dict, keys: list) -> int:
    count = 0
    for k in keys:
        a, b = cand[k]["argmax"], ref[k]["argmax"]
        if a == b:
            continue
        ref_top = dict((int(i), lp) for i, lp in ref[k]["top"])
        cand_top = dict((int(i), lp) for i, lp in cand[k]["top"])
        # A near tie when each side ranks the other's argmax within NEAR_TIE of its own top 1.
        tie = (a in ref_top and b in ref_top and ref_top[b] - ref_top[a] <= NEAR_TIE and
               a in cand_top and b in cand_top and cand_top[a] - cand_top[b] <= NEAR_TIE)
        count += 0 if tie else 1
    return count


def measure(paths: dict[str, str]) -> dict:
    dumps = {name: load(path) for name, path in paths.items()}
    prompts = {h.get("prompts_sha256") for h, _ in dumps.values()}
    if len(prompts) != 1:
        raise SystemExit("the dumps scored different prompts files")
    keysets = {frozenset(r) for _, r in dumps.values()}
    if len(keysets) != 1:
        raise SystemExit("the dumps score different targets")
    keys = sorted(next(iter(keysets)))
    for name, (_, rows) in dumps.items():
        targets = {k: rows[k]["target"] for k in keys}
        if targets != {k: dumps["truth"][1][k]["target"] for k in keys}:
            raise SystemExit(f"{name}: another target ID somewhere")
    r1 = dumps["truth"][1]
    out = {"targets": len(keys), "prompts_sha256": prompts.pop(),
           "dumps": {name: {"path": str(path), "sha256": hashlib.sha256(
               pathlib.Path(path).read_bytes()).hexdigest(), "engine": dumps[name][0].get("engine"),
               "settings": dumps[name][0].get("settings")} for name, path in paths.items()},
           "ppl": {name: ppl(rows, keys) for name, (_, rows) in dumps.items()}}
    out["ppl_delta_pct"] = {name: 100 * (out["ppl"][name] / out["ppl"]["truth"] - 1)
                            for name in dumps if name != "truth"}

    def dist(a: str, b: str) -> list[float]:
        x, y = dumps[a][1], dumps[b][1]
        return [abs(x[k]["nll"] - y[k]["nll"]) for k in keys]

    out["spread"] = mean(dist("batched", "truth"))
    out["exact_dist"] = mean(dist("exact", "truth"))
    out["hard"] = {name: hard(rows, r1, keys) for name, (_, rows) in dumps.items() if name != "truth"}
    if "candidate" in dumps:
        cd, ed = dist("candidate", "truth"), dist("exact", "truth")
        out["cand_dist"] = mean(cd)
        out["cand_exact"] = mean(dist("candidate", "exact"))
        diff = [c - e for c, e in zip(cd, ed)]
        out["excess"] = mean(diff)
        rng = random.Random(20261112)
        n = len(diff)
        boots = sorted(mean([diff[rng.randrange(n)] for _ in range(n)]) for _ in range(2000))
        out["excess_ci95"] = [boots[49], boots[1949]]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("baseline", "gate"):
        s = sub.add_parser(name)
        s.add_argument("--truth", required=True)
        s.add_argument("--truth-batched", required=True)
        s.add_argument("--exact", required=True)
        if name == "gate":
            s.add_argument("--candidate", required=True)
            s.add_argument("--prereg", required=True)
            s.add_argument("--family", required=True)
            s.add_argument("--report")
        s.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    paths = {"truth": args.truth, "batched": args.truth_batched, "exact": args.exact}
    if args.cmd == "gate":
        paths["candidate"] = args.candidate
    m = measure(paths)
    if args.cmd == "baseline":
        print(json.dumps(m, indent=1))
        return 0
    raw = pathlib.Path(args.prereg).read_bytes()
    prereg = json.loads(raw)
    bounds = prereg["families"][args.family]["bounds"]
    checks = []

    def check(name: str, value: float, limit: float) -> None:
        checks.append({"bound": name, "value": value, "limit": limit, "pass": value <= limit})

    check("max_cand_dist_excess", m["cand_dist"] - m["exact_dist"], bounds["max_cand_dist_excess"])
    check("max_cand_exact", m["cand_exact"], bounds["max_cand_exact"])
    check("max_abs_ppl_delta_pct", abs(m["ppl_delta_pct"]["candidate"]),
          bounds["max_abs_ppl_delta_pct"])
    check("max_hard", m["hard"]["candidate"], bounds["max_hard"])
    report = {"format": "llmp-d3ah-quality/1", "family": args.family,
              "prereg_sha256": hashlib.sha256(raw).hexdigest(), "measured": m, "checks": checks,
              "pass": all(c["pass"] for c in checks)}
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report if args.json else {"pass": report["pass"], "checks": checks}, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
