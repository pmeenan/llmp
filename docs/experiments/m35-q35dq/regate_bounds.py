#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Q35-DQ : main's own spread against the truth (prereg.json), and the new tree's verdict.

    regate_bounds.py bounds  --logits tools/reference --truth T.jsonl --out bounds.json MAIN-DUMPS...
    regate_bounds.py verdict --logits tools/reference --truth T.jsonl --bounds bounds.json --report R.json DUMPS...

Per statistic (mean |dNLL|, hard mismatches at 0.5 nats, |PPL change %|) over main's runs against the
truth: bound = max + (max - min). `verdict` lists every dump (main-* informative, new-* governing) and
passes the new runs that are within every bound. `bounds` refuses to overwrite.
"""
import argparse
import json
import math
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument("mode", choices=("bounds", "verdict"))
p.add_argument("--logits", required=True)
p.add_argument("--truth", required=True)
p.add_argument("--out")
p.add_argument("--bounds")
p.add_argument("--report")
p.add_argument("dumps", nargs="+")
a = p.parse_args()
sys.path.insert(0, a.logits)
import logits  # noqa: E402

truth = logits.Dump(a.truth)
KEYS = ("mean_abs_nll_diff", "hard_mismatches", "ppl_delta_pct")


def stats(path):
    r = logits.compare(logits.Dump(path), truth, 0.5)
    return {"targets": r["targets"], "mean_abs_nll_diff": r["mean_abs_nll_diff"],
            "hard_mismatches": r["hard_mismatches"], "abs_ppl_delta_pct": abs(r["ppl_delta_pct"]),
            "ppl_delta_pct": r["ppl_delta_pct"]}


runs = {pathlib.Path(d).stem: stats(d) for d in a.dumps}
if a.mode == "bounds":
    target = pathlib.Path(a.out)
    if target.exists():
        raise SystemExit(f"{target} exists: bounds are never rewritten")
    main = [v for k, v in runs.items() if k.startswith("main-")]
    assert len(main) >= 8, f"main's runs (at least eight), got {len(main)}"

    def b(key):
        v = [r[key] for r in main]
        return max(v) + (max(v) - min(v))
    bounds = {"expected_targets": main[0]["targets"], "near_tie": 0.5,
              "max_hard_mismatches": int(math.ceil(b("hard_mismatches"))),
              "max_abs_ppl_delta_pct": math.ceil(b("abs_ppl_delta_pct") * 1e4) / 1e4,
              "max_mean_abs_nll_diff": math.ceil(b("mean_abs_nll_diff") * 1e4) / 1e4}
    note = "Q35-DQ main spread: " + "; ".join(
        f"{k} {r['mean_abs_nll_diff']:.5f}/{r['hard_mismatches']}/{r['ppl_delta_pct']:+.3f}%" for k, r in runs.items())
    target.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
    pathlib.Path(f"{target}.license").write_text(
        "SPDX-FileCopyrightText: 2026 llmpalooza contributors\nSPDX-License-Identifier: Apache-2.0\n")
    print(bounds)
    print(note)
else:
    bounds = json.loads(pathlib.Path(a.bounds).read_text())["bounds"]
    ok = True
    for name, r in runs.items():
        over = [k for k, lim in (("mean_abs_nll_diff", bounds["max_mean_abs_nll_diff"]),
                                 ("hard_mismatches", bounds["max_hard_mismatches"]),
                                 ("abs_ppl_delta_pct", bounds["max_abs_ppl_delta_pct"])) if r[k] > lim]
        r["over"] = over
        if name.startswith("new-") and over:
            ok = False
        print(f"{name:14s} {r['mean_abs_nll_diff']:.5f} {r['hard_mismatches']:5d} {r['ppl_delta_pct']:+.4f}%"
              f"  {'OVER ' + ','.join(over) if over else 'within'}")
    print("bounds", bounds)
    print("VERDICT", "PASS" if ok else "FAIL")
    pathlib.Path(a.report).write_text(json.dumps({"bounds": bounds, "runs": runs, "pass": ok}, indent=1) + "\n")
    sys.exit(0 if ok else 1)
