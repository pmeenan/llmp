#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Slice P1c's bounds (prereg.json's bounds_rule), from the references alone.

Per arm and case: twice the reference's own largest per-option probability
difference between any two of its runs on that case, floor 1e-3.

- An upstream arm (ARM/golden/clef_decision_golden.json): its modes bf16,
  bf16_batched, bf16_order and, where present, fp32.
- A llama.cpp arm (ARM/golden/variance-v3.json, clef_gguf_golden.py's `variance`
  over fa-on, fa-off, mmcpu and host): its per_case worst pair.

Usage: bounds.py OUT ARM... (each ARM a directory here; OUT bounds.json).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

FLOOR = 1e-3


def softmax(logits):
    import math
    top = max(logits)
    e = [math.exp(x - top) for x in logits]
    s = sum(e)
    return [x / s for x in e]


def upstream(arm):
    doc = json.loads((arm / "golden" / "clef_decision_golden.json").read_text())
    modes = [m for m in ("bf16", "bf16_batched", "bf16_order", "fp32")
             if f"logits_{m}" in doc["cases"][0]["questions"][0]]
    per_case = {}
    for c, case in enumerate(doc["cases"]):
        worst = 0.0
        for q in case["questions"]:
            probs = {m: softmax(q[f"logits_{m}"]) for m in modes}
            for a, b in combinations(modes, 2):
                worst = max(worst, max(abs(x - y) for x, y in zip(probs[a], probs[b])))
        per_case[c] = worst
    return {"reference": f"upstream modes {', '.join(modes)}; truth {doc['truth']}",
            "spread": per_case}


def llamacpp(arm):
    doc = json.loads((arm / "golden" / "variance-v3.json").read_text())
    return {"reference": f"llama.cpp runs {', '.join(doc['runs'])}",
            "spread": {int(c): v for c, v in doc["per_case"].items()}}


def main():
    out, arms = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    result = {"format": "llmp-p1c-bounds/1",
              "rule": "per case: max(2 x the reference's own largest per-option difference "
                      "between two of its runs, 1e-3) (prereg.json)"}
    for arm in arms:
        found = upstream(arm) if (arm / "golden" / "clef_decision_golden.json").exists() \
            else llamacpp(arm)
        per_case = {str(c): max(2 * v, FLOOR) for c, v in sorted(found["spread"].items())}
        result[arm.name] = {"reference": found["reference"],
                            "spread": {str(c): v for c, v in sorted(found["spread"].items())},
                            "per_case_abs": per_case,
                            "probability_abs": max(per_case.values()),
                            "batched_abs": max(per_case.values())}
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v.get("per_case_abs") for k, v in result.items()
                      if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
