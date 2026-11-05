#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive the F2q quality-gate bounds for native NVFP4 from existing dumps (README.md, section 10).

    derive_nvfp4_quality.py --data DIR --out bounds-short-nvfp4-quality.json

Truth: DIR/reference-short-bf16.jsonl (transformers, BF16). Reference NVFP4: DIR/reference-short-nvfp4-b{256,512,1024}.jsonl
(vLLM v0.33.0, --kv-cache-dtype bfloat16, three prefill chunk sizes). Each bound is
    (worst of the reference NVFP4 dumps' distance to the truth)  +  (worst of vLLM's 6 ordered self-pairs),
rounded up (hard: integer; mean |dNLL|: 3 places; |PPL change| %: 2 places). Nothing is multiplied.
"""
import argparse, itertools, json, math, pathlib, sys

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "reference"))
import logits  # noqa: E402

NEAR = 0.5


def up(x, places):
    f = 10 ** places
    return math.ceil(x * f - 1e-9) / f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    truth = logits.Dump(str(a.data / "reference-short-bf16.jsonl"))
    names = ["b256", "b512", "b1024"]
    vl = {n: logits.Dump(str(a.data / f"reference-short-nvfp4-{n}.jsonl")) for n in names}
    keep = ("ppl_delta_pct", "mean_abs_nll_diff", "hard_mismatches", "near_tie_mismatches", "top1_agreement")
    dist = {n: {k: logits.compare(vl[n], truth, NEAR)[k] for k in keep} for n in names}
    selfp = {f"{x}-vs-{y}": {k: logits.compare(vl[x], vl[y], NEAR)[k] for k in keep}
             for x, y in itertools.permutations(names, 2)}
    d_hard = max(v["hard_mismatches"] for v in dist.values())
    d_mean = max(v["mean_abs_nll_diff"] for v in dist.values())
    d_ppl = max(abs(v["ppl_delta_pct"]) for v in dist.values())
    s_hard = max(v["hard_mismatches"] for v in selfp.values())
    s_mean = max(v["mean_abs_nll_diff"] for v in selfp.values())
    s_ppl = max(abs(v["ppl_delta_pct"]) for v in selfp.values())
    bounds = {"expected_targets": 1023, "near_tie": NEAR,
              "max_hard_mismatches": d_hard + s_hard,
              "max_abs_ppl_delta_pct": up(d_ppl + s_ppl, 2),
              "max_mean_abs_nll_diff": up(d_mean + s_mean, 3)}
    note = ("F2q quality gate, native NVFP4 against the BF16 truth (transformers, BF16), written before any new native run. "
            "Each bound = worst vLLM-NVFP4 (bf16 KV; chunks 256/512/1024) distance to the truth + vLLM's worst self-pair. "
            f"distance worst: hard {d_hard}, mean {d_mean:.5f}, |PPL| {d_ppl:.4f}%; self worst: hard {s_hard}, mean {s_mean:.5f}, |PPL| {s_ppl:.4f}%. "
            "Derived by derive_nvfp4_quality.py from existing dumps.")
    a.out.write_text(json.dumps({"format": "llmp-logit-bounds/1", "note": note, "bounds": bounds}, indent=1) + "\n")
    print(json.dumps({"distance": dist, "self": selfp, "bounds": bounds}, indent=1))


if __name__ == "__main__":
    main()
