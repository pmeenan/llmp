<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# K2 + I2D256: 4-query-head flash-attention tiles (M3.5, 2026-11-14)

**What changed.** Before this slice, a query-head group of 3 or 4 had no
grouped tensor-core tile:

- Gemma 4 E4B's D512 layers (8 query heads over 2 KV heads) decomposed into
  products and `soft_max`.
- Its D256 layers, and Qwen3.5-9B's and Clef-Flash's (16 over 4), ran GGML's
  vector kernel at every row count.
- Llama 3.2 1B's D64 (32 over 8) ran `mma_common` with one query head a tile.

This slice adds the tiles that upstream's `switch_ncols2` uses for that ratio
(`ncols2 = 4`):

- **The instances** (`src/kernels/ggml/fattn_mma_group4.cu`, unchanged GGML
  code, MIT AND Apache-2.0): D64 at 8 and 16 query columns; D128, D256 and
  D512 at 2, 4, 8 and 16.
- **The planners.** `PlanFlashAttnMmaGroup` handles D256 and D512, and
  `PlanFlashAttnMmaCommon` handles D64 and D128 at a ratio of 3 or 4. The
  column choice is upstream's `switch_ncols1`. `ntiles_z` is the ratio over
  the tile, rounded up, as in `launch_fattn`.
- **The checks.** `CheckFlashAttnMmaGroup` and `AcceptsAttentionMma` take
  groups above 2. They refuse the cases these kernels cannot run, so those
  nodes decompose as before:
  - F16 Q (only the 8-head D512 cases have that copy);
  - sinks without a whole tile of heads;
  - the wide sparse gather (`AcceptsWideAttention` now needs a group above 4).
- **Lowering.** `lower.cc` sends D256 at 3 or 4 heads a KV head to the MMA
  kernel. It keeps the vector kernel where the device prefers it, which is
  one row on Ada and later, as upstream's `get_best_fattn_kernel` does.
- **Sizing.** The combine buffer and the refusal at `smpbo` come from the
  existing `MmaShape` path, which uses patch 0022's
  `llmp_fattn_mma_combine_bytes`.
- **No GGML patch is needed.**

Pre-registration: [prereg.json](prereg.json), then
[prereg-regate.json](prereg-regate.json) (see section 1). Old arm: main
`2d21278a`, a spark-native refbuild (its benchmark built with this slice's
cases, `llmp-wt/k2-old`). New arm: this slice. Host: `spark` (GB10).

## 1. Operator level against FP64

Tool: `benchmarks/attention_precision.cc precision` at 32,768 and 131,072
cells, 64 rows; judged by [judge.py](judge.py). Results are in
[results/prec-old.jsonl](results/prec-old.jsonl) and
[results/prec-new.jsonl](results/prec-new.jsonl) (job `k2-op`).

- **Flat and sharp data pass** prereg.json's rule for every case: within 1.10
  times the old arm's error, or within twice the F16-operand floor (G4's
  diagnostic rule).
- **Coherent data fails the rule as written** in 12 cells. Examples:
  - q35-d256-gqa4 at 131K: 2.38e-4, against a floor of 1.7e-6 and 1.8e-7 in
    the old arm;
  - e4b-d512-gqa4 at 131K: 1.19e-4 against 5.3e-6 in the old arm.

  The old paths keep Q and P in F32. The vector kernel and the decomposition
  measure 1e-7 to 7e-6, while every MMA tile rounds Q and P to F16. The
  unchanged 8-head control on main (clef-d256-gqa6) sits at the same
  1.0e-4/4.0e-4 against a floor of 1.7e-6 to 3.2e-6. G4 had already excluded
  coherent data from its rule because that floor is unrealistically small.
- **Llama 3.2 1B's D64 changes like for like.** Both arms run MMA, and the
  4-head tiles' coherent error is 1.7 times the 1-head tiles' (2.4e-4
  against 1.4e-4 at 131K). It is the same level as D128's 8-head tiles on
  main (2.4e-4).

So prereg.json's operator verdict is **failed** and is reported as such, not
rewritten. Under rule 11 (gates measure quality, not agreement), its "1.10 ×
old" arm measured agreement with a different arithmetic. The slice was
therefore re-gated on model quality against independent references, with the
bounds in [prereg-regate.json](prereg-regate.json), written before the
Clef-Flash, drafter and speed runs. Section 2 has the results.

Operator speed ([results/speed-*.jsonl](results/), median of 7). Each row
is old → new, with new/old in parentheses:

| Case | 512 rows at 32K | 4 rows at 32K | 1 row at 32K |
| --- | --- | --- | --- |
| E4B D256 8/2 | vec 35.7 → 2.23 ms (0.063) | 0.364 → 0.293 (0.81) | vec, unchanged |
| E4B D512 8/2 | decomposed 59.9 → 7.40 ms (0.124) | 6.43 → 0.574 (0.089) | 7.50 → 0.580 (0.077) |
| Qwen3.5/Clef-Flash D256 16/4 | vec 71.6 → 5.32 ms (0.074) | 0.722 → 0.565 (0.78) | vec, unchanged |
| D256/D512 at 6/2 (group 3) | 0.083 / 0.162 | 1.00 / 0.100 | vec / 0.090 |
| Llama D64 32/8 | 11.0 → 2.60 ms (0.236) | vector kernel, unchanged | unchanged |
| D128 32/8 | 14.0 → 4.68 ms (0.334) | 0.41 | vector kernel, unchanged |

Every cell is within D-085's 1.10. The worst is 1.014: group 3 at 4 rows.

## 2. Model quality (re-gate)

- **Gemma 4 E4B Q8_0** (`b1d9b230…`): the [F16 slice's gate](../m35-f16-gemma4-e4b/)
  against all five llama.cpp geometries, with unchanged bounds, passes in both
  phases (job `k2-fam2`; reports in [results/e4b-quality/](results/e4b-quality/)).

  | Phase | Targets | PPL Δ against llama.cpp | Mean \|ΔNLL\| | Hard mismatches |
  | --- | --- | --- | --- | --- |
  | short | 1,023 | −1.50% to +0.69% | 0.117–0.170 | 4–18 |
  | depth | 9,215 | −0.67% to +0.60% | 0.091–0.099 | 20–30 |

- **Llama 3.2 1B Q8_0** (`speed_gate.py quality`, the 923-target passage,
  job `k2-fam`): passage NLL 4.258368. llama.cpp v0.6.0 records 4.258337
  (model-support.md), so new is 0.00003 from it. Old is 4.259807, 0.00147
  from it. Closer to the independent reference, so it passes.
- **Clef-Flash** BF16, Q4_K_M and Q8_0, text and images, against upstream
  and llama.cpp at their recorded bounds; **the Qwen3.8-27B DFlash2
  drafter**, whose D128 32/8 attention also takes the new tiles; Llama's
  serving profiles; and E4B's KV-shared verify: all pass (job `k2-check2`):
  - `DecisionServingGpu`, `Qwen38Dflash2GoldenGpu`, `DenseDecoderServingGpu`,
    `DensePromptPublicationGpu` and `KvSharedVerifyEquivalenceGpu`: 5 of 5
    passed, 0 skipped.
  - This run was before the capability tightening. That change touches only
    sinks and sparse cases at groups 3 and 4, which none of these models
    have.
- No frozen v1 pin covers these families, so none moved.

## 3. Speed

**E4B Q8_0.** [results/e4b-speed.txt](results/e4b-speed.txt) uses
`gate.sh speed` and `gate.sh batch`, with arms ordered old, new, new, old
(medians, job `k2-speed`):

| Cell | old | new | new/old | llama.cpp (F16 report) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill tok/s | 3,946 | 6,592 | 1.67 | 4,115 |
| 32K prefill tok/s | 2,612 | 6,132 | 2.35 | 3,663 |
| 8K decode tok/s | 30.0 | 39.6 | 1.32 | — |
| 32K decode tok/s | 12.6 | 35.5 | 2.83 | 31.0 |
| C1 / C2 / C4 decode tok/s (1,024-ID prompts) | 37.2 / 65.1 / 103.6 | 38.5 / 64.8 / 104.0 | 1.04 / 1.00 / 1.00 | 33.6 / 61.7 / 114.2 |

- The greedy records match the old arm: C1 to C4 exact; C8 and C12 within
  the 0.5-nat rule.
- **K2's criterion is met.** E4B is now faster than llama.cpp's recorded
  numbers at 8K and 32K. C4 is −8.9% against them, inside 10%: decode at
  1,024 IDs is not attention-bound, and its one-row D256 steps stay on the
  vector kernel.
- The llama.cpp column is the F16 report's 2026-11 measurement, not re-run
  here.

**Llama 3.2 1B Q8_0.** `speed_gate.py --family llama32`, 2 ABBA blocks
against the main refbuild
([results/llama32-verdict.txt](results/llama32-verdict.txt)):

- Prefill time −15.3% (C1) and −15.5% (C4).
- Decode unchanged: −0.08% (C1) and −0.53% (C4).
- Wall tok/s +5.6% (C1) and +8.4% (C4).

That passes D-085. The 1% matched gate's verdict is INCOMPLETE at 2 blocks;
it is not this slice's gate.

**Not measured end to end:**

- Clef-Flash's decision-record latencies.
- The DFlash2 drafter's speed.
- Qwen3.5-9B, which is not served.

Their attention shapes are the operator rows above: 0.074 and 0.33 of the old
time at 512 rows.

## 4. Unit tests and the secondary GPU

`ggml_ext_ops_test` gained cases against an FP64 reference:

- D256 and D512 at a group of 4 and of 3, including a partial head tile;
- D256 at a group of 6, a partial 8-head tile;
- decode, 2 rows (D512's DV split), 3, 7, 20, 33 and 37 rows (partial query
  tiles);
- D512 group 4 with sinks;
- the refusals of F16 Q and the wide gather;
- D64 and D128 at 32 over 8 and 24 over 8, the common-head path.

The check test covers the sinks refusal at a group of 3.
`ggml_lower_gemma4_test` covers the capability: groups 3 and 4 accepted;
1 and 2 refused; sinks and sparse refused at group 3/4; the wide gather
only above 4.

- **spark:** jobs `k2-build1` and `k2-check3`, 14 of 14 passed.
- **RTX 3080 Ti, sm_86** (workstation, under hostlock): the same tests, 10
  of 10 passed.
  - `GemmaLocalAttentionPreservesIndependentRingMasksAndPlansScratch` is
    labelled `gpu` (GB10 only). It fails its `FlashAttnVec256Selected`
    expectation on sm_86, which is device policy and was so before this
    slice.

## Files

- [prereg.json](prereg.json), [prereg-regate.json](prereg-regate.json): the
  bounds and the decision tree.
- [judge.py](judge.py): the operator judge.
- [e4b_speed.py](e4b_speed.py): the E4B speed summary.
- [results/](results/): the operator JSONL, the E4B compare reports and the
  speed summaries.
