<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 Acceptance Pre-Registration (M0p, D-079 / D-055 as amended 2026-12-19)

Pre-registered before executing M1, committed apart from M0b+M0d and M1 per
[D-079](../../decisions.md) on `main` commit `cdad39609`.

## Scope and D-055 amendment (owner, 2026-12-19)

Per the owner's 2026-12-19 ruling, M6 is not a full performance round: the
full 1–2 day 72-repetition p95 order-statistic matrix is reserved for
end-of-project closeout or explicit request. M6 acceptance (`M1`) instead
runs a **lean, targeted A→B→A acceptance verification** split across both
Sparks (`o1` on `spark`, `o2` on `spark-b`) at **`n = 6` repetitions** per
arm, orientation, and cache condition:

- **Floor arms (`llmp`):** `J-partial` (extent-level partial eviction, entries
  resident) and `J-spill` (extent-level partial eviction, `M_state = 0`,
  spilled to `entries/` and restored digest-checked on return).
- **Matched reference arms:** `ref-restore-matched` and `ref-recompute-matched`.
- **Orientations:** `o1` (`A = fp16`, `B = exl3`, run on `spark`) and `o2`
  (`A = exl3`, `B = fp16`, run on `spark-b`).
- **Cache conditions:** `cold` and `warm`.
- **Total trials:** 48 trials per Spark (6 reps × 2 caches × 4 arms), ~10–15
  minutes wall time in parallel.

## Frozen inputs

- **Trace:** [trace.json](trace.json) (frozen in M0a).
- **Equivalence bounds:** [equivalence-bounds.json](equivalence-bounds.json)
  (frozen in M0e; 16/16 repeat checks verified in M0d with 0 token
  divergences).
- **Budgets:** [budgets.json](budgets.json) (measured in M0b:
  `B_all = 5,637,144,576` B / `5,376.0 MiB`,
  `B_half = 4,299,161,600` B / `4,100.0 MiB`,
  `startup_host_bytes = 1,132,462,080` B / `1,080.0 MiB`).
- **Schedules (seed `20261219`, `n = 6`):**
  - `spark` (`o1`): [schedule-o1.json](schedule-o1.json)
  - `spark-b` (`o2`): [schedule-o2.json](schedule-o2.json)

## Pass rule (D-055 as amended 2026-12-19)

1. **Zero correctness failures** across all trials (including any rejected
   attempt): `outward_zero_reuse`, `return_reused`, `cold_files_stayed_cold`
   (against M0b's post-`/readyz` safetensors header baseline: 16 pages FP16,
   32 pages EXL3), `history_caps_ok`, `outward_cap_ok`, `return_cap_ok`,
   `displacement_ok` (`0 < displaced < a_weight_bytes` on `J-partial`/`J-spill`),
   and `spill_ok` (`a_state_resident_after_outward == 0` and
   `entry_store_used_after_outward > 0` on `J-spill`).
2. **Median floor gate (`m6_stats.py`, exact 97.5% binomial order-statistic
   bound at `n = 6`):** at `n = 6`, `0.5^6 = 0.015625 < 0.025`, so `m6_stats`
   yields an exact 97.5% one-sided upper bound for `llmp` (sample max) and an
   exact 97.5% one-sided lower bound for each valid reference arm (sample min).
   Every one of the 16 median cells (`{o1, o2} × {outward, return} × {cold,
   warm} × {J-partial, J-spill}`) must pass (`llmp max <= fastest valid
   reference min`, zero `fail` verdicts).
3. **Descriptive p95:** `n = 6` does not yield a 97.5% binomial p95 bound
   (`0.95^6 = 0.735`), so `p95` comparisons are reported descriptively as
   sample max alongside medians without gating M6 closeout.

## Execution commands

```bash
# spark (o1, --gpu exclusive)
python3 tools/m6_reference.py run \
  --schedule docs/experiments/m6-acceptance/schedule-o1.json \
  --runtime build/spark-native/src/runtime/llmp-runtime \
  --budgets docs/experiments/m6-acceptance/budgets.json \
  --out ~/llmp-scratch/m6-m1/results-o1.jsonl

# spark-b (o2, --gpu exclusive)
python3 tools/m6_reference.py run \
  --schedule docs/experiments/m6-acceptance/schedule-o2.json \
  --runtime build/spark-native/src/runtime/llmp-runtime \
  --budgets docs/experiments/m6-acceptance/budgets.json \
  --out ~/llmp-scratch/m6-m1/results-o2.jsonl
```
