<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D2f-2c: EXL3 MoE decode against ExLlamaV3 v1.6.6 (M3.5, 2026-11-19)

D2f-2 left EXL3 MoE decode at 0.85-0.94x of ExLlamaV3. This slice took a fresh per-op census of
both engines, found the gap was host launch time rather than kernels, and closed it by capturing
the fused decode MoE in CUDA graphs. Scripts: [run.sh](run.sh) (modes and data layout),
[summary.py](summary.py); bounds: [prereg.json](prereg.json).

## 1. Census on main (spark, `d2f2c-census0`/`census1`/`ops0`, 1,024-token prompt)

Native side: nsys over the last 24 decode steps (D2f-1e's `census.py`). ExLlamaV3 side: D2f-1e's
`exl3_ops.py` (CUDA events around every module with its graphs on, plus a torch.profiler kernel
table). nsys records no ExLlamaV3 decode kernels on the GB10, even with `EXL3_GRAPHS=0`.

| model, cell | native wall / step | native kernel busy | kernels / step | ExLlamaV3 wall / step |
| --- | --- | --- | --- | --- |
| Mistral Small 4 EXL3 2.03 (m2) C1 | 20.04 ms | 17.93 | 1,413 | 17.55 |
| m2 C4 | 34.95 | 32.24 | 2,064 | 32.09 |
| Gemma 4 26B-A4B EXL3 4.10 (g41) C1 | 17.40 | 16.43 | 1,428 | 16.54 |
| g41 C4 | 28.07 | 26.67 | 1,494 | 26.83 |

- **The gap is idle time between launches.** Native kernel busy time already matches ExLlamaV3's
  wall time, within about 0.4 ms in each cell. Native decode of these models ran eagerly: XM3b made
  the dense EXL3 calls capturable, but the fused decode MoE (`exl3.device.moe.coop`) stayed
  uncaptured. One uncapturable call keeps the whole step eager (`GgmlStepProgram::capturable`), so
  1.4-2.7 ms of launch gaps a step remained.
- **Per op, m2 C1, ms a step (native vs ExLlamaV3):**
  - Routed experts: `coop_a/b<2,2>` 6.15 vs 6.30.
  - Shared expert: native runs gate and up as `exl3_gemm_kernel<4>` at 1 row plus a down GEMV, 2.68.
    ExLlamaV3 runs a one-expert `coop<4,2>` launch, 2.82. A one-expert coop launch would be *slower*
    here, so it was not built.
  - lm_head: 1.76 vs 1.73.
  - MLA attention block: about 6.7 vs 5.6. The difference is mostly two items:
    - q_a/q_b: native F16 GEMV 25 µs vs `exl3_gemv_int8_sq` 15.5 µs. ExLlamaV3's default int8
      activations are a quality trade, slice XM8's per-alias opt-in.
    - k_b relayout: a 20 µs `cpy` a layer (0.72 ms a step), below.
- **o_proj as a GEMV** (F8b's lever): `llmp_exl3_decode_screen` on the GB10 times mul1 K4 4096x4096 at
  1 row as 44.75 µs for the current GEMM against 44.90 µs for the best GEMV. There is no win, so the
  lever is dropped. The shared down (2048x4096 at 1 row) is 30.1 µs on GEMV config 0 against 26.5 µs
  for the GEMM: 0.13 ms a step, left as a paper cut for D2f-1c's per-shape plans.

## 2. Change: the fused decode MoE is capturable

`Runtime::capturable` (`src/kernels/exl3/selected_source.cc`) admits `Kind::kCoop`. Its Run path
queues only kernels, with every operand fixed at Bind:
- `PrepareMoeCoopKernel` takes its operands by value. On every replay it rebuilds the pointer
  tables and the sel/rw routing from the device ids and weights, converts the F16 input, and zeroes
  the counters and the output.
- Upstream's rotation, A and B launches follow. Their grids and k-split depend only on the token
  count, top-k, widths and SM count of the bound plan.
- The shared-memory opt-in happens in `PrepareMoeCoop` at Bind.

Like the dense opt-in, capture waits for the lock area's eager zeroing and stops after a fault. The
per-pair routed, grouped, fused prefill and reconstruction calls stay eager.

Residency: EXL3 calls carry no routing groups (`route()` is not overridden), so a captured step
needs the same whole-array residency as the eager step it replaces: the same contract as XM3b's
captured dense EXL3 products, whose weights page the same way. The routed-program refusal in
`step_program.cc` is not this path's guard.

Test (`Exl3FusedMoeCoopMatchesReference`, 1-8 token cases, F16 and F32 inputs): once the call has
run, it captures one run. Each of two replays, over poisoned output and scratch, must repeat the
eager output bit for bit.

## 3. A/B (spark, `d2f2c-ab1`, main 916f6fa4 refbuild against this change, 3 alternated pairs)

Decode tokens/s after a 1,024-token prompt (bench.py batch, 128 tokens), median [min-max]. `d` means
the two arms' ranges are disjoint. ExLlamaV3 figures are medians of 3 from the same job.

| model, cell | main | new | new / main | ExLlamaV3 | new / ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| m2 C1 | 51.5 [51.4-51.8] | 57.2 [56.7-57.5] | 1.111 d | 57.6 | 0.992 |
| m2 C2 | 78.5 [78.5-78.5] | 85.0 [85.0-85.4] | 1.084 d | 87.9 | 0.967 |
| m2 C4 | 115.0 [114.9-115.1] | 123.3 [122.6-123.5] | 1.073 d | 125.4 | 0.983 |
| g41 C1 | 59.2 [59.0-59.6] | 63.4 [63.4-63.5] | 1.071 d | 61.4 | 1.033 |
| g41 C2 | 91.9 [91.5-92.3] | 97.3 [97.0-98.0] | 1.058 d | 98.7 | 0.985 |
| g41 C4 | 141.2 [141.0-141.6] | 147.9 [147.7-148.2] | 1.047 d | 150.8 | 0.980 |
| g254 C1 | 68.6 [68.2-69.6] | 74.2 [73.9-74.4] | 1.082 d | 71.6 | 1.037 |
| g254 C2 | 104.7 [104.5-106.0] | 111.0 [110.7-112.6] | 1.061 d | 115.4 | 0.962 |
| g254 C4 | 162.4 [162.4-163.0] | 170.3 [170.2-170.6] | 1.049 d | 178.1 | 0.956 |

New records 6 graphs (224-244 MiB) for each model; main records none. Every cell wins, with ranges
disjoint: the speed-feature rule holds (>= 1.05x, or a smaller gain with disjoint ranges at C4).
Every cell clears D-085's 0.90 line against ExLlamaV3.

## 4. Final A/B on the rebased tree (spark, `d2f2c-fin`, main 9c0c98f9 refbuild `065c9dd4626bf7ca`)

This run used the same recipe and also recorded each arm's solo greedy tokens (bench.py
`solo_tokens`). ExLlamaV3 1,024-token figures are `d2f2c-ab1`'s; the 8,192-token figures come from
this job.

| model, cell | main | new | new / main | ExLlamaV3 | new / ExLlamaV3 |
| --- | --- | --- | --- | --- | --- |
| m2 C1 | 51.6 [50.8-51.7] | 56.1 [55.9-56.9] | 1.087 d | 57.6 | 0.973 |
| m2 C2 | 77.1 [75.8-77.8] | 83.9 [83.8-84.1] | 1.089 d | 87.9 | 0.954 |
| m2 C4 | 110.6 [109.9-112.9] | 120.5 [120.3-121.3] | 1.089 d | 125.4 | 0.961 |
| m2 C1 @8,192 | 46.9 [46.7-47.1] | 51.1 [50.7-51.2] | 1.090 d | 53.4 | 0.957 |
| g41 C1 | 59.2 [59.1-59.4] | 63.8 [63.6-64.9] | 1.078 d | 61.4 | 1.040 |
| g41 C2 | 92.0 [91.9-92.8] | 97.2 [97.1-98.4] | 1.057 d | 98.7 | 0.984 |
| g41 C4 | 142.4 [141.2-142.5] | 147.4 [147.3-149.3] | 1.035 d | 150.8 | 0.977 |
| g41 C1 @8,192 | 56.6 [56.4-56.6] | 60.0 [59.8-60.0] | 1.060 d | 58.7 | 1.022 |
| g254 C1 | 68.7 [68.7-68.8] | 74.5 [74.4-74.7] | 1.084 d | 71.6 | 1.040 |
| g254 C2 | 104.9 [104.8-105.2] | 111.4 [111.0-111.7] | 1.062 d | 115.4 | 0.965 |
| g254 C4 | 162.7 [162.5-162.8] | 170.4 [170.0-171.3] | 1.048 d | 178.1 | 0.957 |
| g254 C1 @8,192 | 64.7 [64.7-65.0] | 69.2 [69.1-69.9] | 1.069 d | 68.4 | 1.012 |

- **Speed (prereg):** every cell is faster, with the arms' ranges disjoint. All cells but g41 C4 are
  at or above 1.05x; g41 C4 is 1.035x with disjoint ranges, which the rule's smaller-gain clause
  admits. No cell regresses.
- **Outputs:** in each model, the solo greedy tokens of all 6 runs (both arms, 3 repeats) are
  identical. Capture replays the same kernels, and the result is exact.
- **D-085 against ExLlamaV3:** 0.954-1.040 in every cell, from 0.85-0.94 before.

## Open

- **MLA k_b relayout every step.** For Mistral Small 4's merged dense `kv_b`, `components/mla.cc`
  builds `w_kb = Cont(Permute(view(kv_b)))` in every decode step: 256 x 64 x 32 F16, 20 µs a layer,
  0.72 ms a step at any depth (3.6% of m2's C1 step). The owner rule calls for the importer to split
  `kv_b` into the `split_kv_b` roles (k_b transposed, v_b), a lossless relayout by tensor role.
  That means re-importing the merged-kv_b MLA artifacts.
- **q_a/q_b products:** int8-activation GEMV is XM8's per-alias opt-in, not a default.
- **m3/m4** (Mistral 3.03/4.03, spark-b's store) were not run: spark-b was busy with exclusive work.
  The change does not depend on rate.
