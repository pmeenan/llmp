<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11b-2: act-order affine device products

Slice F11b-2 (M3.5) gives act-order affine weights (`permuted_split`, D-133)
device products. This report covers their correctness on real weights and
their speed against `affine.split` under [bounds.json](bounds.json). The bound
was registered before the first timing run and amended before each counted
run, with the bound itself unchanged.

Two designs were timed:
- **A, rejected:** the input order read inside the product kernels.
- **A′, the slice's design:** the input gathered by the order into the call's
  scratch, once per call, then `affine.split`'s unchanged kernel over the
  same bytes. The row gather places values itself.

**Verdict.** On the GB10, A′ meets the 10% bound on 10 of 14 cells and misses
on four:

| Cell | A′ / split |
| --- | ---: |
| v_proj, 512-row prefill | 1.32x |
| grouped, 512 tokens | 1.20x |
| grouped, 4 tokens | 1.107x |
| gate+up GLU, 4 rows | 1.103x |

In those cells the extra pass over the input is comparable to the weights
(v_proj's 512 × 8192 input is 16 MB against 4 MB of weights). The grouped
shape is synthetic: neither archived act-order checkpoint is MoE.

On the RTX 3080 Ti, the secondary target, it meets the bound on 12 of 14 cells
and misses on two: v_proj at 512 rows (1.11x) and the grouped shape at 512
(1.14x).

**Accepted exception (orchestrator, 2026-11-12).** All six cells (the four
GB10 misses and the two RTX 3080 Ti misses) are accepted as a measured
exception. The gather is an extra rows × K pass, which matters
only where the input outweighs the weights. The per-cell bound was a proxy;
the deciding gate is F11's end-to-end serving comparison against vLLM on the
Llama 3.3 70B GPTQ checkpoint, where the v_proj prefill product is a small
share of a layer. F11b-3 (plan.md) removes most of the pass.

## Correctness

- **Real weights:** `gpu.M35GpuTest.ActOrderDeviceDecodeMatchesGptqModelOnRealWeights`
  passed on spark (job `f11b2-g3`, step 4; also `f11b2-g2` under A) and on the
  workstation's RTX 3080 Ti.
  - It uses the six archived act-order modules: the shuyuej GPTQ and RedHatAI
    compressed-tensors layer-0 q_proj and down_proj and layer-40 v_proj, with
    their parts from the import routes.
  - The row gather is bit-equal to GPTQModel's dequantization (the F11b
    goldens).
  - The vector (4-row) and FMA matrix (64-row) products agree with same-author
    F64 sums of those rows: worst max/rms 2.6e-5, against a bound of 1e-4
    registered before the run. This is an internal check, not an independent
    reference.
- **Synthetic, against the CPU reference:** job `f11b2-b3` (spark) passed 89
  of 89. `DecodeGpuTest` covers every template on random non-identity orders:
  - vector, matrix, grouped (a different order per expert) and rows;
  - a GLU of two weights with different orders, direct and through the
    selected adapter;
  - the resident expert route, each expert with its own order;
  - order entries past K, which read 0 and are never written;
  - refusal without scratch;
  - capture: two kernel nodes per product, three per GLU;
  - the routed and resident grouped selected adapters bound and run on
    act-order experts (`SelectedGroupedAdaptersRunActOrderExperts`), with an
    invalid pair (its row reads as zeros) and refusals of a missing or short
    workspace.
- **Timing harness:** every counted q_proj, v_proj, down_proj and grouped
  case also compared the two arms' outputs. All twelve were bit-equal
  (relative RMS 0).

## Speed

**Setup:**
- spark, NVIDIA GB10 (sm_121, driver 13000, runtime 13050), exclusive jobs.
- `llmp_decode_templates --case actorder --reps 64 --batches 9`.
- Affine 4-bit, group 128, F16 scales and zero points, 4 rotating copies;
  each copy and each GLU weight has its own random order.
- **split** reads x gathered on the host by the order, so both arms compute
  the same sums. **A′** times its gather launch(es) and the product as one
  captured graph.
- Medians are µs per launch. Pass is permuted ≤ 1.10× split on every cell.

**Runs:**
- **A:** job `f11b2-g2`, source manifest `7efd55c9…` (main e41967d3 plus the
  working tree).
- **A′:** job `f11b2-g3`, source manifest `3199de64…`.
  - Its probe ran first, on g2's worst cell, down_proj at 512 rows: split
    8834.98 µs, A′ 9386.51 µs, 1.06×.
  - The sweep followed.
- The grouped shape was added for A′; A has no row for it.

| Shape | Rows | Template | split µs (g3) | A′ µs | A′ / split | A / split (g2) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| q_proj K8192 N8192 | 1 | vector | 160.40 | 148.56 | 0.93 | 1.46 |
| q_proj K8192 N8192 | 4 | vector | 385.24 | 372.93 | 0.97 | 1.94 |
| q_proj K8192 N8192 | 512 | matrix | 2556.90 | 2643.69 | 1.03 | 6.39 |
| v_proj K8192 N1024 | 1 | vector | 18.42 | 19.66 | 1.07 | 1.87 |
| v_proj K8192 N1024 | 4 | vector | 48.57 | 50.89 | 1.05 | 2.24 |
| v_proj K8192 N1024 | 512 | matrix | 437.18 | 575.94 | **1.32** | 4.81 |
| down_proj K28672 N8192 | 1 | vector | 705.12 | 626.37 | 0.89 | 1.48 |
| down_proj K28672 N8192 | 4 | vector | 1429.00 | 1279.69 | 0.90 | 2.74 |
| down_proj K28672 N8192 | 512 | matrix | 8855.44 | 9416.21 | 1.06 | 14.60 |
| gate+up K8192 N28672 | 1 | vector_glu | 1067.01 | 1054.90 | 0.99 | 1.38 |
| gate+up K8192 N28672 | 4 | vector_glu | 2326.74 | 2566.51 | **1.103** | 3.25 |
| 64 experts K2048 N768, 8 a token | 1 | grouped | 54.69 | 57.76 | 1.06 | n/a |
| 64 experts K2048 N768, 8 a token | 4 | grouped | 108.44 | 120.09 | **1.107** | n/a |
| 64 experts K2048 N768, 8 a token | 512 | grouped | 952.28 | 1143.36 | **1.20** | n/a |

**Why A was slow.** Every block re-gathered the whole input through the order:
N / 8 blocks each read K values at random addresses, and the matrix template
did it at every K step of every tile.

**Run-to-run effect.** Both arms read contiguous inputs (split reads x already
gathered on the host), so A′ cannot be faster than split. Its GB10 cells below
1.0 (0.89 to 0.97) are a harness effect of about ±10% on these cells. The RTX
3080 Ti shows about 1.00 on the same cells. The near-line GB10 cells (1.103 and
1.107) sit inside that effect.

**Why A′ misses where it does.** The gather is one extra read and write of the
input, rows × K × 8 bytes, at the device's bandwidth. It is negligible where
the weights dominate. It is not for a narrow weight with many rows: v_proj at
512 rows adds about 140 µs to 437 µs on the GB10.

**RTX 3080 Ti (secondary target).**
- **Host:** the workstation, under hostlock; sm_86, driver 13020, runtime
  13050.
- **Command:** the same harness and sweep, `--reps 64 --batches 9`, on the
  same source as `f11b2-g3` plus the review fixes (which do not change the
  products).
- **Correctness:** all twelve compared arms are bit-equal.
- **Cross-check:** the reviewer's own run (v_proj 512 1.109, grouped 512
  1.144, GLU 1 1.09, GLU 4 1.07, grouped 4 1.047) agrees within 0.015.

| Shape | Rows | Template | split µs | A′ µs | A′ / split |
| --- | ---: | --- | ---: | ---: | ---: |
| q_proj K8192 N8192 | 1 | vector | 84.77 | 85.04 | 1.00 |
| q_proj K8192 N8192 | 4 | vector | 269.73 | 270.21 | 1.00 |
| q_proj K8192 N8192 | 512 | matrix | 2104.72 | 2170.45 | 1.03 |
| v_proj K8192 N1024 | 1 | vector | 23.30 | 22.32 | 0.96 |
| v_proj K8192 N1024 | 4 | vector | 45.95 | 47.44 | 1.03 |
| v_proj K8192 N1024 | 512 | matrix | 485.42 | 539.20 | **1.11** |
| down_proj K28672 N8192 | 1 | vector | 290.54 | 292.16 | 1.01 |
| down_proj K28672 N8192 | 4 | vector | 922.54 | 930.96 | 1.01 |
| down_proj K28672 N8192 | 512 | matrix | 11534.56 | 11462.62 | 0.99 |
| gate+up K8192 N28672 | 1 | vector_glu | 514.26 | 565.33 | 1.10 |
| gate+up K8192 N28672 | 4 | vector_glu | 1627.38 | 1736.88 | 1.07 |
| 64 experts K2048 N768, 8 a token | 1 | grouped | 65.92 | 65.86 | 1.00 |
| 64 experts K2048 N768, 8 a token | 4 | grouped | 110.56 | 117.37 | 1.06 |
| 64 experts K2048 N768, 8 a token | 512 | grouped | 451.01 | 515.52 | **1.14** |

## What would close the gap (not done)

- **Share one gather across weights with equal orders.** On both checkpoints
  q/k/v share an order, as do gate/up. This is D-133's recorded optimization
  B. It cuts the cost but does not remove the pass.
- **Fold the gather into the operation that writes x** (the preceding norm).
  This removes the pass, but needs the IR and planner work D-133 describes.
- **Tune the gather kernel's memory access** (wider stores, a block per row).
  This trims the overhead but cannot remove it.
