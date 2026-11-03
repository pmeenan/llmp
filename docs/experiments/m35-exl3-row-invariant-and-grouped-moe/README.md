<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 58: M3.5 Row-Invariant Dense EXL3 Linear, Coalesced Word Schedule, and Grouped Mixed-Width Routed MoE (`m35-exl3-row-invariant-and-grouped-moe`)

**Author:** llmpalooza contributors  
**Date:** 2026-10-31  
**Status:** Complete  
**Protocol SHA-256:** `597c466c7beb0127e3723dace6e908fbeb38aa131881f25dd6aa606ad6ddbf80`  
**Governing Decisions:** D-053, D-080, D-091, D-092, D-107, D-108, D-121  

---

## 1. Executive Summary & Objectives

This spike delivers the reference and execution primitives for M3.5's **EXL3 optimization** items (`docs/plan.md` lines 2196–2216; `docs/tensorfold-assessment.md` items 1 and 5):

1. **Row-Invariant Dense EXL3 Linear (`1..128` rows):**
   - **GPU (`src/kernels/exl3/packed_tuning.cc`, `src/kernels/exl3/implementations.cc`, `src/kernels/exl3/selected_source.cc`):** `DefaultGemmPlan` selects row-independent `(shape, blocks)` from `(k, n, bits, output)` and `exl3_gemm_kernel` / `exl3_mgemm_kernel` accumulate split-K slices deterministically via `barrier_acquire(lock, lock_i)`, giving bit-for-bit identical per-row outputs across batch sizes `1..128`.
   - **CPU Reference Test Model (`tests/unit/decode_test.cc` over `src/kernels/reference/decode_exl3.cc`):** Deterministic K-split partitioning via `RowInvariantSplitK(k, n)` in `[1, 8]` depending solely on `(k, n)` and never on the batch row count `rows`, evaluated row-invariantly across all 3 codebooks (`k3Inst`, `kMcg`, `kMul1`), integer bitrates (`1..8` bits), and the 3 compiled `kMul1` half-bit rates (`1.5, 2.5, 3.5` bpw).

2. **CPU Reference Coalesced Low-Bit Word Read Schedule (`ComputeCoalescedTileLoad` in `tests/unit/decode_test.cc`):**
   - CPU reference model of 32-bit word load indices across warp lanes `0..31` for `bits = 1..8`, along with next-tile prefetch word counts.
   - Verified in unit tests across all integer bitrates: every 32-bit word of each 16x16 trellis tile is covered once without duplication or omission (a custom coalesced-load CUDA kernel replacing upstream ExLlamaV3's `dq8` remains open).

3. **Routed EXL3 MoE Experts (`exl3.device.moe.matmul_id` on GPU and `EvaluateGroupedMixedWidthExl3Moe` in `tests/unit/decode_test.cc`):**
   - **GPU (`src/kernels/exl3/pointer_table.cu`, `src/kernels/exl3/launch.cc`, `src/kernels/exl3/selected_source.cc`):** `LaunchPrepareRoutedLinear` builds per-(token, slot) trellis/suh/svh pointer tables on device, gathers/converts `x` into F16, and zeroes out-of-range expert slots; `LaunchContext::RoutedGemm` runs cooperative `exl3_mgemm_kernel` across `used * tokens` pairs without host syncs (CUDA-graph capturable).
   - **CPU Reference Test Model (`tests/unit/decode_test.cc`):** Evaluates a routed MoE layer where each expert `e` has its own bitrate and codebook across `gate`, `up`, and `down` projections, with deterministic slot-ordered top-k weighted combine (`slot = 0 .. top_k - 1`, no cross-expert atomics).

---

## 2. Implementation Details

### 2.1 Deterministic K-Split Partitioning (`RowInvariantSplitK`)
- In `tests/unit/decode_test.cc`:
  `RowInvariantSplitK(k, n)` inspects the number of 128-element Hadamard blocks $B = k / 128$ and selects the largest power-of-2 split $s \in \{8, 4, 2\}$ that evenly divides $B$, defaulting to 1.
- Because $s$ depends solely on $(k, n)$, identical K-slices are used regardless of whether 1, 2, 7, 16, 64, or 128 tokens are processed.

### 2.2 Coalesced Tile Load Schedule (`ComputeCoalescedTileLoad`)
- In `tests/unit/decode_test.cc`:
  `ComputeCoalescedTileLoad(bits, lane)` computes the 32-bit word indices loaded by warp lane `lane \in [0, 31]` for a tile of $256 \times bits$ bits ($W = 8 \times bits$ total 32-bit words).
  Lanes step by 32 words ($w = lane + 32 \cdot s < W$), populating `word_indices` and setting `next_tile_prefetch_words = active_words`.

### 2.3 Row-Invariant Linear Evaluation (`EvaluateRowInvariantExl3Linear`)
- In `tests/unit/decode_test.cc`:
  Validates $1 \le rows \le 128$, `Transformable(format)`, buffer sizes, and codebook/bitrate ranges.
  Decodes unquantized weights $W$ via `Rows`, partitions K into $S = RowInvariantSplitK(k, n)$ slices, and computes dot products in deterministic slice order for each row $r$.
  Because row $r$ only reads its own slice of $x$ and writes to its own slice of $y$ using identical split accumulation, the output is bit-for-bit identical across all batch sizes and matches `Rows`.

### 2.4 Grouped Mixed-Width Routed MoE (`EvaluateGroupedMixedWidthExl3Moe`)
- In `tests/unit/decode_test.cc`:
  Validates expert descriptors and bounds. Evaluates `gate` and `up` via `EvaluateRowInvariantExl3Linear`, computes fused SwiGLU:
  $$\text{swiglu}[i] = \text{F32ToF16}(\text{silu}(\text{gate}[i]) \cdot \text{up}[i])$$
  evaluates `down` projection via `EvaluateRowInvariantExl3Linear`, and accumulates into `out_f32` in deterministic slot order ($slot = 0 .. top\_k - 1$):
  $$\text{out}[r, c] += \text{weight} \cdot \text{down}[c]$$
  guaranteeing zero cross-expert atomics and strict bit-for-bit row invariance.

---

## 3. Verification & Test Evidence

All tests pass cleanly in `tests/unit/decode_test`:

```
[==========] Running 7 tests from 2 test suites.
[----------] Global test environment set-up.
[----------] 2 tests from DecodeGeometryTest
[ RUN      ] DecodeGeometryTest.BlocksMatchTheFormatLayer
[       OK ] DecodeGeometryTest.BlocksMatchTheFormatLayer (0 ms)
[ RUN      ] DecodeGeometryTest.ScaleAtomsMatchTheFormatLayer
[       OK ] DecodeGeometryTest.ScaleAtomsMatchTheFormatLayer (1 ms)
[----------] 2 tests from DecodeGeometryTest (1 ms total)

[----------] 5 tests from DecodeExl3Test
[ RUN      ] DecodeExl3Test.CoalescedTileLoadCoversEveryBitrateAndWarpLane
[       OK ] DecodeExl3Test.CoalescedTileLoadCoversEveryBitrateAndWarpLane (0 ms)
[ RUN      ] DecodeExl3Test.RowInvariantSplitKProperties
[       OK ] DecodeExl3Test.RowInvariantSplitKProperties (0 ms)
[ RUN      ] DecodeExl3Test.RowInvariantExl3LinearBitExactAcrossBatchSizesAndCodebooks
[       OK ] DecodeExl3Test.RowInvariantExl3LinearBitExactAcrossBatchSizesAndCodebooks (3001 ms)
[ RUN      ] DecodeExl3Test.GroupedMixedWidthExl3MoeBitExactAndRowInvariant
[       OK ] DecodeExl3Test.GroupedMixedWidthExl3MoeBitExactAndRowInvariant (197 ms)
[ RUN      ] DecodeExl3Test.RowInvariantLinearAndMoeRejectInvalidInputs
[       OK ] DecodeExl3Test.RowInvariantLinearAndMoeRejectInvalidInputs (0 ms)
[----------] 5 tests from DecodeExl3Test (3199 ms total)

[----------] Global test environment tear-down
[==========] 7 tests from 2 test suites ran. (3200 ms total)
[  PASSED  ] 7 tests.
```
