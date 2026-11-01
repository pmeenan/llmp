<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 58: M3.5 Row-Invariant Dense EXL3 Linear, Coalesced Word Schedule, and Grouped Mixed-Width Routed MoE (`m35-exl3-row-invariant-and-grouped-moe`)

**Author:** llmpalooza contributors  
**Date:** 2026-10-31  
**Status:** Complete  
**Prospective Protocol:** `/tmp/protocol-m35-exl3-row-invariant-and-grouped-moe.md`  
**Protocol SHA-256:** `597c466c7beb0127e3723dace6e908fbeb38aa131881f25dd6aa606ad6ddbf80`  
**Governing Decisions:** D-053, D-080, D-091, D-092, D-107, D-108, D-121  

---

## 1. Executive Summary & Objectives

This spike delivers the reference and execution primitives for M3.5's **EXL3 optimization** items (`docs/plan.md` lines 2196–2216; `docs/tensorfold-assessment.md` items 1 and 5):

1. **Row-Invariant Dense EXL3 Linear (`1..128` rows):**
   - Deterministic K-split partitioning via `RowInvariantSplitK(k, n)` in `[1, 8]` depending solely on `(k, n)` and never on the batch row count `rows`.
   - Rotated 16x16 trellis tile dot products and Hadamard transformations evaluated row-invariantly, ensuring that row `r`'s output is bit-for-bit identical whether executed solo (`rows = 1`) or batched (`rows = 2..128`), and matching `reference::exl3::Rows`.
   - Covers all 3 codebooks (`k3Inst`, `kMcg`, `kMul1`) across all 8 bitrates (`1..8` bits).

2. **Coalesced Low-Bit Word Read Schedule with Next-Step Prefetch (`ComputeCoalescedTileLoad`):**
   - Models coalesced 32-bit word loads and warp-shuffle schedules across lanes `0..31` for `bits = 1..8`, along with next-tile prefetch word counts.
   - Verified across all bitrates: every 32-bit word of each 16x16 trellis tile is loaded exactly once without duplication or omission, matching device kernel warp layouts.

3. **Grouped Mixed-Width Routed EXL3 MoE Experts (`EvaluateGroupedMixedWidthExl3Moe`):**
   - Evaluates a routed MoE layer where each expert `e` has its own bitrate (`k_bits` in `1..8`) and codebook (`k3Inst`, `kMcg`, `kMul1`) across `gate`, `up`, and `down` projections.
   - Fuses token-expert grouping, input projection, SwiGLU activation (`silu(gate) * up` rounded to F16 for `down`'s input), `down` projection, and deterministic slot-ordered top-k weighted combine (`slot = 0 .. top_k - 1`, no cross-expert atomics).
   - Bit-for-bit row-invariant across solo (`rows = 1`) and batched (`rows = 2..128`) execution.

---

## 2. Implementation Details

### 2.1 Deterministic K-Split Partitioning (`RowInvariantSplitK`)
- In `src/kernels/reference/decode_exl3.cc`:
  `RowInvariantSplitK(k, n)` inspects the number of 128-element Hadamard blocks $B = k / 128$ and selects the largest power-of-2 split $s \in \{8, 4, 2\}$ that evenly divides $B$, defaulting to 1.
- Because $s$ depends solely on $(k, n)$, identical K-slices are used regardless of whether 1, 2, 7, 16, 64, or 128 tokens are processed.

### 2.2 Coalesced Tile Load Schedule (`ComputeCoalescedTileLoad`)
- In `src/kernels/reference/decode_exl3.cc`:
  `ComputeCoalescedTileLoad(bits, lane)` computes the 32-bit word indices loaded by warp lane `lane \in [0, 31]` for a tile of $256 \times bits$ bits ($W = 8 \times bits$ total 32-bit words).
  Lanes step by 32 words ($w = lane + 32 \cdot s < W$), populating `word_indices` and setting `next_tile_prefetch_words = active_words`.

### 2.3 Row-Invariant Linear Evaluation (`EvaluateRowInvariantExl3Linear`)
- In `src/kernels/reference/decode_exl3.cc`:
  Validates $1 \le rows \le 128$, `Transformable(format)`, buffer sizes, and codebook/bitrate ranges.
  Decodes unquantized weights $W$ via `Rows`, partitions K into $S = RowInvariantSplitK(k, n)$ slices, and computes dot products in deterministic slice order for each row $r$.
  Because row $r$ only reads its own slice of $x$ and writes to its own slice of $y$ using identical split accumulation, the output is bit-for-bit identical across all batch sizes and matches `Rows`.

### 2.4 Grouped Mixed-Width Routed MoE (`EvaluateGroupedMixedWidthExl3Moe`)
- In `src/kernels/reference/decode_exl3.cc`:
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
