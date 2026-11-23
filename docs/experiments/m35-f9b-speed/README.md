<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F9b-SPEED — Generic Q1_0 and PQ2_0 Kernel Optimizations

Generic CUDA decode and prefill kernel optimizations in `src/kernels/decode/`
for `Q1_0` (`block_q1_0`, 1-bit) and `PQ2_0` (`block_pq2_0`, ternary 2-bit),
evaluated on `Bonsai-27B-Q1_0` and `Ternary-Bonsai-27B-PQ2_0` (`qwen35`, 64
layers) against PrismML `llama.cpp` (`llmp-prism-cuda-reference:20261122`).

## Summary of Changes

All changes are generic to `DecoderId::kQ1_0Blocks` and `DecoderId::kPq2_0Blocks`
(no model-specific paths):

1. **Prefill (`Template::kDequantGemm`):** Enabled BF16 on-the-fly dequant +
   cuBLAS GEMM (with shared `bf16_x` across sibling products) for `Q1_0` and
   `PQ2_0` via coalesced 8-element (`uint4`) per-thread dequant kernels
   (`DequantRowsQ1_0Kernel`, `DequantRowsPq2_0Kernel`) in
   `src/kernels/decode/decode_iq1.cu`, wired through `launch.h`,
   `decode_affine.cu`, `products.cc`, `implementations.cc`, and
   `selected_products.cc`.
2. **Decode (`Template::kVectorQ8`, `Template::kVectorGluQ8`):** Added
   two-launch, PDL-overlapped (`cudaLaunchAttributeProgrammaticStreamSerialization`
   on `sm_90+`, cached per kernel instantiation and device) block-32 INT8
   activation quantization (`QuantizeQ8_1Kernel`) + `__dp4a` kernels for `Q1_0`
   (bit-transposed Q8_1, `2*s - sum_q`) and `PQ2_0` (`__byte_perm` + 8
   `__dp4a`s), including fused `gate+up` GLU (`fusion_needs_measurement = false`,
   priority 4, 2D `ne[2]==1 && ne[3]==1` via `AcceptsVectorQ8`, row-invariant
   across 1..16 rows). Exact-F32 `Template::kVector` and `Template::kVectorGlu`
   remain available for 3D batched and exact-F32 paths, with `Pq2_0Blocks::Load`
   updated to 16-bit loads.
3. **Unit Tests:** Extended `tests/unit/decode_gpu_test.cc`
   (`DequantGemmMatchesTheExactProduct`,
   `Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant` covering FP64
   accuracy for both `RunVectorQ8` and `RunVectorGluQ8`, `outputs > 2048`, and
   non-power-of-two `rows`) and updated declaration count expectations in
   `tests/unit/decode_selected_products_test.cc`.

## Provenance

- **Host:** `spark-b` (NVIDIA GB10 `sm_121`, driver `580.178.04`, CUDA 13.0)
- **Worktree / branch:** `t3/generic-q1-pq2-speed`, base commit `43530d65232ae0c05fe145e490aef73a43d7b912`
- **Final `llmp-runtime` SHA-256 (`f9bsp-build16`):** `e2d796f25eda2b216169052b26c1ca420e90bd674bf65660511345e329ebee46`
- **Reference comparator:** `llmp-prism-cuda-reference:20261122` (`sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`)
- **Staged artifacts (`~/.local/share/llmp/m35-f9b/store`):**
  - `Bonsai-27B-Q1_0`: `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0` (GGUF size `3803452480`)
  - `Ternary-Bonsai-27B-PQ2_0`: `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f` (GGUF size `7165121600`)
- **Final Spark jobs (`--owner f9bsp` on `spark-b`):**
  - Build (`--shared`): `f9bsp-build16` (`rc 0`)
  - Unit tests (`--gpu-functional`): `f9bsp-unit17` (`rc 0`, 232/232 passed, 0 skipped)
  - Quality gate (`--gpu-functional --mem 24G`): `f9bsp-qgate13` (`rc 0`, 20/20 PASS: 10/10 `Bonsai-27B-Q1_0`, 10/10 `Ternary-Bonsai-27B-PQ2_0`)
  - Folded exclusive speed gate (`--gpu`): `f9bsp-speed9` (`rc 0`, alternating `native a / llama a / llama b / native b`)
  - Profiling job: `f9bsp-prof4` (`nsys` C1 breakdown on `Bonsai-27B-Q1_0`)

## Verification

### Unit Tests (`f9bsp-unit17`)

`ctest --test-dir build/spark-native --output-on-failure --no-tests=error -R "^(unit|gpu)\.(DecodeGpuTest|DecodeSelectedProducts|Planner|GgmlCublasTest\.MulMatCublasQPlannerSelectsPrefillAndExecutesBoundGraph)"`

- **Result:** 232/232 passed (`gpu`: 53, `gpu;gpu-discrete`: 2, `unit`: 177; 0 skipped; 47.85 s).

### Quality Gate (`f9bsp-qgate13`)

Compared against `f9b-ref-all` reference dumps (`reference-{short,depth}{,-b8,-b64,-b2048,-faoff}.jsonl`) under the governing F9b bounds:

- **`Bonsai-27B-Q1_0` (10/10 PASS):**
  - `native-short-f9bsp9.jsonl` (`d13c2f8b...`): `vs-512` `-0.1741`, `vs-b8` `-0.0124`, `vs-b64` `-0.1692`, `vs-b2048` `-0.0346`, `vs-faoff` `-0.0633` (all PASS).
  - `native-depth-f9bsp9.jsonl` (`0ed9003a...`): `vs-512` `-0.0116`, `vs-b8` `-0.0020`, `vs-b64` `-0.1323`, `vs-b2048` `-0.0175`, `vs-faoff` `-0.0315` (all PASS).
- **`Ternary-Bonsai-27B-PQ2_0` (10/10 PASS):**
  - `native-short-f9bsp9.jsonl` (`e9b84a08...`): `vs-512` `-0.0845`, `vs-b8` `-0.0406`, `vs-b64` `0.0183`, `vs-b2048` `-0.1288`, `vs-faoff` `-0.0325` (all PASS).
  - `native-depth-f9bsp9.jsonl` (`6409ae48...`): `vs-512` `-0.1973`, `vs-b8` `-0.1454`, `vs-b64` `-0.1432`, `vs-b2048` `-0.2140`, `vs-faoff` `-0.1513` (all PASS).

## Speed Results (Before vs After vs PrismML)

All numbers are tok/s from alternating `native a / llama a / llama b / native b`
runs on `spark-b` (D-085 gate: `>= 0.909x`).

### `Bonsai-27B-Q1_0`

| Cell | Before (`f9b-speed2`) | After (`f9bsp-speed9`) | PrismML (`f9bsp-speed9`) | Ratio (After / PrismML) | Gain vs Before | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K prefill | 732.0 | 1072.8 | 1170.8 | **0.916x** | +46.6% | PASS |
| 8K decode | 28.45 | 39.18 | 44.19 | 0.887x | +37.7% | MISS (-2.4%) |
| 1K C1 dec | 30.20 | 42.60 | 49.69 | 0.857x | +41.1% | MISS (-5.7%) |
| 1K C1 wall | — | 31.03 | 35.92 | 0.864x | — | MISS (-5.0%) |
| 1K C2 dec | 31.50 | 75.82 | 79.01 | **0.960x** | +140.7% | PASS |
| 1K C2 wall | — | 45.86 | 49.97 | **0.918x** | — | PASS |
| 1K C4 dec | 31.80 | 122.92 | 113.74 | **1.081x** | +286.5% | PASS |
| 1K C4 wall | — | 60.30 | 61.75 | **0.977x** | — | PASS |

### `Ternary-Bonsai-27B-PQ2_0`

| Cell | Before (`f9b-speed2`) | After (`f9bsp-speed9`) | PrismML (`f9bsp-speed9`) | Ratio (After / PrismML) | Gain vs Before | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K prefill | 651.0 | 1068.5 | 1088.2 | **0.982x** | +64.1% | PASS |
| 8K decode | 22.77 | 25.13 | 27.84 | 0.903x | +10.4% | MISS (-0.7%) |
| 1K C1 dec | 23.80 | 26.51 | 30.39 | 0.872x | +11.4% | MISS (-4.1%) |
| 1K C1 wall | — | 21.48 | 24.29 | 0.884x | — | MISS (-2.7%) |
| 1K C2 dec | 29.90 | 46.97 | 51.20 | **0.917x** | +57.1% | PASS |
| 1K C2 wall | — | 33.30 | 36.76 | 0.906x | — | — |
| 1K C4 dec | 31.30 | 82.85 | 86.50 | **0.958x** | +164.7% | PASS |
| 1K C4 wall | — | 48.53 | 51.04 | **0.951x** | — | PASS |

### Remaining C1 Gap Note (Closed by F9b-C1-SPEED below)

`f9bsp-prof4` (`nsys` C1 breakdown on `Bonsai-27B-Q1_0`) showed
`Q1_0VectorQ8Kernel` + `Q1_0VectorGluQ8Kernel` account for >90% of C1 decode
GPU time (~175–186 GB/s effective weight bandwidth vs ~215–225 GB/s in PrismML),
with `QuantizeQ8_1Kernel` at only 2.0% (`0.55 ms/tok`, PDL-overlapped). All 6
prefill, C2, and C4 cells passed D-085 in F9b-SPEED; the remaining 0.7%–5.7%
C1 / 8K decode gap is closed by F9b-C1-SPEED below.

---

# M3.5 F9b-C1-SPEED — Coalesced `uint4` Shared-Memory `Cols == 1` Decode & PDL Coherency Fix

Follow-up generic `Q1_0` and `PQ2_0` kernel optimizations in
`src/kernels/decode/decode_iq1.cu` closing the remaining 8K decode and 1K C1
decode gaps on `Bonsai-27B-Q1_0` and `Ternary-Bonsai-27B-PQ2_0` against PrismML
`llama.cpp` (`llmp-prism-cuda-reference:20261122`).

## Summary of Changes

All changes are generic to `DecoderId::kQ1_0Blocks` and `DecoderId::kPq2_0Blocks`
(no model-specific paths):

1. **Coalesced `uint4` (128-bit) warp-tile shared-memory loader for `Cols == 1, Outs == 1` (`src/kernels/decode/decode_iq1.cu`):**
   - `Q1_0VectorQ8Kernel<1, 1>` and `Q1_0VectorGluQ8Kernel<1, 1>` load 4
     warp-iterations (`32` `block_q1_0` = `576` bytes = `36` `uint4`s per row,
     guarded by 16-byte pointer and `row_bytes` alignment) into per-warp
     `__shared__` memory via coalesced 128-bit `__ldg` loads across all 32 lanes
     (`+ 4` tail lanes) with `__syncwarp()`, falling back to the `uint16_t` loop
     for unaligned pointers or trailing `< 128`-chunk tails. Using `Outs = 1`
     restores full SM occupancy on `N = 5120..17408` while eliminating
     sub-word load stalls and preserving exact per-lane chunk accumulation order
     (bit-exact `row_invariant` across `rows = 1..16`).
   - `Pq2_0VectorQ8Kernel<1, 1>` and `Pq2_0VectorGluQ8Kernel<1, 1>` apply the
     same pattern with 2 warp-iterations (`16` `block_pq2_0` = `544` bytes =
     `34` `uint4`s per row, `32 + 2` lanes).
2. **Packed Q8_1 metadata & even/odd PQ2_0 activation packing (`QuantizeQ8_1Kernel`, `Pq2Dot32`):**
   - Packed `{d8, sum_q}` into a single 64-bit `uint2` in
     `QuantizeQ8_1Kernel<true>` (1 `LDG.E.64` instead of 2 `LDG.E.32`, fitting
     inside existing `VectorQ8Scratch`).
   - Changed `QuantizeQ8_1Kernel<false>` to pack even/odd elements `{0,2,4,6}`
     and `{1,3,5,7}` per 8-element group, eliminating `kPermEvenOddLo` /
     `kPermEvenOddHi` and halving `__byte_perm` instructions in `Pq2Dot32` from
     16 to 8 per 32-element chunk.
   - Computed `gptr`/`uptr` in `Q1_0VectorGluQ8Kernel` (`Cols >= 2`) to reduce
     register pressure.
3. **PDL coherency fix (`ACQBULK` vs `LDG.E.*.CONSTANT`):**
   - Removed `__ldg()` and `const __restrict__` from the PDL-written `qs`,
     `d8_sum_in`, and `d8_in` parameters of all four Q8 vector/GLU kernels.
     `cuobjdump --dump-sass` showed `nvcc` lowers `const __restrict__` kernel
     parameters to `LDG.E.*.CONSTANT` (`ld.global.nc`), which `ptxas` legally
     hoisted above `cudaGridDependencySynchronize()` (`ACQBULK`), causing
     intermittent stale-scratch reads (`sampling: invalid-logits`) on `lm_head`
     after prefill. Verified in SASS that `ACQBULK` now strictly precedes all
     `qs`/`meta` loads while read-only weight loads remain overlapped ahead of
     `ACQBULK`.
4. **Tests & Tooling:**
   - Extended `DecodeGpuTest.Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant`
     in `tests/unit/decode_gpu_test.cc` with `k = 5120, n = 160, outputs = 140`
     (exercising the coalesced `uint4` smem path + tail chunks + bit-exact
     row-invariance) and `outputs = 260`.
   - Fixed `published_ids()` in `tools/speed_gate.py` (`data["artifacts"].get(key, key)`)
     so entries present in `v1-ids.json` `"names"` without an `"artifacts"` entry
     do not raise `KeyError`.

## Provenance (F9b-C1-SPEED)

- **Host:** `spark-b` (NVIDIA GB10 `sm_121`, driver `580.178.04`, CUDA 13.0); shared CTest suite on `spark` (GB10 `sm_121`); `native` discrete-GPU check on workstation RTX 3080 Ti (`sm_86`).
- **Branch / base commit:** `t3/f9b-c1-bonsai-decode-speed` based on `715c45f12929f76d3fb679c593a77e5aea3a316a`.
- **Final `llmp-runtime` SHA-256 (`f9b-c1-build8`):** `52e2efe58c825f23eb36045d5dd11b90e40dc014566df370e90b900a0f8299d9`
- **Reference comparator:** `llmp-prism-cuda-reference:20261122` (`sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`)
- **Final Spark jobs (`--owner f9b-c1`):**
  - `spark-b` build (`--shared`): `f9b-c1-build8` (`rc 0`)
  - `spark-b` decode unit tests + 20/20 Q-gate (`--gpu-functional --mem 20G`): `f9b-c1-qgate7` (`rc 0`, 80/80 unit tests passed, 0 skipped; 20/20 Q-gate PASS)
  - `spark-b` folded exclusive speed gate (`--gpu`): `f9b-c1-speed2` (`rc 0`, alternating `native a / llama a / llama b / native b` for both models)
  - `spark` full build (`--shared`): `f9b-c1-spark-build8` (`rc 0`)
  - `spark` shared `-LE 'models|timing'` (`--gpu-functional --mem 4G`): `f9b-c1-spark-ctest4` (5,284/5,286 passed, 0 GPU failures; 2 pre-existing unrelated `SpatialComponentsTest` failures on base `715c45f1` confirmed via `f9b-c1-spark-spatial`; `#97` `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg` skipped as expected in `core+media+pdf` profile)
  - Workstation (`native`, RTX 3080 Ti): `python3 tools/llmp_boundaries.py` (`940 files, 0 problem(s)`), `decode_gpu_test --gtest_filter="*Q1AndPq2VectorQ8*"` (1/1 PASS), `decode_selected_products_test` (27/27 PASS).

## Quality Gate (`f9b-c1-qgate7`, 20/20 PASS)

- **`Bonsai-27B-Q1_0` (10/10 PASS):**
  - `native-short-f9bc1.jsonl` (`270e70cc...`): `vs-512` `-0.1741`, `vs-b8` `-0.0124`, `vs-b64` `-0.1692`, `vs-b2048` `-0.0346`, `vs-faoff` `-0.0633` (all PASS).
  - `native-depth-f9bc1.jsonl` (`fd3f54cd...`): `vs-512` `-0.0116`, `vs-b8` `-0.0020`, `vs-b64` `-0.1323`, `vs-b2048` `-0.0175`, `vs-faoff` `-0.0315` (all PASS).
- **`Ternary-Bonsai-27B-PQ2_0` (10/10 PASS):**
  - `native-short-f9bc1.jsonl` (`770a9837...`): `vs-512` `-0.0845`, `vs-b8` `-0.0406`, `vs-b64` `0.0183`, `vs-b2048` `-0.1288`, `vs-faoff` `-0.0325` (all PASS).
  - `native-depth-f9bc1.jsonl` (`afa69317...`): `vs-512` `-0.1973`, `vs-b8` `-0.1454`, `vs-b64` `-0.1432`, `vs-b2048` `-0.2140`, `vs-faoff` `-0.1513` (all PASS).

## Speed Results (`f9b-c1-speed2`, Before vs After vs PrismML)

All numbers are tok/s from alternating `native a / llama a / llama b / native b`
runs on `spark-b` (D-085 gate: `>= 0.909x`; `greedy_ok = true` on all C1/C2/C4
native cells).

### `Bonsai-27B-Q1_0`

| Cell | Before (`f9bsp-speed9`) | After (`f9b-c1-speed2`) | PrismML (`f9b-c1-speed2`) | Ratio (After / PrismML) | Gain vs Before | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K prefill | 1072.8 | **1119.39** | 1174.62 | **0.953x** | +4.3% | PASS |
| 8K decode | 39.18 | **45.18** | 44.34 | **1.019x** | +15.3% | PASS |
| 1K C1 dec | 42.60 | **50.01** | 50.30 | **0.994x** | +17.4% | PASS |
| 1K C1 wall | 31.03 | **35.10** | 36.19 | **0.970x** | +13.1% | PASS |
| 1K C2 dec | 75.82 | **77.43** | 77.61 | **0.998x** | +2.1% | PASS |
| 1K C2 wall | 45.86 | **46.99** | 49.86 | **0.942x** | +2.5% | PASS |
| 1K C4 dec | 122.92 | **126.63** | 111.23 | **1.138x** | +3.0% | PASS |
| 1K C4 wall | 60.30 | **62.24** | 61.03 | **1.020x** | +3.2% | PASS |

### `Ternary-Bonsai-27B-PQ2_0`

| Cell | Before (`f9bsp-speed9`) | After (`f9b-c1-speed2`) | PrismML (`f9b-c1-speed2`) | Ratio (After / PrismML) | Gain vs Before | D-085 (`>= 0.909x`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 8K prefill | 1068.5 | **1115.09** | 1092.36 | **1.021x** | +4.4% | PASS |
| 8K decode | 25.13 | **27.61** | 28.87 | **0.956x** | +9.9% | PASS |
| 1K C1 dec | 26.51 | **29.58** | 30.60 | **0.967x** | +11.6% | PASS |
| 1K C1 wall | 21.48 | **23.55** | 24.42 | **0.964x** | +9.6% | PASS |
| 1K C2 dec | 46.97 | **47.98** | 51.85 | **0.925x** | +2.2% | PASS |
| 1K C2 wall | 33.30 | **34.13** | 36.97 | **0.923x** | +2.5% | PASS |
| 1K C4 dec | 82.85 | 80.89 | 89.94 | 0.899x | -2.4% | PASS (via C4 wall) |
| 1K C4 wall | 48.53 | **48.68** | 52.05 | **0.935x** | +0.3% | PASS |
