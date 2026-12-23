<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream C, Chunk C4 — FITQ 1.0/2.0 Roofline Optimization, Quality Gates, DFlash-2 & D-142 ABBA

Base commit: `eeb4549e9` (uncommitted worktree changes pending 3-way adversarial review).
Target host: `spark-b` (NVIDIA GB10, `sm_121a`, CUDA 13.0, 128 GB unified memory).
All optimizations are capability-gated (`execution::Feature::{kInt8Mma, kBf16Mma, kPdl, kDp4a}`), with zero `arch == 121` or SKU checks and zero reuse from `mw00/project-maya` (D-003).

## Summary of Changes

1. **Fused MoE `kMatMulIdGlu` (`llmp.decode.grouped_glu.fitq.tiles`)** ([decode_fitq_moe.cu](../../../src/kernels/decode/decode_fitq_moe.cu), [implementations.cc](../../../src/kernels/decode/implementations.cc), [selected_grouped.cc](../../../src/kernels/decode/selected_grouped.cc)):
   - Fuses gate + up + inverse output Hadamard (`R_out^{-1}`) + GLU activation (`kSwiGlu`, `kGeGluErf`, `kGeGluTanh`, `kSwiGluClamp`, `kSwiGluSoftcap`) into one kernel launch.
   - `FitqMoePrepareGluWarp128Kernel`: zero-SMEM, zero-barrier single-read dual-rotation preparation when gate and up have distinct `in_signs`.
   - Real-weight `in_signs` deduplication check on `Qwen4-35B-A3B` (`blk.0`, `blk.1`, `blk.20`): 256/256 experts have unique SHA-256 in both FITQ 1.0 and 2.0, and 0/256 gate/up pairs share `in_signs` in FITQ 2.0 — so single-read dual-rotation is the real production path; `shared_gate_up_in_signs=true` is kept for checkpoints/tests that share them.
2. **Coalesced `plain8`, double-buffered trellis GEMV, and bit-exact Split-K** ([decode_fitq_gemv.cu](../../../src/kernels/decode/decode_fitq_gemv.cu), [decode_fitq_rot.cu](../../../src/kernels/decode/decode_fitq_rot.cu)):
   - `FitqGemvA8Plain8WarpRowKernel` (1-warp-per-row `uint4` streaming): 508 MB `lm_head` dropped `4.62 ms → 2.15 ms` (`236 GB/s`).
   - Double-buffered warp-cooperative `s_tw[2][8][48]` via `__ldg` and `<bool kSingleRow>` specialization (`REG:40, STACK:0` vs `REG:114, STACK:16`).
   - Single-row Split-K (`FitqGemvA8TrellisSplitKKernel` `REG:37–39`, `FitqGemvA8Plain8SplitKKernel` `REG:44, STACK:0`) + zero-SMEM register-warp `FitqReduceRotOutKernel` (`REG:40, STACK:0`). Uses exact `int32_t` partials when `a8_block_size == 0` and sequential per-block `float` partials with explicit `__fmul_rn` / `__fadd_rn` / `__fmaf_rn` in **both** sequential and Split-K paths when `a8_block_size > 0` to preserve **bit-for-bit `0.0F` row invariance** (`FitqE2eTest.VectorMatrixRowInvarianceAndRowsThroughLowerBindRun` and `FitqE2eTest.MultiBlockRowInvarianceAndGroupedGluCudaGraph`).
   - `BiasCHost` reuses `format::FitqCodeInfoOf` (zero duplicated constants).
3. **Zero-sync register-B-fragment `m16n8k32.s8` MMA + `BM=64` prefill** ([decode_fitq_mma.cu](../../../src/kernels/decode/decode_fitq_mma.cu), [decode_fitq_moe.cu](../../../src/kernels/decode/decode_fitq_moe.cu)):
   - Exploits the exact 1:1 lane mapping between `DecodeTileStepU8x4(tw, (nt8 << 5) | lane)` and `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` B fragments to eliminate `s_b`, `s_a`, and **both `__syncthreads()`** inside the entire K-loop for trellis codes.
   - Upgrades `FitqMmaA8Kernel` to `BM=64` (`kBmTiles=4`) for `rows > 32` (`2×` fewer DRAM reads & SWAR decodes than `BM=32`).
4. **Lean decode-only MoE kernels & fast CTA Hadamard** ([decode_fitq_math.cuh](../../../src/kernels/decode/decode_fitq_math.cuh), [decode_fitq_moe.cu](../../../src/kernels/decode/decode_fitq_moe.cu), [decode_fitq_rot.cu](../../../src/kernels/decode/decode_fitq_rot.cu)):
   - `FitqMoeDecodeA8Kernel` (no MMA/A16) and 16-warp parallel gate+up `FitqMoeGluDecodeA8Kernel` (lower half gate, upper half up simultaneously, single `__syncthreads()`).
   - `HadamardPow2CtaFast` (runs bottom 7 butterfly stages via `Hadamard128Warp` in registers, cutting barriers from `12 → 6` for `N=2048` and `10 → 4` for `N=512`).
   - `FitqRotateQuantWholeA8Kernel` fuses rotate + whole-vector A8 quantize in SMEM when `rot_in == k` (zero DRAM round-trip of `x_rot`), mirrored in `FitqMoePreparePerPairKernel`.

## Measured Performance Progression (`spark-b`, GB10)

### Multi-Checkpoint & DFlash-2 Smokes (C4.2)

| Model | Artifact SHA-256 (prefix) | C3 Decode | C4.1 Decode | **C4.2 Decode** | C3 35t / 463t Prefill | **C4.2 35t / 463t Prefill** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-FITQ-4.0bpw` | `9d3a53dc242e` | 30.4 tok/s | 40.3 tok/s | **48.9 tok/s** | 52.5 / 208.8 tok/s | **122.2 / 800.6 tok/s** |
| `Qwen4-35B-A3B-FITQ-4.0bpw` + `DFlash2-FITQ-6.00bpw` | `9d3a53dc242e` + `a5f53a583e8a` | — | 66.4 / 42.9 tok/s | **71.0 / 58.6 tok/s** | — | **124.1 / 833.3 tok/s** |
| `Qwen4-35B-A3B-FITQ2-4bpw` | `b93147e022fa` | 20.8 tok/s | 36.0 tok/s | **51.5 tok/s** | 51.8 / 160.6 tok/s | **139.1 / 784.2 tok/s** |
| `Qwen4-35B-A3B-FITQ2-K3.5` | `236766ea080b` | — | 38.4 tok/s | **54.6 tok/s** | — | **163.6 tok/s** (35t) |
| `Qwen4-35B-A3B-FITQ2-3bpw` | `6d6c2c38532d` | — | 38.1 tok/s | **54.4 tok/s** | — | **145.3 tok/s** (35t) |

Note: `Qwen4-35B-A3B-FITQ-4.0bpw` + `DFlash2-FITQ-6.00bpw` ran 35t/24t (`71.0 tok/s`) and 463t/64t (`58.6 tok/s`); C4.1 recorded `acceptance 0.654` on the short prompt.
`Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2` (`100 GB` over SMB NAS) timed out at 900s during import (`--metadata-mib 16384`); partial staging was deleted.

### D-142 Interleaved ABBA: C4.2 vs C3 Baseline (`n=3`, `--equiv-bound 0.01`, `tools/parity_gate.py`)

| Cell | Phase | N | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `fitq1_prefill_360` (463t) | prefill | 3 | **3.8370x** | [3.7518, 3.9242] | 0.0629 | faster |
| `fitq1_decode_c1` (24t) | decode | 3 | **1.6018x** | [1.5810, 1.6227] | 0.0157 | faster |
| `fitq2_prefill_360` (463t) | prefill | 3 | **4.9436x** | [4.9031, 4.9845] | 0.0324 | faster |
| `fitq2_decode_c1` (24t) | decode | 3 | **2.4701x** | [2.4516, 2.4887] | 0.0149 | faster |

### Peer Reference on `spark-b`: `llama.cpp` `Q8_0` (`llmp-llamacpp-reference:20261207`, b13043)

Matched `llama-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf -p 463 -n 24 -r 3 -ngl 99 -fa 1` (`45.63 GiB`, `GB10`):

| Metric | `llama.cpp Q8_0` | C4.2 FITQ 1.0 | C4.2 FITQ 1.0 + DFlash-2 | C4.2 FITQ 2.0 (4bpw) | C4.2 FITQ 2.0 (K3.5 / 3bpw) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp463` | **1,403.99 ± 6.57 tok/s** | 800.6 tok/s | 833.3 tok/s | 784.2–796.7 tok/s | — |
| `tg24` | 50.86 ± 0.29 tok/s | 48.9 tok/s | **71.0 tok/s** | **51.5 tok/s** | **54.6 / 54.4 tok/s** |

`CuteAFD` and `Morrowmake/fitq` reference containers are **not installed** on `spark-b`. Existing `docs/model-support.md` Qwen4-35B-A3B GB10 baselines remain ahead on prefill and dense decode (GGUF `Q4_K_M`: 4,203–4,337 tok/s 8K pf / 62.8 tok/s C1; EXL3 4.17 bpw: 3,844–3,882 pf / 63.17 C1).

**Qualification decision (D-128 / D-142):** `src/runtime/approvals.cc` is **NOT** updated to `PerformanceStatus::kQualified` because FITQ 1.0/2.0 prefill (`~794–801 tok/s`) does not yet meet parity with the fastest applicable reference on `spark-b` (`llama.cpp Q8_0` `1,404 tok/s`, and `Q4_K_M` `4,203+ tok/s`).

## Key `nsys` Kernel Improvements (`--cuda-graph-trace=node` for decode, 463t for prefill)

### FITQ 2.0 Decode (`fitq2_node.sqlite` → `fitq2_c42_node.sqlite`, 23 decode tokens)

- `FitqGemvA8TrellisKernel<fq6>` dense: **`433.1 ms` → `149.6 ms`** (`FitqGemvA8TrellisSplitKKernel`) + `17.6 ms` (`FitqReduceRotOutKernel`) = **`2.59×` faster** (`~249 GB/s` effective including L2 hits).
- `FitqMoeGluGroupedKernel` → `FitqMoeGluDecodeA8Kernel`: **`209.8 ms` → `98.1 ms` (`2.14×` faster)**.
- `FitqGemvA8TrellisKernel<fq6>` (`lm_head`, 381 MB): **`1.72 ms/tok`** (`222 GB/s`).

### FITQ 1.0 Decode & Prefill (`fitq1_node` → `fitq1_c42_node`, `fitq1_c4_pf` → `fitq1_c42_pf`)

- `FitqGemvA8TrellisSplitKKernel<t6>`: **`111.3 ms` → `63.4 ms` (`1.76×`)**.
- `FitqGemvA8TrellisSplitKKernel<t5>`: **`46.6 ms` → `27.8 ms` (`1.68×`)**.
- `FitqGemvA8Plain8SplitKKernel`: **`39.6 ms` → `14.8 ms` (`2.68×`)**.
- `FitqRotateQuantWholeA8Kernel` (fused): **`30.8 ms` → `22.2 ms` (`1.39×`)** decode; **`5.95 ms` → `3.17 ms` (`1.88×`)** prefill.
- `FitqMoeGroupedKernel` (463t prefill): **`251.3 ms` → `179.2 ms` (`1.40×`)**.
- `FitqMmaA8Kernel` (t6+t5+t4, 463t prefill): **`89.1 ms` → `65.7 ms` (`1.36×`)**.

### Remaining Roofline Headroom (Next Sweep)

- `FitqMoeGluDecodeA8Kernel` currently compiles to **`REG:128, STACK:16`** (1 CTA/SM max, ~79 GB/s) and `FitqMoeDecodeA8Kernel` to **`REG:101, STACK:16`** because all 16 trellis decoders and the `kPlain8` fallback are inlined in one body. Splitting out `kPlain8` and bounding registers (`__launch_bounds__` or per-family dispatch) targets `~60+ tok/s` decode on FITQ 2.0.
- `FitqMoeGroupedKernel` / `FitqMoeGluGroupedKernel` prefill still sit below GB10 INT8 Tensor Core limits; `BM=32` / `cp.async` tile pipelining and splitting prefill vs decode kernels remain open headroom.
- `fitq2_c42_pf` `nsys` capture hit the 600.0 s `--timeout` at the end of `c4-eval9` (before `c4-final-test` ran) and the truncated capture was discarded.

## Independent Quality Gates (D-151, `tools/reference/logits.py`)

Reference: `llmp-llamacpp-reference:20261207@sha256:2c463e166d7a4b0c70e3a2dbed54c1494467c8477dd6da1134b0c0a05e561026` (`llama.cpp 1.1.1-dev b13043`) on `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf`, 2 passages × 512 tokens from `m3-reference-corpus.txt` (offsets `100003`, `200003`), **`1,022` teacher-forced targets**, full-vocab `float64` log-softmax, top-20.

Pre-declared cross-quant bounds (`expected_targets=1022`, `max_ppl_increase_pct=15.0`, `max_mean_kld_nats=0.5`, `min_top1_agreement=0.75`):

| Model | Pass | PPL (ref `23.717`) | PPL Δ | mean \|ΔNLL\| | max \|ΔNLL\| | top-1 agree | top-20 overlap | mean KLD (nats) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fitq1` (`4.0bpw`) | **PASS** | 23.608 | -0.46% | 0.2369 | 2.129 | 0.8689 | 0.8680 | 0.0379 |
| `fitq2` (`4bpw`) | **PASS** | 23.503 | -0.90% | 0.2137 | 2.016 | 0.8933 | 0.8777 | 0.0293 |
| `fitq2k35` (`K3.5`) | **PASS** | 23.508 | -0.88% | 0.2422 | 3.587 | 0.8679 | 0.8616 | 0.0391 |
| `fitq23bpw` (`3bpw`) | **PASS** | 23.622 | -0.40% | 0.2827 | 2.740 | 0.8513 | 0.8442 | 0.0504 |

## Adversarial Review Fixes (Post-`c4-eval9`)

Fixes applied after the 3-way adversarial review (uncommitted on top of `eeb4549e9`):

- **P0 #1 (GLU activations):** Fixed `kSwiGluClamp` (removed bogus lower clamp on gate) and `kSwiGluSoftcap` (evaluate sigmoid on uncapped gate) in `decode_fitq_math.cuh` to match `src/kernels/reference/exec.cc`.
- **P0 #2 (Split-K bit-exact row invariance):** Replaced contracted `y_acc += sx * (...)` and `y_acc * w_scale` across sequential `decode_fitq_gemv.cu` kernels with explicit `__fadd_rn` / `__fmul_rn` / `__fmaf_rn` matching `FitqReduceRotOutKernel` (`0.0F` diff for both `a8_block_size == 0` and `a8_block_size > 0`, trellis and `kPlain8`).
- **P0 #3 (`s_tw` warp-local SMEM sync):** Added `__syncwarp()` before overwriting `s_tw` in `decode_fitq_mma.cu`, `decode_fitq_gemv.cu`, and `decode_fitq_moe.cu` (and trailing `__syncwarp()` in `DotExpertA8Tile`).
- **P1 #4 (`DeclarationsBindAndSelect`):** Updated `tests/unit/decode_gpu_test.cc` (`-4` for `kFitqRows`, `-2` for `kFitqTiles` plus `+1` for `grouped_glu.fitq.tiles`, `243 == 243`). Also updated `tests/unit/decode_selected_grouped_test.cc` and `tests/unit/decode_selected_products_test.cc` for rows-only `kFitqRows` and resident-only / tile-aligned `kFitqTiles`.
- **P1 #5 (`kPlain8` MoE alignment):** Enforced `code_align = 4U` for `kPlain8` in `src/kernels/decode/selected_grouped.cc` to match `uint32_t*` loads in `decode_fitq_moe.cu`.
- **P1 #6 (`FitqMoeGluDecodeA8Kernel` invalid sentinels):** Zeroed `my_smem[local_n]` when `tok` is out of range (mirroring `FitqMoeDecodeA8Kernel`).
- **P1 #7 (Fused `rot_in == k` whole-vector A8 fast path):** Enabled `fused_whole_a8` in `RunFitqMoeGrouped` / `RunFitqMoeGluGrouped` so `need_xrot` is `false` and `FitqMoePreparePerPairKernel` reaches its fused SMEM path.
- **P1 #8 (Test coverage):** Passed `n` to `FitqLinearScratchBytes` in `CheckLinearA8`, added `kPlain8` `rot_out = 1/128`, `BM=64` partial (`rows = 45`), `FitqGpuTest.DecodeFastPathMoeAndAllGluKinds` (`x_rows = 1`, `blk = {0, 128}`, mixed trellis + `kPlain8`, empty expert, invalid sentinels `-1`/`1`, non-identity `pair_out`, all 5 GLU kinds with saturated/negative `Clamp` & `Softcap`), `FitqE2eTest.MultiBlockRowInvarianceAndGroupedGluCudaGraph` (`a8_block_size = {64, 128}` bit-exact `0.0F` invariance for `kFq4` & `kPlain8`, `grouped_glu.fitq.tiles` Lower/Bind/Run + CUDA graph capture/replay), `GroupedSelectedSource()` exclusion, and capability assertions.
- **P2 cleanups:** Added `__align__(16)` to static SMEM `s_epi[128]`, `s_g[128]`, `s_u[128]` and alignment comments on `HadamardPow2CtaFast` / `ApplyRotOutWarp128ToReg`; removed unused `s_a[16][32]` in MoE kernels; updated stale "zero stack spill" comments (`REG:101/128, STACK:16`); fixed `FitqResidentGluCall::launches()`.

Post-fix FITQ 2.0 decode sanity check (`c4-rev-fitq2-sanity`, `spark-b`, `--gpu --keep-cache`, single run — not a full re-run of the pre-fix `c4-eval9` ABBA): **`51.85 tok/s`** decode (24 tokens, `35t` prefill `133.3 tok/s`, peak `42.1 GiB`, coherent output; pre-fix `c4-eval9` was `51.5 tok/s`).

## Verification Status

Note: `c4-eval9` timed out on `fitq2_c42_pf` before `c4-final-test` ran. The verification results below reflect the **post-review-fix** tree:

- `clang-format-21`: clean on all modified C++/CUDA files.
- `python3 tools/llmp_boundaries.py`: `1230 files, 0 problem(s)`.
- `python3 tools/llmp_headers.py`: exit 0.
- `fitq_gpu_test`: **10/10 PASSED** (`spark-b`, `c4-rev-tests`, 507 ms).
- `fitq_e2e_test`: **5/5 PASSED** (`spark-b`, `c4-rev-tests4`, 1,181 ms; includes multi-block `0.0F` bit-exact row invariance for `kFq4` & `kPlain8` and `grouped_glu.fitq.tiles` CUDA graph capture/replay).
- `decode_gpu_test --gtest_filter="*DeclarationsBindAndSelect*"`: **1/1 PASSED** (`spark-b`, `c4-rev-tests5`, 292 ms).
- `decode_selected_rows_test`: **29/29 PASSED** (`spark-b`, `c4-rev-tests5`, 2,775 ms).
- `decode_selected_grouped_test`: **15/15 PASSED** (`spark-b`, `c4-rev-tests6`, 304 ms).
- `decode_selected_products_test`: **38/39 PASSED, 1 SKIPPED** (`DecodeSelectedProducts.Nvfp4SelectedDequantGemmScratchMatchesFusedPipe`) (`spark-b`, `c4-rev-tests8`, 397 ms).
- `c4-rev-fitq2-sanity`: **rc 0** (`spark-b`, `--gpu --keep-cache`, `51.85 tok/s` decode / `133.3 tok/s` `35t` prefill).
