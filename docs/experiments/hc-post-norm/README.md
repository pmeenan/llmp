<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Weighted HC Pre, HC Post, and Fused HC Post+Norm Capability Generalization

This U7a slice removes the hardcoded `streams == 4` and `width == 4096` (`flat == 16384`, `rows <= 65535`)
whitelists from:

- `AcceptsWeightedHcPre` (`src/kernels/ggml/capabilities.cc`) and `CheckHcPre` (`src/kernels/ggml/validate_ext.cc`)
  for `ggml.dsv4_hc_pre` (`Op::kHcPre` with `HcFold::kWeights` and `scale == 1.0F`)
- `AcceptsHcPost` (`src/kernels/ggml/capabilities.cc`) and `CheckHcPost` (`src/kernels/ggml/validate_ext.cc`)
  for `ggml.dsv4_hc_post` (`Op::kHcPost` with combination matrix `comb`)
- `AcceptsDsv4HcPost` (`src/kernels/ggml/capabilities.cc`), `Dsv4HcNormF16`, and `Dsv4HcPostNormF16`
  (`src/kernels/ggml/dsv4_hc_norm.{h,cc,cu}`) for `llmp.dsv4.hc_post_norm_f16` (`FusedKind::kHcNormPost`)
- `src/kernels/ggml/lower.cc` co-emission of `llmp.dsv4.hc_post_experts_norm_f16`, guarded by
  `Dsv4HcPostExpertsFits` and exclusive single-reader ownership so non-`4096x6x4` shapes or retained
  expert-combine outputs execute the two-step `llmp.dsv4.combine` + `llmp.dsv4.hc_post_norm_f16` path.

## Design and Legacy Preservation

- **Upstream `ggml_dsv4_hc_pre` and `ggml_dsv4_hc_post`:** The CUDA kernels `dsv4_hc_pre_f32<false>` and
  `dsv4_hc_post_f32<true/false>` in `ggml-cuda/dsv4-hc.cu` already accept runtime `int64_t hc = x->ne[1]`
  (or `residual->ne[1]`). `AcceptsWeightedHcPre`, `CheckHcPre`, `AcceptsHcPost`, `CheckHcPost`, and
  `Lowering::Make` now admit arbitrary positive stream counts (`streams >= 1`) with checked 64-bit byte
  strides (`<= INT64_MAX`), packed outputs, and launch element bounds (`<= INT32_MAX`). `CheckHcPre`
  additionally enforces `node->op_params[1] == 0 && detail::ParamF32(node, 0) == 1.0f` so gated or
  scaled nodes are rejected before `dsv4_hc_pre_f32<true>` can index a 2D weight tensor as 3D.
- **Fused HC Post + RMSNorm (`llmp.dsv4.hc_post_norm_f16` / `llmp.dsv4.hc_norm_f16`):**
  - The legacy `4096 x 4` (`flat == 16384`, `rows <= 65535`, 16-byte aligned) device helpers and kernels
    (`NormalizeTo`, `HcNormF16Kernel`, `HcPostNormF16Kernel`) and their `<<<rows, 1024, 32 * sizeof(float)>>>`
    launch configurations are preserved byte-for-byte unchanged.
  - New templated `GenericHcNormF16Kernel` and `GenericHcPostNormF16Kernel` handle arbitrary positive
    `width`, `streams`, and `rows` (using 256 threads when `flat < 1024` and 1024 threads when
    `flat >= 1024`, a grid-stride loop capped at 65,535 CTAs, and `float` sum-of-squares reduction
    matching `ggml-cuda/norm.cu`'s `rms_norm_f32`).
- This is shared-operator capability qualification; no new-shape throughput or whole-model speed claim follows.

## Prospective Protocol and Verification

- Prospective protocol registered before measurement at `/tmp/protocol-u7a-hc-post.md`
  (SHA-256 `15cf7d0cbfe2bf94d6cd83ca7120764523151faa13cc8830a5e207d84a523151`).
- Host: `spark-b` (`spark-56f5`, NVIDIA GB10 `sm_121`, driver 580.178.04, CUDA 13.4, AArch64 SDK
  `aarch64-8486b6bf58a61039`).
- All 5 focused test binaries built and passed on `spark-b` (`u7a-build-and-test`, 194/194 tests):
  - `dsv4_stages_test` (13/13 passed, including `GenericHcNormMatchesRmsNormAcrossWidthsAndStreams` and
    `GenericHcPostNormMatchesReferenceAcrossWidthsAndStreams` across F16/F32 outputs, widths `32..1920`,
    streams `1, 2, 3, 5, 8`, and rows up to `65537`)
  - `ggml_ext_validate_test` (26/26 passed, including arbitrary stream counts and `CheckHcPreRejectsGatedAndNonUnitScale`)
  - `ggml_lower_dsv4_test` (59/59 passed, including non-reference capability/planning tests, stride/packing
    refusals, and `MoeCombineOutputAsGraphOutputDoesNotFuseIntoHcPostExpertsNorm`)
  - `ggml_lower_dsv4_gpu_test` (35/35 passed, including `MoeCombineFollowedByHcPostNormOnNonReferenceShapeExecutesAccurately`)
  - `ggml_lower_test` (61/61 passed)
- Independent whole-change review and repair verification by `self` subagent (`Model: "inherit"`) closed
  all three findings (`CheckHcPre` gated/scale check, `has_hc_norm_post` single-reader/non-output guard,
  and `AcceptsHcPost` singleton byte-stride/layout check).

## Legacy Regression Screen (`spark-b`, GB10)

Identical collector (`benchmarks/hc_reduce_bench.cc`) built against baseline `0ca4dd2e`
(`/tmp/llmp_hc_reduce_bench_baseline`, SHA-256 `0d12c17a8d7915c2ae171cf561ee2ce9ba27d83f212880f74c66f3040de3d3e5`)
and candidate (`/tmp/llmp_hc_reduce_bench_candidate`, SHA-256 `644dea63644abb46caab8c1d0d80c02502173ee7e3d5474fceea497654113208`).
Each process runs 4 warmups and 7 timed samples of 64 captured launches × 64 replays (`u7a-aba-screen` and
registered drift repeat `u7a-aba-repeat`). All 10 legacy cases pass `ratio <= 1.10`, bookend drift `<= 10%`
(after the single registered repeat on `hc_post_norm_f32 64`), and bit-exact output SHA-256 parity:

| Case | Rows | Triplet | Baseline before (ns) | Candidate (ns) | Baseline after (ns) | Ratio | Drift | Output SHA-256 prefix |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `dsv4_hc_pre` | 1 | 1 | 704.09 | 704.02 | 704.08 | 0.9999 | 0.00% | `680aca77ba6b819a` |
| `dsv4_hc_pre` | 1 | 2 | 704.05 | 704.03 | 704.02 | 1.0000 | 0.00% | `680aca77ba6b819a` |
| `dsv4_hc_pre` | 1 | 3 | 704.05 | 704.05 | 704.06 | 1.0000 | 0.00% | `680aca77ba6b819a` |
| `dsv4_hc_pre` | 64 | 1 | 3455.25 | 3455.44 | 3517.37 | 0.9911 | 1.78% | `1f11f1f0f4cfa665` |
| `dsv4_hc_pre` | 64 | 2 | 3454.85 | 3454.91 | 3507.72 | 0.9924 | 1.52% | `1f11f1f0f4cfa665` |
| `dsv4_hc_pre` | 64 | 3 | 3455.28 | 3477.49 | 3540.81 | 0.9941 | 2.45% | `1f11f1f0f4cfa665` |
| `dsv4_hc_post` | 1 | 1 | 1633.09 | 1625.52 | 1663.50 | 0.9862 | 1.85% | `a981b01258c3640a` |
| `dsv4_hc_post` | 1 | 2 | 1617.49 | 1622.54 | 1625.11 | 1.0008 | 0.47% | `a981b01258c3640a` |
| `dsv4_hc_post` | 1 | 3 | 1617.67 | 1649.18 | 1660.07 | 1.0063 | 2.59% | `a981b01258c3640a` |
| `dsv4_hc_post` | 64 | 1 | 22630.22 | 22696.05 | 22683.34 | 1.0017 | 0.23% | `284c503745987a7b` |
| `dsv4_hc_post` | 64 | 2 | 22631.38 | 22638.73 | 22626.70 | 1.0004 | 0.02% | `284c503745987a7b` |
| `dsv4_hc_post` | 64 | 3 | 22689.88 | 22629.26 | 22792.79 | 0.9951 | 0.45% | `284c503745987a7b` |
| `hc_norm_f16` | 1 | 1 | 2301.30 | 2294.40 | 2292.89 | 0.9988 | 0.37% | `77ffc6a7a025466a` |
| `hc_norm_f16` | 1 | 2 | 2300.75 | 2302.39 | 2292.84 | 1.0024 | 0.34% | `77ffc6a7a025466a` |
| `hc_norm_f16` | 1 | 3 | 2299.28 | 2298.27 | 2301.30 | 0.9991 | 0.09% | `77ffc6a7a025466a` |
| `hc_norm_f16` | 64 | 1 | 6074.09 | 6097.61 | 6088.02 | 1.0027 | 0.23% | `056eac71f9695fc2` |
| `hc_norm_f16` | 64 | 2 | 6061.66 | 6113.21 | 6074.03 | 1.0075 | 0.20% | `056eac71f9695fc2` |
| `hc_norm_f16` | 64 | 3 | 6073.16 | 6081.12 | 6088.05 | 1.0001 | 0.24% | `056eac71f9695fc2` |
| `hc_norm_f32` | 64 | 1 | 8251.87 | 8368.23 | 8251.94 | 1.0141 | 0.00% | `5dbc59a459982210` |
| `hc_norm_f32` | 64 | 2 | 8393.00 | 8233.94 | 8254.84 | 0.9892 | 1.66% | `5dbc59a459982210` |
| `hc_norm_f32` | 64 | 3 | 8243.94 | 8292.78 | 8315.95 | 1.0016 | 0.87% | `5dbc59a459982210` |
| `hc_post_norm_f16` | 1 | 1 | 3528.09 | 3558.24 | 3554.39 | 1.0048 | 0.74% | `4811aac8a02c2b65` |
| `hc_post_norm_f16` | 1 | 2 | 3582.84 | 3552.27 | 3581.41 | 0.9917 | 0.04% | `4811aac8a02c2b65` |
| `hc_post_norm_f16` | 1 | 3 | 3585.43 | 3543.44 | 3566.41 | 0.9909 | 0.53% | `4811aac8a02c2b65` |
| `hc_post_norm_f16` | 64 | 1 | 10136.46 | 10344.93 | 10384.98 | 1.0082 | 2.42% | `7f03aee418eaeaa7` |
| `hc_post_norm_f16` | 64 | 2 | 10368.46 | 10519.12 | 10270.88 | 1.0193 | 0.95% | `7f03aee418eaeaa7` |
| `hc_post_norm_f16` | 64 | 3 | 10369.77 | 10385.51 | 10260.80 | 1.0068 | 1.06% | `7f03aee418eaeaa7` |
| `hc_post_norm_f32` (initial) | 64 | 1 | 15851.26 | 16771.37 | 18676.46 | 0.9715 | 16.36% | `cdbd48e89b3b8a03` |
| `hc_post_norm_f32` (initial) | 64 | 2 | 16832.31 | 17019.12 | 16739.88 | 1.0139 | 0.55% | `cdbd48e89b3b8a03` |
| `hc_post_norm_f32` (initial) | 64 | 3 | 16491.11 | 16434.81 | 16545.45 | 0.9949 | 0.33% | `cdbd48e89b3b8a03` |
| `hc_post_norm_f32` (repeat) | 64 | 1 | 16969.22 | 16730.52 | 16567.74 | 0.9977 | 2.39% | `cdbd48e89b3b8a03` |
| `hc_post_norm_f32` (repeat) | 64 | 2 | 16649.25 | 16515.38 | 16559.27 | 0.9946 | 0.54% | `cdbd48e89b3b8a03` |
| `hc_post_norm_f32` (repeat) | 64 | 3 | 16589.84 | 16777.26 | 16759.53 | 1.0062 | 1.02% | `cdbd48e89b3b8a03` |
