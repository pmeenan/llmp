<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35FUSE: the fused grouped gate+up SwiGLU at prefill

Slice Q35FUSE (M3.5, 2026-11-21), plan item Q35's 8K prefill gap on Qwen3.6-35B-A3B MLX 4-bit
(`q36-35b-mlx`, 0.48 of TensorFold after [Q35PF](../m35-q35pf/README.md)). Bounds and rules:
[prereg.json](prereg.json), written before any screen, gate or quality run. **Status: fused grouped
GLU landed (8K prefill 1.071x main, 0.513 of TensorFold), bit-identical; BF16 input once and BF16
expert outputs not built (open).**

## Census (rule 13; `../m35-q35pf/census.sh native`, spark, main `f5849342`, job `q35fuse-census1`)

Busy ms per 8K prefill (the segment held three prefills; divided by 2.93, the product calls' ratio):

| Op | native (main) | TensorFold (Q35PF) |
| --- | ---: | ---: |
| routed gate/up (`GroupedPipeKernel`, two products) | 717 | 235 (fused gate+up SwiGLU, BF16 input) |
| routed GLU (GGML `unary_gated_op_kernel<op_silu>`) | 70 | (in the fused kernel) |
| routed down (`GroupedPipeKernel`) | 365 | 144 |
| dense affine cuBLAS (dequant GEMM) | 248 | 254 (`qmm_prefill`, with its converts) |
| `ConvertInputKernel` (BF16 input, per product) | 180 | - |
| MoE combine | 118 | 60 |
| GDN chunk | 141 | 158 |
| device route preparation (`RouteKernel`, one per grouped product) | 17 | - |
| whole prefill (wall) | 2,280 | 1,078 |

New tree (the gate job's probe, same census): `GroupedPipeKernel<AffineSplit, true>` 637 ms a prefill
in place of 717 + 70 (gate/up and GLU), down 361; wall 2,100 ms.

## Change

`grouped_glu` (planner pattern, after `vecq_glu`): a routed gate and up `MatMulId` of one reshaped F32
input and the same IDs, read only by their SwiGLU, become `fused.mul_mat_id_glu` where an
implementation takes it. The decode module declares `Template::kGroupedGlu`
(`llmp.decode.grouped_glu.affine.split`, from 17 tokens), implemented by the resident grouped source
only: one device route preparation compacts both weights' experts slot for slot (a second descriptor
table), then `GroupedPipeKernel<D, true>`: each block's 128 weight rows are 64 gate and the same 64 up
outputs interleaved by warp column, so every sum is the grouped pipe's own (same rows, k steps, MMA
order and row scale), and the epilogue stores GGML's CUDA SwiGLU of the pair under `-use_fast_math`
(inline PTX of the five instructions nvcc emits for it on sm_121; the reviewer re-derived them).
`AcceptsGroupedGlu` takes it only where screened: affine split's BF16 form on the GB10 (the pipe's
own screen). One input read and conversion, no gate/up F32 outputs, no GLU pass, one route kernel
fewer.

## Operator screen (spark-b, `decode_templates --case grouped_glu`, 64 reps x 7 batches, job `q35fuse-scr1`)

Fused against the gate and up pipes alone (the GLU pass not counted): K2048 N512 (8 of 256)
1.15-1.46x, K2048 N768 (8 of 128) 1.15-1.39x, K4096 N1536 (8 of 128) 1.26-1.32x, 64 to 4,096 tokens,
uniform and skewed routing, every cell disjoint.

## Speed gate (prereg "speed"; `../m35-q35c9/gate.sh`, spark, refbuild `f5849342`)

Jobs `q35fuse-gate` (rounds 1-2; round 3's TensorFold arm died on a NAS read, `Errno 112`, its
checkpoint not staged) and `q35fuse-gate3` (round 3 again after staging; main ran twice in round 3, so
main has 4 runs). Median [min-max]:

| Cell | new | main | new/main | TensorFold | new/ref (main/ref) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K prefill tok/s | 3,901 [3,885-3,919] | 3,640 [3,611-3,653] | **1.071** | 7,601 | 0.513 (0.479) |
| C1 tok/s | 61.60 [61.35-62.40] | 61.82 [61.33-62.33] | 0.996 | 80.85 | 0.762 |
| C2 | 92.42 [92.18-92.79] | 91.84 [90.64-92.24] | 1.006 | 85.93 | 1.076 |
| C4 | 131.46 [131.42-131.73] | 131.15 [130.90-131.53] | 1.002 | 182.28 | 0.721 |

8K passes (>= 1.05, new's min above main's max); no C1/C2/C4 median below main's min.

Neighbours (`../m35-q35pf/others.sh`, 8K prefill, 3 runs an arm): Ornith 1.5 NVFP4 (`e50b5176`,
spark-b) new 7,089 [7,077-7,106] against main 7,093 [7,087-7,094]: passes (not below main's min).
Qwen3.8-27B MLX 4-bit (`7a8d3e67`, spark) new 1,027.2 [1,026.4-1,027.9] against main 1,031.0
[1,012.8-1,032.6]: passes. gpt-oss-120b (`86c33c0c`) and GLM-4.7-Flash MXFP4_MOE (`7553a485`):
not measured. The harness's F17 prompt IDs come from Qwen's vocabulary, and both aliases refuse them
with 400 (0 prompt tokens). The fusion cannot select on either: MXFP4 is not declared, and
gpt-oss's SwiGLU-OAI GLU is refused by `AcceptsGroupedGlu`.

## Quality (prereg "quality")

Bit-identical: F17 depth and short dumps of new equal main's row for row (9,215 and 1,023 rows, 0
differing, max |diff| 0; job `q35fuse-qual`, spark).

## Checks

- Targeted (spark-b, GB10): `decode_gpu_test --gtest_filter=*Grouped*` (4; the fused GLU against the
  two pipes' outputs and SwiGLU for every MMA decoder at 64-2,048 tokens, columns past the outputs
  untouched), `decode_selected_grouped_test` (11, incl. `RoutedGluFusesAtPrefillRowsOnly` at 4, 16, 17
  and 64 tokens), `decode_selected_products_test` (26).
- Shared `-LE 'models|timing'` (spark-b, job `q35fuse-fset`): 5,168 of 5,170 passed. The two
  failures were new-pattern bookkeeping, fixed afterwards: the decode declaration count and planner
  pattern coverage (now `PlannerPatternCoverageTest.GroupedGluTakesOnlyBothRoutedProductsOfOneInput`;
  mutation harness exempt as not wired, like `vecq_glu`). On the fixed tree those tests,
  `DecodeSelectedGrouped` and `smoke.boundaries` all pass: 50 of 50 (`q35fuse-ut9`). One skip, read
  with `-V`: `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, the core-profile case.
  `tools/llmp_boundaries.py` reports 0 problems.
- Models (spark, exclusive, `-L models -R "Qwen35|Qwen38"`, job `q35fuse-models2`; Qwen3.8 Flash Next
  MLX's affine experts take the fusion too): 21 of 26 passed. The 5 failures stop before any kernel
  runs, on store state the slice does not touch (no importer or artifact change):
  `ComponentsQwen38Models.EveryInstalledImportMakesItsSpec` expects F32 `ssm_dt.bias`/`ssm_norm`
  formats in `qwen38-modelopt`'s installed import. `Qwen38EngineServingGpu`, `Qwen38MtpKeptGpu`,
  `Qwen38NativePromptGpu` and `Qwen38JoinedMtpGpu` refuse with "fixed serving metadata identity
  changed" for artifact `3d39c092`. Not yet compared against main on the same store.
- Adversarial review (opus): no correctness defect; findings taken: the comment claimed a bitwise unit
  test (the bit check is the dumps'), `RoutedMeasuredIncumbent` added to the pattern, the 16/17-token
  boundary tested, the declaration narrowed to the screened decoder. Not taken: a GPU lowering test of
  the resident GLU call (the model dumps exercise lowering, binding and execution).

## Open

- BF16 input converted once per shared input (dense dequant GEMMs: 180 ms of 2,280; `bf16_inputs`
  would need the dequant GEMM to declare its BF16 RNE arithmetic and take a BF16 input).
- The routed products themselves: fused gate/up+GLU 637 ms and down 361 ms against TensorFold's 235 and
  144 (TensorFold stages raw codes with cp.async and reads a BF16 input; ours decodes in registers at
  64-row tiles). Larger row tiles or a cp.async code stage are the next levers.
- The GLU output written in BF16 for the down product (it rounds its input to BF16: bit-identical,
  needs the planner to know that rounding); BF16 expert outputs into the combine (changes bits).
- Screening the fused GLU for NVFP4 (Ornith) and the other MMA decoders (declared for affine split
  only; `RunGroupedGlu` takes any MMA decoder but act-order).
