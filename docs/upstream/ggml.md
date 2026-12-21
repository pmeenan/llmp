<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GGML and llama.cpp

- **Repository:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
  GGML is developed there and synced with
  [ggml-org/ggml](https://github.com/ggml-org/ggml). MIT.
- **Llmpalooza's pin:** build `b13581`, commit
  `50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb` (2026-12-21, GGML `1.3.0`).
  Before it build `b13046`, `90cbf22e99562f00938dfbc679994686301a49ed`
  (2026-12-07, GGML `1.2.0`), build `b12318`, `7021f7e0993c2bae3860a9b7e6507bead16c90af`
  (slice D3b, 2026-11-12), release `v0.9.0`, `cd959bae99ff4bed22bef2604f45241c09bbb8c8`
  (slice D3a, 2026-11-07), and `v0.6.0`
  ([sources.lock.json](../../third_party/sources.lock.json)). Llmpalooza compiles
  only GGML's tensor code and the CUDA kernels it launches, with its own
  dispatch (D-053, D-077). Its changes are in
  [third_party/patches/ggml/](../../third_party/patches/ggml/): 0001-0003,
  0006, 0008-0010, 0012-0016, 0018-0019, 0021-0035 rebased onto `b13581`
  (29 patches; including `0015-llmp-mxfp8-activations.patch`:
  `GGML_PREC_F8` and Blackwell `mma_block_scaled_e2m1_e4m3` MXFP4×MXFP8 `m16n8k32`
  MMQ path with UE8M0 per-32 scales, guarded under `GGML_LLMP`, `0021` IQ2 occ2,
  `0022` F32 P·V accumulators, `0023` `GGML_MAX_SRC`, `0024` Q4_0 paired F32 key/value unpack + signed-dot fallback,
  `0025` vector attention skips hidden cells and reuses mask loads, `0026` whole tiles for causal prompt
  chunks on GB10 (under `GGML_LLMP` keyed on the queried measured profile,
  `ggml_llmp_measured_profile`, instead of `cc == GGML_CUDA_CC_GB10`; M6 F21), `0027` uniform GB10 MMVQ invariance, `0028` MXFP4 F8 occ2,
  `0029` MMQ add/GLU/Q8 writeback, `0030` fattn process-tile sync, `0031`
  Q-resident K-looping MMA lightning indexer with all-masked tile early skip for
  multi-row prefill (register-K `lightning_indexer_kernel_mma_regk` for aligned
  F16 keys, SMEM-K `mma_prefill` for quantized/unaligned keys, and
  `lightning_indexer_fits_grid` bounds check), `0032`/`0033`, and `0034` 1D expert column groups on fused gate/up MMQ). Dropped as superseded upstream at `b13046`:
  `0007` (fattn empty rows, replaced by upstream `fattn_normalize`),
  `0011` (BF16 `SET_ROWS`, upstream `#32387`),
  `0017` (PDL ordered copies, upstream `#33384` applied `GGML_CUDA_RESTRICT` directly to `ggml_cuda_memcpy_1`),
  and `0020` (NVFP4 scale-tail padding, upstream `mmq.cu` now pads `src1_scale` by `J_best - 1`).
  Previously dropped at `b12318`: `0004` (superseded by upstream's expert tile list,
  [report](../experiments/m35-d3b-ggml-mmq/README.md)). The llama.cpp reference images the quality gates
  use as truth retain their registered pins: most use `v0.6.0`; the D3a
  Gemma likelihood/verify/components, dense row-count and Gemma 3 mtmd
  re-gates use their separately registered `v0.9.0` references
  (tools/reference/images and the D3a report).
- **Last upstream check:** 2026-12-21, build `b13581` (GGML `1.3.0`; rebased
  all 29 patches onto `b13581`, adding `common-*.cuh` umbrella includes and
  `force_d2s6` on `quantize_mmq_q8_1*` so llmpalooza's exact `Q2_K` INT8 MMA and
  ds4 D2R paths retain `D2S6` beside upstream's new `Q2_K`->`Q8_0` `D4` load).
  Previously fixed upstream at `b13046` (2026-12-07, GGML `1.2.0`): flash-attention empty-row 0/0 normalization (`fattn_normalize`,
  dropping patch `0007`), native BF16 `SET_ROWS` (`#32387`, dropping patch `0011`),
  PDL `GGML_CUDA_RESTRICT` on `ggml_cuda_memcpy_1` (`#33384`, dropping patch `0017`),
  and NVFP4 `src1_scale` tail padding (`+ J_best - 1`, dropping patch `0020`).
  Previously fixed upstream since `v0.6.0`: the MMA
  flash attention's combine race (1bb2b9fcb, v0.7.0; also ported to
  llmpalooza's `fattn_mma_q16.cuh` copy), MMQ's src1 and output-ID tail
  reads (fc9ce6b9d, v0.7.0; "Routed MMQ dummy-column scratch padding"),
  the Q8_1 correction sum now built from the quantized values (8fc037672,
  v0.9.0; mirrored in `mul_mat_q_glu.cu`'s quantizing write-back), the
  vector attention's KQ WAR hazard (99db719bd, v0.8.0), and the radix
  top-k on CUDA without CUB (71ad0590f, v0.7.0: patch 0001 no longer
  carries a top-k part). Upstream capability and reported speedups do not
  establish native model support or local performance parity.
- **Before sending anything, read the contribution rules** in
  [README.md](README.md#contributing-to-llamacpp). In short: the owner
  writes issue and PR text himself (no AI-written descriptions), AI-written
  code is disclosed, and a new contributor may have one PR open at a time.
  So the entries below give facts, a repro and a diff pointer, not prose.

Suggested order for PRs, one at a time: the mask pre-pass bound (RE-036),
then ssm_conv's load bound (RE-032), then the null-buffer guard, then the
sinks bound (RE-030).

## TF32 math on F32 products (RE-067)

- **Status:** llmpalooza deviates; report upstream.
- **Upstream:** `ggml_backend_cuda_context::cublas_handle` sets
  `CUBLAS_TF32_TENSOR_OP_MATH`, so cuBLAS rounds the operands of F32 x F32
  products (`cublasSgemm`, `COMPUTE_32F` GemmEx) to TF32. And
  `ggml_cuda_should_use_mmf` takes F32 weights at up to 16 columns on Ampere
  and later, where `mma.cuh` runs `mma.sync ... .f32.tf32.tf32.f32` on the raw
  F32 bits (truncation, not even round-to-nearest).
- **Effect found:** gpt-oss-120b's F32 router at wide prefill steps on a GB10.
  With TF32 on the router alone, the depth score's distance from an exact
  forward on the same weights is 0.464 mean |dNLL| at 4,096 rows against
  0.388 in F32 (PPL +30.3% against +11.8%). The mechanism is not established.
  See the
  [G1 report](../experiments/m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05).
- **Llmpalooza:** its handle uses `CUBLAS_DEFAULT_MATH` (`src/kernels/ggml/cublas.cc`),
  and F32 weights never take MMF: `SelectMulMat` (`src/kernels/ggml/ops.cu`)
  sends them to cuBLAS at 4-16 columns. No GGML patch.
- **Proposed upstream:** keep F32 x F32 products in F32 by default, or at least
  the products of F32 weights.

## F16 P·V accumulation in the tensor-core flash attention (RE-068)

- **Status:** measured by G4 (2026-11-12,
  [report](../experiments/m35-g4-fa-accumulation/README.md)); llmpalooza carries
  patch 0022 (G4b). Still the case at b12318. Ready to report
  upstream with these numbers:
  - Against FP64 at 262,144 cells, relative RMS error is 1.4e-2 (D64, flat)
    and 0.42 (D64, values with a per-channel mean), growing with length.
  - Model-level NLL departs from an F32-accumulating forward beyond its
    chunk spread from 64K on (gpt-oss-120b, Gemma 4 E2B and 26B-A4B).
  - F32 accumulation runs at the F16 MMA rate on the GB10; the cost is
    register pressure. Thin tiles at D256 and up, a DV split at D512 decode
    and an F32 combine keep the worst model cells within a few percent of F16
    (patch 0022; numbers in the report).
  - **Before sending patch 0022 upstream** (it is written for the NVIDIA
    builds llmpalooza compiles, sm_86 and sm_121): the host thins
    `cols_per_warp` to 8 for D256 and up on every architecture, while the
    device thins only under `TURING_MMA_AVAILABLE`. On Volta (32 columns a
    warp) and AMD (16) the combine buffer would be sized for too few rows
    (Volta D512 at 64 columns: 17,408 bytes sized, 69,632 written; hidden
    today by the larger Q/KV buffer it aliases). One host helper that thins
    only on Turing-class NVIDIA is the fix. The launcher's shared-memory
    assert should also count the DV split's static scratch (1,152 bytes at
    D512 1x8).
- **Upstream:** `fattn-mma-f16.cuh`'s `mma_tile_sizes` on Turing-class MMA
  declare `T_C_VKQ` as `tile<16, 8, half2>`: the P·V accumulator, and its
  rescaling at each new running maximum, are F16 whatever precision the node
  requests (`GGML_PREC_F32` is not honoured by this kernel).
- **Effect found:** at a sharp softmax (queries at scale 4), full attention,
  1.1e-2 worst absolute error at 4,096 rows against a direct double
  evaluation, about three times what F16 Q and P explain
  (`GptOssAttentionGpuTest.WideChunksMatchADirectEvaluation`). gpt-oss's BF16
  artifact still passes its model-level truth gate at chunk 4,096.
- **Proposed upstream:** F32 VKQ accumulators when the node asks for
  `GGML_PREC_F32` (the AMD paths already have float `T_C_VKQ` variants).

## Host selector parity in the decode ladder

R6 ports the locked NVIDIA MMVF/MMF selector branches into the vendor-free
`src/kernels/ggml/float_route.cc` to declare actual float-product expansion
before selection. This is upstream-derived MIT code, with ggml-author copyright
and MIT AND Apache-2.0 tags; it is not an independent reimplementation claim.
`FloatExpansionPredicateMatchesPinnedPhysicalRoute` compares 384 physical
shape/type/batch cases against the compiled pinned selector. Keep the helper and
control in sync whenever the GGML pin or CUDA image set changes. Quantized GGML
products retain their separate MMVQ/MMQ routes. No upstream change is proposed.


## Incorporated tokenizer preset data

- **Status:** incorporated data; no upstream patch or report requested.
- **Source:** v0.6.0, `d81235049384534c167caea52b85a694f6103d14`,
  `src/llama-vocab.cpp`, 189,021 bytes, SHA-256
  `18f624c7f5a64f6bd4458248d2cde0ba989cbd46c47b8007be1765e31486c938`.
- **Use:** `src/tokenizer/presets.cc` transcribes expression lists, supported
  aliases and Llama/Tekken semantic defaults. It uses the actual runtime
  expressions, including ASCII contraction classes and GPT4O/Tekken's
  category/class lookahead workaround. HF expressions retain their own
  Unicode semantics. Native matching is an independent bounded compiled VM;
  no upstream matcher code is ported.
- **License:** MIT, Copyright (c) 2023–2026 The ggml authors; the table carries
  `MIT AND Apache-2.0`, and NOTICE/licensing record incorporation.
- **Evidence:** [tokenizer reference provenance](../experiments/tokenizer-reference/README.md)
  retains the historical oracle identities and adds the current-pin Llama 3.2
  metadata-only source and BOS controls. Synthetic HF tests exercise shared
  regex/postprocessor semantics without claiming an official HF Llama asset.
## Prepared ordinary MMVQ dependency overlap

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/mmvq.cu` and `mmvq.cuh`; local patch0009.
- **Observed:** matching full-cohort Gemma3 C2 decode traces have 796 kernels
  per wave and unchanged owner attention. In 30 matching interior waves,
  median GPU span grows 14.801 to 15.328 ms while median inter-wave host gap
  stays 0.689 ms. Ordinary prepared MMVQ replaces VecQ products, losing
  programmatic dependency overlap despite similar summed kernel time.
  Traced durations diagnose the cause; they are not speed-gate samples.
- **Local repair:** the original prepared entry point accepts explicit
  immutable-weight metadata, default false for other callers. Its native
  caller proves dense immutable weights, bounded rows, and disjoint writable
  inputs/output; execution leases retain those weights through completion.
  Only these weights may be prefetched before the existing dependency wait.
  Activations, routing IDs, biases and scales remain after that wait. A
  launch-completion signal after the original dot loop allows the next
  dependent kernel's independent prologue to overlap the reduction/write
  tail. Arithmetic, reduction order, block geometry and quantization remain
  unchanged. Existing CUDA/PTX gates disable these primitives on pre-Hopper
  images, including the discrete sm86 target.
- **Controls:** the ordinary prepared-MMVQ test retains nine source formats
  and rows 1 through 8, exact independent ordinary results, changed-input graph
  replay, guards and immutable descriptor refusal. Dependent consumers also
  check that the launch signal cannot expose unfinished product output.
  Native build, actual GPU controls and matched speed remain required before
  adoption; no new quality qualification or performance result is claimed.

## Gemma query scale lost during HF-to-GGUF conversion

- **Status:** open; inspected at the pinned release, not reported upstream.
- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `conversion/gemma.py`, `Gemma2Model.set_gguf_parameters` and
  `Gemma3Model.set_gguf_parameters`; `gguf-py/gguf/gguf_writer.py` already
  has `add_attention_scale`, emitting `{arch}.attention.scale`.
- **Problem:** HF configs state `query_pre_attn_scalar`, but these exporters
  omit it. The matching `src/models/gemma2.cpp` and `gemma3.cpp` loaders
  recover the 27B scale from 46/62-layer model identities rather than
  the exported semantics. A consumer cannot recover a modified checkpoint's
  intended scalar from its head dimension or name.
- **Repro inputs:** `unsloth/gemma-2-27b-it` at
  `c3d7bab17f14fbda4ad59f1dec764eb7562c7e55` has scalar 144 and head
  dimension 128. `unsloth/gemma-3-27b-it` at
  `7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` has text scalar 168 and
  head dimension 128. Their config/index metadata was inspected without
  downloading weights. Writing GGUF parameters currently loses that
  distinction; no full conversion or numerical run is claimed here.
- **Suggested fix:** validate the config scalar as finite and positive,
  then call `self.gguf_writer.add_attention_scale(scalar ** -0.5)` in
  each exporter. Have the loaders prefer this existing metadata key over
  the historical layer-count rule. Test both 27B scalars, a custom scalar
  at another depth, and malformed/nonpositive scalars.
- **Llmpalooza route:** native HF normalization consumes the authoritative
  scalar directly. Its GGUF mappings also accept explicit `attention.scale`;
  an ambiguous legacy 27B export without it refuses with missing semantics.
  This does not add Python conversion to native import or serving.

## gpt-oss YaRN correction range: `truncate: false` dropped and rounded

- **Status:** open; inspected at the pinned release, not reported upstream.
- **Pin:** `d81235049384534c167caea52b85a694f6103d14`: `convert_hf_to_gguf.py`
  writes gpt-oss's `rope.scaling.{type,factor,original_context_length,
  yarn_beta_fast,yarn_beta_slow}` but no truncation key;
  `ggml/src/ggml.c` `ggml_rope_yarn_corr_dims` floors and ceils the
  correction range for every model; `src/models/openai-moe.cpp` passes
  the betas straight to `ggml_rope_ext`.
- **Problem:** every `openai/gpt-oss-*` `config.json` states
  `rope_scaling.truncate: false` (OpenAI's reference implementation and
  transformers' `_compute_yarn_parameters` keep the range unrounded). For
  head dim 64, base 150000, factor 32, original context 4096 and betas
  32/1, the range is 8.09 to 17.40 unrounded and 8 to 18 rounded: 9 of
  the 32 rotary pairs (9 to 17) get another frequency, by 0.3% to 43%
  (transformers' own `inv_freq` for both,
  [golden](../experiments/m35-gpt-oss-120b/golden/gpt_oss_yarn_golden.json)).
- **Suggested fix:** have the converter write the truncation flag (a
  `rope.scaling.yarn_truncate` key), and `ggml_rope_ext` take it (or the
  two correction dims directly), the default staying rounded.
- **Llmpalooza route:** `RopeParams::yarn_unrounded` (src/ir/op.h), set by
  the gpt-oss mapping from `rope_scaling.truncate`, or gpt-oss's own
  definition (unrounded) where a GGUF does not say; GGML's rope carries it
  in op word 12 to the owned launcher (`rope_scaled.cuh`).

## MMA head 192 configuration (RE-060)

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/fattn-mma-f16.cuh` configuration tables.
- **Observed on Spark:** instantiating `<192,192,8,1>` fails at compile
  time with zero-sized KQ/V tiles and division by zero in device assertions.
  Only Q/K192 with V128 is present in the locked tables.
- **Local extension:** patch0008 adds equal192 at query columns8 and32.
  Full96-half2 K/V/combine tiles divide both192-wide heads exactly; the
  neighboring192/128 entry supplies threads and KV batch geometry. Existing
  configurations and valid-element arithmetic are unchanged. Occupancy is
  queried from CUDA, not claimed from the table's target. The original
  192/128 case and equal192 vector remain available. A separate upstream
  compile-size pruning guard also excludes all group-one192 kernels; the
  patch narrowly permits V128/192 at columns8/32 through that guard. The
  initial table-only patch compiled but aborted in this guard on Spark.
  Existing group8/group16 variants remain unchanged.
- **Vector tail bound:** fattn-vec.cuh writes128 values per final iteration;
  D192 has only64 values left in its second iteration. The new per-index
  bound prevents64 out-of-range shared reads and output writes, preserving
  every valid-element expression and existing power-of-two head behavior.
  This is exposed by the added D192 vector instantiation, not a claim that
  upstream's usual selection runs that specialization. GPU parity tests
  check output guards; the screen uses corrected vector192.
- **Provenance:** MIT AND Apache-2.0 sidecar; patch SHA-256
  `db938628b2da71ed5deb4d3f32493eef6681f3a710cb6513c48e49464210cd21`,
  resulting GGML tree
  `620c8c8bdcd84ba26cebca77093a0ebb3fb6ae315adea6ad32ffa6f266494d28`.
  No upstream pin refresh. Performance qualification is separate from the
  geometric derivation.
- **Qualified on GB10:** the common-head CPU-reference/guard controls
  passed; the fixed D192 prefill screen reported median MMA/vector ratios
  0.156830 uncaptured and 0.159607 captured, relative RMS0.00079151713.
  Actual128-thread CUDA resources were25,600 dynamic shared bytes,
  0 static bytes,222 registers and2 resident blocks per SM. Full inputs,
  protocol, allocation accounting and provenance are in the
  [kernel report](../experiments/m36-review-kernel-gates/README.md).
  No sm86 execution or whole-model speed claim.

## Empty CUDA SoftMax rows (RE-055)

- **Status:** local shared primitive correction; no upstream issue submitted.
- **Source finding:** the pinned `softmax.cu` subtracts an all-negative-infinity
  row maximum, then normalizes NaNs in both the ordinary row kernel and the
  cooperative column kernel. The shared CPU reference defines that row as zero.
  This was found by source inspection before the masked-attention GPU retry;
  it is not a claimed measured CUDA failure.
- **Correction:** [patch 0006](../../third_party/patches/ggml/0006-llmp-softmax-empty-rows.patch)
  guards only the two final stores by the reduced maximum and denominator.
  Finite-row arithmetic, launch selection, synchronization and workspace remain
  unchanged. The existing MIT attribution is retained; the upstream pin and
  compiled source set are unchanged.
- **Regression:** the masked-attention representative includes an entirely
  masked query in both the primitive and optimized arms, with complete finite
  outputs and independent scalar checks. It exercises the ordinary SoftMax
  path; cooperative-column runtime coverage remains separate.

The first actual retry completed the primitive small graph's ten calls, including
its empty row, then refused the first optimized graph's nonfinite output.
The pinned MMA direct writeback, both stream-k fixups and parallel-results
combine also divide an empty row's zero numerator by its zero denominator.
[Patch 0007](../../third_party/patches/ggml/0007-llmp-fattn-empty-rows.patch)
guards those final normalizations with a positive denominator. It leaves every
positive-denominator expression and nonfinite numerator unchanged, so the
separate out-of-range F16 operand control is not hidden. No additional kernel,
launch, scratch, mask-scan rule or precision conversion is introduced. Actual
qualification of this second correction remains part of the attention screen.

**D3a copy regression (2026-11-07).** The local F16-query copy,
`src/kernels/ggml/fattn_mma_q16.cuh`, had not mirrored patch 0007's direct
writeback guard. Sparse empty rows with sinks did not expose it: the sink
keeps the denominator positive, while a stream-K fixup can apply the shared
final guard instead. A bounded no-sinks control uses D512, 65 query rows,
64 heads, 256 zero K/V rows, and an all-`-inf` mask: 72 output tiles across
48 blocks include complete tiles that normalize inline. Before the correction,
only 786,432 of 2,129,920 F16-query outputs were zero; F32-query outputs were
all zero. Mirroring the exact positive-denominator conditional makes every
output zero in both arms and retains the positive-value expressions. This is
our copy's omission, not a new upstream defect. The test scales its output
tiles with the device's SM count, and the expanded sparse, ragged and PDL
controls pass too. See the
[before/after receipt](../experiments/m35-d3a-ggml-v090/attention-noindex-q16-guard.json).

## Shared spatial build subset

The owned build subset also compiles the pin's `conv2d.cu` and
`upscale.cu`. Shared typed spatial graphs select direct F32 convolution and
nearest upsampling through llmpalooza's existing registry, lowering and launch
context. No GGML backend dispatcher or intermediate BF16 conversion is
introduced. Physical validators reject unsupported source encodings, strides,
parameters and aliases. There is no measured speed claim.

## `ggml_cuda_op_conv2d` stages F32 operands as F16 since b13046 (patch 0033; candidate)

- **Status:** llmpalooza patch; worth proposing upstream as an exposed direct F32 entry point.
- **Found:** 2026-12-17 (M6 F27a), pin b13046 (RE-119).
- **Problem:** b13046 rewrote the conv2d launcher as an implicit GEMM: wherever the device has
  tensor-core MMA (or cuBLAS, for pointwise) it converts the padded F32 input and an F32 kernel
  to F16 in the pool and keeps split-K partials there. A caller asking for F32 convolution gets
  F16 arithmetic and an unannounced pool draw; llmpalooza's F32 VAE tiles left their
  independent F64 enclosure.
- **Change:** patch 0033 exposes the pinned direct kernel (the launcher's own fallback,
  unchanged) as `ggml_cuda_op_conv2d_direct`: F32 arithmetic, no pool draw.
- **Links:** `third_party/patches/ggml/0033-llmp-conv2d-direct-f32.patch`, `RE-119`.

## Equal-width partial native owner attention

- **Status:** Llmpalooza opt-in derivative, not an upstream submission. C5 model
  recovery and N5/N6 operator evidence are bounded; unequal-width support is open.
- **Source:** `src/kernels/ggml/fattn_owner_partial_kernel.cuh` derives the MMA
  outer work loop and uniform/general fixups from the b10964 source,
  `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`, under MIT. The file retains GGML
  copyright and adds Apache-2.0 for llmpalooza's ownership/address adaptation.
- **Preserved arithmetic:** original `process_tile` helper, global block grid,
  metadata slots and descending combination order. Work is clipped to an active
  sequence range; fixups decode the original block-start owner and subtract the
  owner offset only for local destination addressing. No softmax/MMA alteration.
- **Range identity:** normalization of the copied uniform/general fixup range
  reconstructs SHA256 `d5583c5358e46bbc137347a80c44bcdc3994f246fb78bbc3b18085de6bdc9be8`
  from pinned `ggml/src/ggml-cuda/fattn-common.cuh`. Upstream main source range is
  in `fattn-mma-f16.cuh`; the independent-root predecessor remains unchanged.
- **Evidence and limit:** [partial owner report](../experiments/gemma-partial-owner-attention/README.md).
  Short root views cannot be made safe solely by KV_max/masking because the
  original tile helper preloads and executes a final iteration; common padded
  read widths are therefore required. No request to upstream has been sent.

## Native Gemma3 text descriptor graph port

- **Status:** checked state/graph/plan foundation; 13 focused CPU/no-launch
  controls pass. Actual model execution/reference qualification remains pending.
- **Port:** `src/kernels/ggml/gemma3_graph.cc` derived the text graph and GeGLU
  build-FFN arithmetic from exact v0.6.0/d81235049384534c167caea52b85a694f6103d14
  `src/models/gemma3.cpp` and `src/llama-graph.cpp`. MIT AND Apache-2.0 and GGML
  authors' copyright were retained; independent slot/state/placement mechanics
  were native. No upstream backend runtime, allocator, dispatcher or kernel
  change was incorporated. The file was deleted in M3.6 (slice G1d) with the
  M3 Gemma runners: the shared components describe the graph as data.
  [Contract and scope](../gemma3.md).

## Native Gemma assistant graph port

- **Status:** native component foundation; no upstream kernel change or
  assistant serving/speculation qualification.
- **Llmpalooza port:** `src/kernels/ggml/gemma4_assistant_graph.cc` ported the pinned
  `src/models/gemma4-assistant.cpp` pre/post-projection, Q-only blocks,
  sandwich normalization, GeGLU-tanh and readonly shared-cache attention into
  native independent-slot descriptors. Its MIT AND Apache-2.0 header retained
  the GGML authors' copyright. The file was deleted in M3.6 (slice G2d) with
  the M3 Gemma 4 runner; the shared components (`attention.borrowed`,
  `embedding.projected`) describe the graph as data, and the files that port
  its arithmetic carry the same notice (docs/licensing.md). No backend
  runtime, allocator or dispatcher was copied. Prepared archive bytes, source
  pin and CUDA flags are unchanged.
- **Evidence:** [bounded component controls](../experiments/gemma-assistant-execution/README.md)
  compare original-image C1 complete heads/projections at identical frozen
  stage-zero operands, with source/output own repeats frozen before oracle
  exposure. Native-target chain and optimized-batch qualification remain open.

## Standalone Gemma routing and scaled reduction

- **Status:** no upstream numerical change. The bounded Gemma26 serving
  recipe selects both units: llmpalooza's graph plan matches the routing and
  reduction subgraphs and dispatches them to the unchanged
  `ggml_cuda_op_topk_moe` and `ggml_cuda_op_moe_weighted_reduction`.
- **Llmpalooza change:** build patch 0002 adds the pinned original `topk-moe.cu`
  and `moe-weighted-reduction.cu` to the existing CUDA target, preserving
  its fast-math flags and MIT notices. The source lock records their compiled
  scope and the newly prepared tree; targeted source contracts authenticate
  the original four implementation/header files and actual compile inventory.
- **Native contract:** checked caller-funded F32 routing for 128 experts/top
  eight retains the existing full ARGSORT-root pitch and the exact 2^-14
  normalization clamp. Only the first eight IDs are initialized; full-sort
  consumers must use the primitive chain. The three-input scaled ordered
  reducer is bounded to Gemma's width 2,816 and eight selected experts.
- **Evidence:** the [primitive controls](../experiments/gemma-moe-primitives/README.md)
  compare literal full outputs with the exported original pinned-image CUDA
  operators, without rebuilding reference floating kernels. This does not
  establish whole-model quality, speed, or production policy.

## MMVQ reads rounded output rows (RE-045)

- **Status:** pinned limitation, guarded by llmpalooza's launch plan; current
  upstream master has not been checked for this finding.
- **Found:** 2026-10-04 during independent review of legacy quant primitives.
- **Problem:** pinned `mmvq.cu` dots every selected rows-per-block row even
  in the final partial block. Q5_1 K704/N129 on GB10 selects four rows:
  the final block reads three additional 528-byte rows, while the canonical
  512-value tail funds only 384 bytes. No faulting launch was needed to
  establish the source bounds violation.
- **Llmpalooza's workaround:** ordinary MMVQ derives the pinned host-table/type/
  small-K geometry and refuses N not divisible by the selected row block,
  for all compiled types, before submission. Its own row-invariant kernel
  receives actual N and guards reads, prefetch and writes; partial rows and
  output-stride gaps are tested with canonical padding only.
- **Proposed action:** before upstreaming, verify current master, then pass
  actual N to the dot loop and bound its row reads. No upstream numerical
  source patch is carried in this slice. See the
  [bounded controls](../experiments/m35-legacy-quants/README.md).

## 32-bit strides: flash attention's mask and `ggml_permute` (RE-037)

The pinned quantized products have a related limit: MMQ's `offset_x`
(`mmq.cuh:1061,1155,1239`) and MMVQ's `kbx_offset`
(`mmvq.cu:697,895`) are signed 32-bit native quant-block indices, even
though their host arguments use wider integers. Llmpalooza now validates the
combined row/channel/sample block span and the final padded 512-value step,
not just each stride. For example, Q5_1 [512,128,3] with a whole-block expert
pitch of 2^30 blocks passes individual stride checks but expert 2 starts at
2^31, which cannot be indexed. Host-only boundary and planning controls
prove refusal without submitting an unsafe operation. This is a native
operand-check correction; no additional numerical source patch is carried,
and current upstream master has not been checked.

- **Status:** `ggml_permute`: fixed upstream after the pin, in #29227
  (`c21284cdf`, in master `8019dc563`, b11254); it comes with the pin bump.
  Flash attention's `int32_t` `nb31` and `nb32`: unchanged at `8019dc563`
  (`fattn-mma-f16.cuh:1828`); carried, no action (unread while `ne32` is 1).
- **Found:** 2026-09-29, pin `b29c606e2`, `spark-b`, Qwen3.8 at 147K–262K
  tokens.
- **Problem:** `ggml_permute` computes a view's `nb` in `int`, so a
  permuted F32 tensor of 2^31 bytes or more gets a wrapped plane stride
  (seen: 18446744071572553728 for Qwen3.8's expanded QSA scores, [3,584,
  150,528]). `flash_attn_ext_f16`'s launch takes `nb31` and `nb32` as
  `int32_t`; the MMA kernel reads the mask only through `nb33` (int64)
  with `ne32` = 1, so nothing reads a truncated value there today.
  llama.cpp's 512-row micro-batches stay far under both.
- **Llmpalooza's workaround:** its operation checks refuse such strides, and
  Qwen3.8's chunk bound keeps every F32 [n_kv, rows] tensor under 2^31
  bytes (RE-037); DeepSeek V4's keeps its F16 attention mask under it
  (4,029 rows at 1,048,576 positions).
- **Proposed action:** take #29227 with the pin bump; then the chunk bound
  can follow the flash-attention mask (F16) alone.

## Concat's two kernels have different grid limits (RE-038)

- **Status:** no upstream action; a llmpalooza-side check, fixed.
- **Found:** 2026-09-29, pin `b29c606e2`, `spark-b`, DeepSeek V4 past ~52K
  positions.
- **What:** `concat_cuda` (`concat.cu:142-196`) runs `concat_cont`, a
  one-dimensional grid, for operands contiguous in their first three
  dimensions, and the per-row `concat_non_cont` (a `dim3(ne1, ne2, ne3)`
  grid, so at most 65,535 channels) otherwise. Upstream is correct;
  llmpalooza's `CheckConcat` applied the per-row kernel's limits to both and
  refused DeepSeek's CSA concatenation past 65,535 cells. The check now
  follows the dispatch.
- **Proposed action:** none.

## Flash attention's mask pre-pass reads past the mask's last row (RE-036)

- **Status:** open.
- **Found:** 2026-09-29, pin `b29c606e2`, `spark` (GB10):
  `llmp-runtime chat` with 4,096-row prefill chunks on 2,164- and
  2,362-token prompts (one chunk of that many rows each); the RE entry has
  the observation.
- **Problem:** from 1,024 query rows, `launch_fattn` runs
  `flash_attn_mask_to_KV_max<ncols1>` (`ggml/src/ggml-cuda/fattn-common.cuh`,
  about lines 666–706 at the pin). Each block reads whole tiles of `ncols1`
  mask rows (up to 8) with no bound on the query row count. When the row
  count is not a multiple of `ncols1`, the last tile reads up to
  `ncols1 − 1` rows past the mask. llama.cpp never shows it: its default
  micro-batch is 512 rows, below the pre-pass threshold, and a larger batch
  over-reads into its compute buffer. It does not pad the mask.
  Repro: attention with, for example, 1,025 query rows and a mask of exactly
  1,025 rows, run under `compute-sanitizer --tool memcheck`, or with the mask
  ending at an unmapped page.
- **Llmpalooza's workaround:** the kernel checks refuse such shapes
  (`src/kernels/ggml/fattn_mma.cu`, "the mask pre-pass reads whole column
  tiles past the mask's rows"; `src/kernels/ggml/validate.cc`, "the mask row
  the pre-pass reads"), and the runtime (`src/runtime/prefill.h`) runs a
  chunk of 1,024 rows or more in whole 8-row tiles and its few leftover rows
  as a chunk of their own. The harnesses' `--max-rows` runs are not split
  and are refused instead. Cost: at most one extra chunk of under 8 rows
  per prompt.
- **Upstream master:** unchanged on CUDA at `8019dc563` (2026-09-29).
- **Upstream refs:** Metal fixed the same bug in
  [#29220](https://github.com/ggml-org/llama.cpp/pull/29220) (merged
  2026-09-21). Nothing open for CUDA.
- **Proposed action:** a small PR that passes the query row count to the
  pre-pass and bounds its row index. Cite #29220 as precedent. About an
  hour, plus a test in `test-backend-ops` at 1,025 rows.
- **Links:** RE-036 in [rough-edges.md](../rough-edges.md).

## ssm_conv reads up to 31 floats past its window (RE-032)

- **Status:** open.
- **Found:** 2026-09-28, pin `b29c606e2`, `spark-b`.
- **Problem:** in `ggml/src/ggml-cuda/ssm-conv.cu`, past 32 tokens the
  launcher splits the tokens into 32-token blocks, and
  `ssm_conv_long_token_f32` loads `d_conv − 1 + 32` columns of each channel
  into shared memory whatever the block's real token count (`local_n_t`).
  The last block of the last channel reads up to `(32 − n_t % 32) % 32`
  floats past the window. Only the loads are unbounded: the outputs use
  loaded columns below `local_n_t + d_conv − 1`, so results are right.
  Repro: `ssm_conv` with 40 tokens (d_conv 4, 128 channels) under
  `compute-sanitizer --tool memcheck`: 25 invalid global reads, 13–17 bytes
  past the allocation.
- **Llmpalooza's workaround:** `CheckSsmConv`
  (`src/kernels/ggml/validate_ext.cc`) refuses more than 32 tokens that are
  not whole 32-token blocks. The unfused Qwen3.8 graph pads such windows to
  whole blocks (`src/kernels/ggml/qwen38_graph.cc`). The default fused graph
  uses `llmp.gdn.conv`, which does not over-read, so only `--unfused`
  pays for the padding.
- **Upstream master:** unchanged at `8019dc563`.
- **Upstream refs:** none found.
- **Proposed action:** a PR bounding the shared-memory load by the window's
  columns, about a one-line condition. Under an hour.
- **Links:** RE-032 in [rough-edges.md](../rough-edges.md);
  [qwen38-native](../experiments/qwen38-native/README.md).

## Weights without a backend buffer assert in the MMQ and MMVQ padding clear

- **Status:** open (llmpalooza carries the guard in its patch).
- **Found:** 2026-09 (M2), pin `b29c606e2`.
- **Problem:** `ggml_cuda_mul_mat_q` (`ggml/src/ggml-cuda/mmq.cu`) and
  `ggml_cuda_mul_mat_vec_q` (`mmvq.cu`, about line 1471 at the pin) call
  `ggml_backend_buffer_get_usage(src0->buffer)` to decide whether to clear
  padding, with no null check. A tensor whose `buffer` is null (valid for
  tensors that point at memory GGML does not own) trips the assert inside
  that call.
- **Llmpalooza's workaround:** `third_party/patches/ggml/0001-llmp-adaptations.patch`
  adds `src0->buffer != nullptr &&` under `GGML_LLMP`. No cost.
- **Upstream master:** still no null check at `8019dc563`.
- **Upstream refs:** none found.
- **Proposed action:** a tiny PR adding `src0->buffer &&` to both
  conditions. It lets llmpalooza drop two hunks. Minutes of work, but it spends
  the one open PR slot, so send it after the two above.
- **Links:** the patch above.

## Tensor-core flash attention reads sinks past the last head (RE-030)

- **Status:** open.
- **Found:** 2026-09-28, pin `b29c606e2`, `spark-b`.
- **Problem:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh` groups 8 query heads
  per tile (`ncols2`) and reads `sinks_f[jc % ncols2]` from each group's
  first head (lines 1402 and 1889 at the pin) with no bound. When query heads
  per KV head are not a multiple of 8, the last group reads past the sinks
  tensor. Repro: sinks, 24 query heads over 2 KV heads, D = 256, and a
  24-float sinks tensor ending flush against an unmapped page: an illegal
  address (llmpalooza's probe in `tests/unit/ggml_ext_ops_test.cc`). In
  llama.cpp the sinks sit inside a larger weight buffer and feed only
  discarded heads, so nothing shows.
- **Llmpalooza's workaround:** `CheckFlashAttnMma`
  (`src/kernels/ggml/validate_ext.cc`) refuses sinks unless the ratio is a
  multiple of 8. DeepSeek V4 (64) passes, and Qwen3.8 has no sinks, so there
  is no cost for current models.
  The owner-root recipe (`fattn_owner_common.cu`, F4a, 2026-11-14) takes
  sinks only on tiles of one head or of 8 heads where 8 divides the ratio
  (gpt-oss's 64 over 8), and refuses any other group.
- **Upstream master:** unchanged at `8019dc563` (`sinks_f[jc % ncols2]`).
- **Upstream refs:** none found.
- **Proposed action:** a small issue and PR bounding the read by the head
  count. Low priority.
- **Links:** RE-030 in [rough-edges.md](../rough-edges.md).

## Radix top-k breaks ties nondeterministically (RE-031)

- **Status:** carry: both models' default fast plans select with
  llmpalooza's own kernels, ties to the lower index (Qwen3.8's at any depth
  since long context's phase 2); their reference (`--exact`) and unfused
  forms still use GGML's top-k.
- **Found:** 2026-09-28, pin `b29c606e2`, `spark-b`; DeepSeek V4 on
  2026-09-29, `spark`.
- **Problem:** for rows over 1,024 columns, the radix select in
  `ggml/src/ggml-cuda/top-k.cu` (lines 170–173 at the pin; llmpalooza builds it
  without CUB, as HIP does) compacts elements equal to the threshold with
  `atomicAdd`, so which of several tied values land in the top k depends on
  timing. Qwen3.8's QSA indexer scores blocks of 4 cells, so every score
  appears four times, and many are zero after ReLU. The selection, and so
  the attention, changes run to run past 2,051 cells: in 7 of 12 reruns of
  one 8,192-token prefill, logits differed from position 5,120 on.
  DeepSeek V4's lightning indexer (`ggml_top_k` of 512 over its compressed
  cells, the radix path past 1,024 of them, so past 4,096 positions) hits
  it too: one 8,088-token prefill gave one of two last rows (top logit
  22.639 or 22.914) across 7 runs, and with the radix gather replaced by an
  index-ordered one (one thread a row, scanning the columns in order) 6 of
  6 runs repeated exactly.
- **Llmpalooza's workaround:** DeepSeek V4's fast plan (the default) scores and
  selects with llmpalooza's `llmp.dsv4.lid_topk`
  (`src/kernels/ggml/dsv4_sparse.cu`), ties to the lower row: its 32K run
  repeats bit for bit (long-context phase 2); `--exact on` does not. For
  Qwen3.8, the default fast graph selects with llmpalooza's `llmp.qsa.topk`
  (`src/kernels/ggml/llmp_ops.h`, `qsa_sparse.cu`), which keeps the lower cell among equals at any depth
  to its configured 262,144 (a radix select over tiles of 8,192 blocks,
  then over the tiles' candidates), and attends the kept cells alone
  (`llmp.qsa.attn`): its 64K and 128K runs repeat bit for bit
  ([long-context](../experiments/long-context/README.md#phase-2-qwen38-flash-next-flat-with-depth)).
  Until phase 2 its selection held the scores in 32 KiB of shared memory
  and fell back to GGML's top-k past 8,192 blocks. The `--exact` and
  `--unfused` graphs still select with GGML's top-k and are not
  repeatable past 2,051 cells.
- **Upstream master:** unchanged at `8019dc563`. The CUDA path with CUB uses
  CUB's top-k with `determinism::not_guaranteed`.
- **Upstream refs:** issue
  [#28497](https://github.com/ggml-org/llama.cpp/issues/28497) (Qwen3.8 QSA
  over 2,051 cells). A maintainer says it is within `ggml_top_k`'s
  contract. The reporter proposes top-k over the block scores, then
  expanding. A deterministic radix PR,
  [#28871](https://github.com/ggml-org/llama.cpp/pull/28871), was closed
  unmerged under the AI-text policy.
- **Proposed action:** in llmpalooza, a long-context slice extends its own
  selection past 32K cells, selecting over the block scores with ties
  broken by index. TensorFold's tiled select is a model
  ([tensorfold.md](tensorfold.md#upstream-techniques-to-adopt), PR #93).
  DeepSeek V4's is done (above). Upstream, optionally a short comment on
  #28497 by the owner.
- **Links:** RE-031 in [rough-edges.md](../rough-edges.md);
  [qwen38-native](../experiments/qwen38-native/README.md#results-second-pass).

## The graph object trips UBSan on creation (RE-021)

- **Status:** fixed upstream at
  [ggml-org/ggml#1644](https://github.com/ggml-org/ggml/pull/1644), synced
  to llama.cpp in [#29396](https://github.com/ggml-org/llama.cpp/pull/29396)
  (`bced4595b`, 2026-09-24).
- **Found:** 2026-09-27, pin `b29c606e2`, `spark-b`, the `cross-asan` build.
- **Problem:** `ggml_graph_nbytes` advanced a null pointer (`ggml.c:7424`),
  so `ggml_new_graph_custom` ended the process under UBSan.
- **Llmpalooza's workaround:** Llmpalooza builds no `ggml_cgraph`. Its fusion gates
  take a node list (`src/kernels/ggml/fusion.h`). No cost now.
- **Proposed action:** none. At the next pin bump, mark RE-021 fixed.
- **Links:** RE-021 in [rough-edges.md](../rough-edges.md).

## Type traits call row decoders through a mismatched function type

- **Status:** not reported; upstream's pattern since the type traits began.
- **Found:** M3.6 (G3a review), pin `d81235049`, the `cpu-asan` build: Clang's
  `-fsanitize=function` (part of `-fsanitize=undefined`) ended every test
  that decodes a quantized row through the traits.
- **Problem:** `ggml/src/ggml.c`'s `type_traits` table casts each decoder to
  `ggml_to_float_t`, which takes `const void *`, while the decoder is declared
  with its block type, for example
  `.to_float = (ggml_to_float_t) dequantize_row_q4_0` with
  `dequantize_row_q4_0(const block_q4_0 *, float *, int64_t)`
  (`ggml-quants.h`); `ggml_fp16_to_fp32_row` likewise. Calling a function
  through a pointer to a different function type is undefined behaviour in C,
  and the sanitizer checks the call against the callee's own type.
  `from_float_ref` entries have the same shape.
- **Llmpalooza's workaround:** the sanitized builds compile
  `llmp_ggml_base`'s C files with `-fno-sanitize=function` (root
  `CMakeLists.txt`, after `llmp_sources_add()`), so the decoders carry no
  type prefix and the calls (`src/kernels/reference/decode.cc` and the
  tests) go unchecked. Nothing else changes; no GGML source is patched.
- **Proposed action:** none required. An upstream fix would declare each
  decoder with `const void *` and cast inside, or give the table typed
  wrappers; worth an issue only if upstream runs UBSan with
  `-fsanitize=function`.

## Broadcast ops abort on strides above 2^32 elements (RE-011)

- **Status:** won't fix (the 32-bit limit is deliberate).
- **Found:** 2026-09-22, stable-diffusion.cpp `c92d73c` on GGML `8846b79`,
  `spark-b`, a 2048² Qwen-Image VAE decode.
- **Problem:** `GGML_ASSERT(s02 <= UINT32_MAX)` in
  `ggml/src/ggml-cuda/binbcast.cu` (line 270 then).
- **Llmpalooza's workaround:** none needed: llmpalooza's image path uses its own
  kernels (`src/kernels/image/`).
- **Upstream master:** unchanged at `8019dc563`; the asserts are intended
  ([#24706](https://github.com/ggml-org/llama.cpp/issues/24706)).
- **Proposed action:** none.
- **Links:** RE-011 in [rough-edges.md](../rough-edges.md).

## MMVQ's launch depends on the column count, so batched rows differ from single rows (RE-033)

- **Status:** won't fix (by design upstream).
- **Found:** 2026-09-28, pin `b29c606e2`, `spark-b`.
- **Problem:** `calc_nwarps` and `calc_rows_per_block` in `mmvq.cu` depend on
  `ncols_dst`, so a column of a multi-column product is reduced in a
  different order than the same column alone. A speculative verify of k + 1
  rows is not bit-identical to k + 1 decode steps.
- **Llmpalooza's workaround:** only under `--exact on`, the row-invariant plan
  (`src/kernels/ggml/mmvq_rows.cu`, D-092). Its verify ran at 28.75 and
  29.70 tok/s against 29.85 and 34.05 batched. The default plan batches.
- **Upstream master:** unchanged at `8019dc563`.
- **Upstream refs:** open issues
  [#25618](https://github.com/ggml-org/llama.cpp/issues/25618) and
  [#28111](https://github.com/ggml-org/llama.cpp/issues/28111).
- **Proposed action:** none.
- **Links:** RE-033 in [rough-edges.md](../rough-edges.md);
  [dspark](../experiments/dspark/README.md).

## Extra graph outputs or eval callbacks change the CUDA plan (RE-010, RE-006)

- **Status:** won't fix (fusion and CUDA-graph behaviour, not a kernel bug).
- **Found:** 2026-09-21/22, pin `b29c606e2`, GB10, Gemma 4 26B A4B.
- **Problem:** adding graph outputs, or an eval callback at a fused node,
  changes which fusions qualify and the compute-buffer layout, and with them
  the logits.
- **Llmpalooza's workaround:** none needed in llmpalooza, which owns its plans.
  Reference captures read routes at a fusion boundary
  ([fused-routes](../experiments/fused-routes/README.md)).
- **Proposed action:** none.
- **Links:** RE-006 and RE-010 in [rough-edges.md](../rough-edges.md).

## SWA sequence state saves "successfully" but cannot be reused (RE-004, RE-007)

- **Status:** open (upstream master not checked).
- **Found:** 2026-09-21, pin `b29c606e2`, GB10, Gemma 4 26B A4B, llama.cpp
  server.
- **Problem:** with default (windowed) SWA, a slot save and a fresh-process
  restore both report 627 tokens, yet the next request re-processes all
  639 prompt tokens (RE-004). Serializing one sequence drops cells outside
  the final SWA window (`src/llama-kv-cache.cpp:2080` at the pin), so a
  restored snapshot lacks positions a rolled-back prompt needs: 770 of them
  in the four-turn probe, which changed 58 of 3,072 predictions (RE-007).
  `--swa-full` avoids both, at 1,760 MiB of KV against 460 at 8K context.
- **Llmpalooza's workaround:** the reference harnesses run full-SWA and check
  the retained window before reuse. Llmpalooza's own spill does not use this code.
- **Upstream master:** not checked.
- **Proposed action:** check master; if unchanged, possibly an issue by the
  owner asking the restore API to report reusable tokens, not saved ones.
  Low priority: it affects only llama.cpp reference runs.
- **Links:** RE-004 and RE-007 in [rough-edges.md](../rough-edges.md);
  [reference-aba](../experiments/reference-aba/README.md).

## MMQ's FP4 activations are the default on Blackwell (D-130)

- **Status:** carry (patch 0001, under `GGML_LLMP`).
- **What:** `ggml_cuda_mmq_get_prec_src1` (`mmq.cu:193-207` at the pin)
  packs MXFP4 and NVFP4 weights' activations to FP4 on Blackwell unless
  the graph or `GGML_CUDA_MMQ_PREC=q8` asks for Q8. Weight-only FP4
  checkpoints thus run W4A4 by default.
  - On gpt-oss-120b GGUF, llama.cpp v0.6.0's mean |ΔNLL| against an
    exact FP32 forward on the same weights is 0.483 with the default and
    0.350 with `GGML_CUDA_MMQ_PREC=q8`.
  - With Q8_1, llmpalooza drops from 0.37–0.47 to 0.20–0.22, at the cost
    of 18–21% of prefill speed (slice G2). Q8_1 is the default since the
    owner's decision of 2026-11-06; follow-up G6 owns the speed.
- **Llmpalooza's change:** under `GGML_LLMP`, FP4 packing is taken only
  on an explicit `GGML_PREC_Q4` request (the per-alias opt-in); an
  undefined request keeps Q8_1.
- **Proposed action:** none to send. Upstream's default is its own
  speed choice and is documented at the env var. The numbers above could
  inform an issue that asks for the default on weight-only FP4 to be
  stated.

## Llmpalooza's carried adaptations (patches 0001 and 0002)

- **Status:** carry.
- **What:** `third_party/patches/ggml/0001-llmp-adaptations.patch`, all
  under `GGML_LLMP`:
  - `ggml.c`: `ggml_print_backtrace` does nothing, so a served process never
    forks a debugger;
  - `common.cuh`: `ggml_cuda_error` is not `[[noreturn]]`, so llmpalooza's
    definition returns the error instead of aborting;
  - `common.cuh`: PDL is not read from `GGML_CUDA_PDL` (since b12318 upstream
    reads it in `ggml_cuda_kernel_can_use_pdl`, now defined in
    `ggml-cuda.cu`, which llmpalooza does not compile; its definition, with
    no environment switch, and the launch context's out-of-line
    constructor live in `src/kernels/ggml/ggml_support.cu`);
  - `mmq.cu`: the type switch names only the compiled MMQ instances;
  - the null-buffer guard (its own entry above) and building without CUB
    (below).
  `0002-llmp-build.patch` adds llmpalooza's CMake for the files it compiles.
  The 2026-10-04 legacy primitive slice adds the unchanged generated
  Q4_1/Q5_0/Q5_1 MMQ instance units beside the existing Q4_0/IQ4_NL units.
  Native ordinary/paired dispatch and validators name that same closure.
  Row-invariant and joined vector products use the pinned original dot
  helpers; no upstream numerical source or format is changed.
- **Upstream master:** all still needed at `8019dc563`. At master, the
  `common.cuh` and `mmq.cu` switch hunks no longer apply; 0002 applies.
- **Proposed action:** none upstream, apart from the null-buffer guard.
  Rebase the hunks at the pin bump.

## CUB stays off

- **Status:** carry.
- **Why:** upstream's CUB top-k is nondeterministic (it would bring RE-031
  back) and runs once per row. CCCL's segmented top-k request
  [NVIDIA/cccl#6391](https://github.com/NVIDIA/cccl/issues/6391) is still
  open. The pin's CUB argsort also has an in-place-keys corruption bug,
  fixed upstream in [#28389](https://github.com/ggml-org/llama.cpp/pull/28389)
  (`b23701f77`).
- **Proposed action:** none; revisit if CCCL's segmented top-k lands with a
  determinism option.

## Shared sparse gathers across query tiles

- **Status:** query-tile unions/live counts and D256 support are upstream
  in `v0.6.0`. `0003-llmp-wide-sparse-attention.patch` retains only the
  D512 eight-query eligibility needed by native sparse launchers; no new
  upstream submission.
- **Source:** [#28770](https://github.com/ggml-org/llama.cpp/pull/28770),
  merge `3cf03257f219afbe7334045ff7c6a06ac68c627d`, and
  [#29298](https://github.com/ggml-org/llama.cpp/pull/29298), merge
  `dc9879cf66aeb5c2f7c38e9578e6a5f38c497865`, MIT. The compact-mask
  implementation is in `src/kernels/ggml/fattn_mma.cu` with GGML credit.
- **Adaptation:** one bounded ascending union and live count per query
  tile, with each query's original mask still applied to gathered cells.
  The updated pin supplies its MMA configuration and shared-memory layout.
  Keep the native D512 eight-query case alongside upstream's D256 case;
  llmpalooza's explicit sparse marker permits smaller caches. Partial query
  tiles are bounded. Native launchers consume the updated headers; GGML's
  original `fattn.cu` is not compiled. Earlier numerical and timing evidence
  below belongs to the b10964 backport, not a new-release qualification.
- **Evidence:** [ds4 study](../experiments/ds4-study/README.md): native
  8K prefill 16.375 to 13.204 seconds, own forced repeats exact, 32K
  perplexity -0.215%. Random overlapping and disjoint lists, partial
  tiles, empty sink rows, finite mask biases and scratch/domain bounds
  match the FP64 reference. The reduction change moves some logits;
  the existing oracle near-tie bound remains fixed.
- **Model limitation and selection:** the [frontier follow-up](../experiments/dsv4-frontier-head/README.md#head-arithmetic-and-quality)
  reproduces a 32K original-target disagreement at forced row 249 with
  production's 2,048-row compact scheduling floor. The oracle's margin
  is 2.616249, above the unchanged 0.947 bound; native's own lead is
  −0.585857. An earlier narrow control changes that lead to +0.096939,
  but a narrow 128K experiment has another outside-bound case. Those
  initial narrow runs used compact scheduling on partial chunks, so
  those are retained as experiments, not a qualified global rollback.
  Historical short/PPL evidence and FP64 operation tests do not close
  this checkpoint gate.
  A matched compact-off 32K control repeats every logit bit exactly,
  ruling out compact scheduling for that fixture. An external control
  keeps CSA/window sharing but returns count-based HCA to the original
  path: 491 equal rows plus 21 within-bound near ties, zero violations,
  native step-249 lead +0.184032. Its completed implementation counts
  confirm the split. Prefill takes 9.26% longer at 32K and 12.23% longer
  at 128K than matched all-wide controls. Its
  corrected-floor 128K arm also passes (500 equal rows, 12 within-bound
  near ties). Fresh all-head/frontier repeats at both depths are exact;
  matched 128K PPL is 1.926517 versus 1.9298. The planner therefore
  selects registered ordinary MMA for the existing count-based HCA
  mask semantic, while opted-in CSA/window sharing remains. Production
  state/injection, forced rejection and swap continuations are exact.
  Final sampled and maximum-context runtime gates remain pending.
- **Scope:** DeepSeek's fast sparse attention and the D256 reference
  capability. Selection defaults off: the old D512 one-query and D256
  dense choices remain the primitive/reference defaults. Only measured
  DeepSeek fast CSA/window planners enable wide unions; HCA retains
  ordinary shape selection. Fully disjoint D512 lists
  regress in the cross-shape control. Qwen3.8's default `llmp.qsa.attn`
  is independent.
- **Unmeasured arithmetic candidate:** the pinned NVIDIA D512 MMA
  variants use F32 score accumulators and F16 weighted-value
  accumulators (`T_C_VKQ = half2`). ds4's four-query token-tile kernel
  uses F32 MMA accumulators for both products and rescales in F32.
  That source difference does not prove the cause of the model failure
  above. A real-input replay and the unchanged long-window model gates
  must precede a change to the qualified HCA selection; no new patch
  or upstream defect is claimed.
- **Proposed action:** none upstream; take the full backport with the
  planned pin bump after re-auditing the remaining launch arithmetic.

## Stream-k MMQ tile order loses L2 reuse at wide batches

- **Status:** carried in `0014-llmp-mmq-column-groups.patch` (slice K1,
  [report](../experiments/m35-k1-mmq-width/README.md)); not reported.
  Upstream-worthy: the pinned release's own llama-bench shows the slope.
- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/mmq.cuh`: `mul_mat_q`'s stream-k decode of `kbc`
  (twice) and `mul_mat_q_stream_k_fixup`'s.
- **Gap:** the stream-k kernel decodes its linear tile index with the dst
  column tile `jt` fastest under each src0 row tile `it`. Every NVIDIA
  Volta-or-later config for these types is stream-k. A wave of `nsm` blocks
  therefore reads one src0 tile and up to `nsm` different src1 (Q8_1)
  tiles. Once one `it`'s src1 sweep (`ne11 × ne10 × 1.125` bytes) outgrows
  L2, every src1 tile is read from DRAM again for every `it`. On a GB10
  (48 SMs, 24 MiB L2) the cost per row of a dense Q4_K / Q6_K / Q8_0
  product at K = 5,120–17,408 rises from about 2,048 columns, and is
  1.5–1.7× the 1,024-column rate at 8,192.
  - **Repro:** `llama-bench -m Qwen3.8-27B-Q4_K_M.gguf -ngl 99 -fa on
    -p 8192 -n 0 -b 8192 -ub 512,1024,2048,4096,8192` on v0.6.0 gives
    820 / 883 / 864 / 792 / 662 tok/s.
  - **Microbenchmark:** `llmp_mmq_width_bench`.
  - **Not the cause:** the activation quantize. Its cost per row falls with
    width.
- **Repair:** decode the same index in groups of column tiles: `it`
  fastest across a group's rows, `jt` within a group (a bijection on the
  tile space). The fixup kernel uses the same decode.
  - Each tile's arithmetic is unchanged. Output is bit-identical unless
    stream-k splits a tile, and then only the split points move.
  - Applied only to dense products. Batched products, whose src0 tile
    changes with the channel, keep upstream's order; expert (`ids`)
    products take one expert per group since patch 0016 (below).
  - **The group is derived from the device.** A product groups once one
    `it`'s src1 sweep (in the launch's activation format: Q8_1, or FP4 on
    Blackwell's native FP4 path) exceeds half the L2 (`cudaDevAttrL2CacheSize`), in
    groups of `nsm / 3` column tiles, clamped to the column tiles. A group
    spanning every column is upstream's order exactly: on a GB10 (48 SMs,
    groups of 16), every product of ≤ 2,048 columns at J = 128.
  - **Why `nsm`, not L2 bytes.** The stream-k grid is one block per SM, so
    `nsm` consecutive tiles in group order are a patch of g × `nsm`/g tiles,
    whose shape does not depend on K. On Q6_K ffn_down 17,408 × 5,120, a
    fixed 8 lost to upstream's order at 1,536–4,096 columns, and a group
    sized as a share of L2 (5 tiles at K = 17,408) at 1,024–4,096, by up to
    10%. Groups
    of 12–17 (`nsm`/4 to `nsm`/3) were within noise of the best group in every
    measured shape past 2,048 columns.
- **Evidence (GB10):** with the derived rule, ten dense Q4_K / Q6_K / Q8_0
  shapes are within the noise band of upstream at every width from 1,024
  to 8,192 columns (worst grouped cell 1.003; worst cell 1.022, an A/A).
  They are 0.85–0.95 of upstream's time at 4,096 columns and 0.61–0.86 at
  8,192. Whole-model results and the derivation are in llmpalooza's
  `docs/experiments/m35-k1-mmq-width/`.
- **Proposed action:** offer the grouped decode for stream-k, with the
  group `nsm / 3` and the L2 sweep test, and the repro above. The rule was
  measured only on a GB10, so the `nsm` scaling (26 tiles on an 80-SM
  sm_86) needs a check on another device.

## Stream-k expert MMQ products re-read every expert's activations per row tile

- **Status:** carried in `0016-llmp-mmq-expert-column-groups.patch` (slice
  G6b, [report](../experiments/m35-g6b-mmq-loop/README.md)); not reported.
  Upstream-worthy: it is the same decode as the dense gap above, on the
  path every MoE prefill takes on NVIDIA.
- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/mmq.cuh`: `mul_mat_q`'s stream-k decode of `kbc` for
  `ids` launches.
- **Gap:** for a `mul_mat_id` product the stream-k decode runs the column
  tiles `jt`, then the expert `zt`, fastest under each row tile `it`. So
  each `it` sweeps every expert's src1 tiles: all of the step's routed
  activations. Once those outgrow L2, they come from DRAM once per row
  tile.
  - **Measured.** gpt-oss-120b's MXFP4 gate/up (K = N = 2,880, 128
    experts, 4 per token) at 4,096 tokens on a GB10 has 564 MB of weights
    and 53 MB of Q8_1 activations. Nsight Compute counted 1,876 MB of
    DRAM reads in 10.5 ms, with a 40-52% L2 hit rate.
  - **The same shape dense**, one matrix and 4,096 columns, hits L2 at 93%.
- **Repair:** decode `ids` launches in column groups of one expert's
  column tiles (`ntx`), with patch 0014's bijection. Each expert's row
  tiles then run together and share its src1 tiles through L2. The rule
  has no L2 term because grouping by expert never makes a tile's reuse
  distance longer than upstream's order; it was measured at 512-8,192
  tokens. (One hot expert's src1 can still exceed the L2: 8K tokens at
  K 2,880 in Q8_1 is about 26.5 MB against the GB10's 24 MiB.)
  - Each tile's arithmetic is unchanged. Whole-tile launches are
    bit-identical (tested for Q4_K, Q8_0 and MXFP4); split (stream-k)
    launches move split points and are tested against FP64 only.
- **Evidence (GB10):** the product benchmark's expert rows are at
  0.65-0.96× of upstream's time at 512-8,192 tokens, and 0.65-0.83× at
  4,096:
  - gpt-oss-120b's MXFP4 gate/up and down, under Q8_1, MXFP8 and FP4
    activations;
  - DeepSeek V4 Flash's MXFP4 down (256 experts, 6 per token);
  - Gemma 4 26B-A4B's Q4_K gate and Q8_0 down (128 experts, 8 per
    token).

  Dense controls are unchanged (0.98-1.05). Whole-model numbers are in the
  report.
- **Proposed action:** offer it together with the dense column groups.
- **D3b (2026-11-12, pin b12318):** upstream's expert
  tile list (69ee2ecc0) replaces the per-expert `ntx` slots, so the group
  is re-derived as the list's seam entries per expert, rounded up
  (`mmq_llmp_expert_tiles`); whether it still beats upstream's order on the
  list is screened in [m35-d3b-ggml-mmq](../experiments/m35-d3b-ggml-mmq/README.md).

## Compact routed MMQ tiles

- **Status:** superseded upstream by 69ee2ecc0 ("linearize MoE data layout
  for MMQ/MMF"; first in build b12144, in no v0.x release yet): `mm_ids_helper`
  builds a `tile_spec` list of (expert, col_low, col_high), one entry per
  tile-width seam of the expert-sorted columns plus one per expert, the same
  `ceil(assignments / J) + experts` bound, for every type and both the
  tiling and stream-k launches. D3b drops `0004-llmp-compact-expert-tiles.patch`
  (its NVFP4 scale padding moves to 0020); the planner's `compact_experts`
  switch now only selects llmpalooza's own preparation and the IQ2 pair
  widths. Its speed against the compact launch is screened in
  [m35-d3b-ggml-mmq](../experiments/m35-d3b-ggml-mmq/README.md).
  History below (v0.6.0-v0.9.0).
- **Technique:** ds4's expert-major scheduling motivated a bounded
  device-built list of `(expert, token tile)` entries over GGML's existing
  routed-row bounds. The same full-K MMQ inner product reads the original
  raw block layout at each tensor's row/expert stride. Maps and
  type-specific Q8 quantization remain unchanged. No SoA replica or
  early route weighting is introduced.
- **Dispatch:** explicit `compact_experts`, default off, with separate
  single/paired registry identities. The compact launch is NVIDIA-only;
  other devices and small shapes retain the ordinary
  launch; FP4 remains on its separate preparation contract. The list
  capacity is `ceil(assignments / J) + experts`, so capture needs no
  host count readback and workspace is bounded before launch.
- **Evidence:** Spark operation controls cover all eight non-FP4 formats,
  padded expert strides, broadcast/per-slot inputs, partial tiles,
  split-K controls, changing captured routes and exact VMM/workspace
  bounds. Four fresh 8K trials per checkpoint give 1.111× community and
  1.098× original-checkpoint prefill throughput, with all 32 full logit
  rows bit identical to ordinary scheduling and fresh repeats, and stable
  physical memory. Synthetic uniform products improve 1.151–1.428×;
  concentrated routes give larger gains. See [ds4-study](../experiments/ds4-study/README.md).
  At 256/512 rows Q5_K and Q8_0 regress materially, so the production
  planner retains ordinary scheduling there; explicit experimental
  calls remain available. At 2,048 rows all eight gate formats are
  neutral or faster in the same synthetic protocol.
- **Proposed action:** offer the bounded launch as an opt-in for routed
  quantized prefill; retain stream-K/fallback for other shapes. The
  earlier study attempt had an inactive launch hook and does not count
  as evidence.

## Scoped IQ2 compact-pair occupancy two

- **D3b:** re-derived on upstream's tile list as
  `0021-llmp-iq2-pair-occ2.patch` (the caller builds the list for J = 64;
  the bridge checks the list's layout). History below names its v0.9.0 form.
- **Patch:** `0005-llmp-iq2-compact-pair-occ2.patch` adds a separate
  default-false MMQ template specialization, leaving every configuration
  row unchanged. The specialized IQ2_XXS/J64/nonfallback/compact kernel
  requests two CTAs per SM. Its single bridge is defined in the existing
  O3 IQ2 instance unit; no duplicate defining translation unit is added.
  (The same specialization for IQ2_XS measured slower than its ordinary
  J128 compact product on GB10, 29.8 vs 23.6 ms for a 4,096-token pair,
  so it is not offered.)
- **Dispatch:** only the native paired-compact path on GB10, with weights
  `[4096,2048,256,1]`, broadcast input `[4096,1,T,1]`, six routes per
  token and T of 256 to 4,096 tokens (a full prefill chunk, or a prompt's
  last, partial one; 256 is the compact expert list's floor). Input and
  both outputs must be packed;
  IDs keep their original validated token stride (including top-k views).
  Existing weight-stride and disjointness validation remains mandatory.
  The original map/scatter preparation and J128 dummy guards remain;
  sequential J64 worklists require 640 rather than 448 entries at 4,096
  tokens (+1,536 bytes; fewer at fewer tokens). Single products, ordinary
  pairs, other formats/geometries and other devices retain their existing
  launches.
- **Evidence:** one captured real-input J128/J64-occ2/J128 comparison
  improves resident paired-product rate 28.05%, with 0.51% bookend movement
  and all six full gate/up outputs byte-exact. One paid native 8K
  comparison improves whole-prefill rate 4.15%, with 0.27% bookend movement
  and all six full vocabulary heads byte-exact. These are separate
  measurements, not additive gains. Actual PTX requests two CTAs; measured
  scheduling occupancy is not claimed. See
  [the occupancy-two screen](../experiments/ds4-iq2-occ2/README.md).
- **Proposed action:** offer this as a shape-scoped routed-prefill variant,
  independently of changing the generic IQ2 configuration. The isolated
  production specialization still needs its selected-code checks; the
  screens do not certify other shapes or models.

## Routed MMQ dummy-column scratch padding

- **Status:** fixed upstream in `v0.7.0` (fc9ce6b9d):
  `ggml_cuda_mul_mat_q` pads src1 for the tile it chooses (`J_best`,
  rounded to its threads' load chunk) and the output IDs by `J_best - 1`.
  Since D3a patch 0004 kept only the NVFP4 scale padding (`+ J_best`),
  which upstream still lacks (D3b: `0020-llmp-nvfp4-scale-tail.patch`; on
  b12318 a stream-k fixup still reads a whole tile's J scales), and llmpalooza's scratch planner mirrors
  upstream's arithmetic (`src/kernels/ggml/mul_mat_q.cu`, `Src1Padding`).
- **Finding (v0.6.0):** the routed host path asked `get_J_max` about the
  activation slot axis, commonly 1 or 6. That rounds to zero, while the
  selected token tile can have 128 columns; the tile's Q8/FP4 and
  output-ID loads read dummy columns past the last sorted assignment.
- **Proposed action:** send the NVFP4 scale padding alone.

## Selected expert IDs are unique within a routed token

- **Status:** documented precondition; no upstream patch proposed.
- **Pin and source:** llama.cpp/GGML `b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`,
  `ggml/src/ggml-cuda/mmid.cuh`, `mm_ids_helper`.
- **What:** the helper counts every selected slot, but its per-token
  expert lookup has one slot per expert. Duplicate IDs for the same
  expert within one token can therefore disagree with the assigned-row
  count and leave an output index uninitialized. Repetition across
  different tokens is supported. Model routing selects top-k distinct
  experts; a synthetic routed fixture must obey the same contract.
- **Evidence:** an early external Q2 D2R control inserted duplicate
  experts within one token and the ordinary MMQ control failed with an
  illegal device address before the candidate comparison. The fixture
  was corrected to unique IDs within each token; ordinary, compact and
  D2R products then passed repeats, guards and padded-tail controls.
- **Proposed action:** document this precondition in the helper interface
  and test fixtures. No runtime ID validation or new duplicate-routing
  semantics is claimed by the llmpalooza port.

## DeepSeek V4 batch-geometry split in b13043 (RE-141)

- **Status:** observed only; not reduced or reported upstream.
- **Pin:** llama.cpp b13043 (`6606b17d`, `llmp-llamacpp-reference:20261207`),
  `llamacpp_logits` through `tools/reference/logits.py`, on GB10.
- **What:** teacher-forced over the standard corpus's first 2,048 IDs on
  `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-Q2_K_XL, the 8-row batches
  (`--n-batch 8 --n-ubatch 8`) score PPL 11.105. Batches of 64, 512 and
  2,048 rows, and 512 rows with flash attention off, score 11.73 to 11.77,
  with mean |ΔNLL| 0.244 to 0.248 against the 8-row dump, 122 to 128 changed
  argmaxes, and up to 9.9 nats at one position (position 1, among others).
  The large-batch geometries agree with each other within 0.09. Antirez's
  IQ2_XXS GGUF splits the same way, but only by 1.3%. v0.6.0's spread on the
  same IDs was 0.37%. llmpalooza's runtime, at 512-row or one-row chunks,
  agrees with the 8-row cluster (mean 0.087 to 0.092).
- **Proposed action:** none yet. Reduce it (which op's batched path differs,
  for example the compressor or the indexer's top-k at ubatch 8 or more)
  before treating either cluster as the truth for DeepSeek V4 gates.

## UE4M3 and E8M0 scale bytes decode differently by path

- **Status:** documented; llmpalooza refuses such scales at import; no
  upstream patch proposed.
- **Pin and source:** the locked GGML (`v0.6.0`,
  `d81235049384534c167caea52b85a694f6103d14`): `ggml/src/ggml-impl.h`
  `ggml_ue4m3_to_fp32` and `ggml_e8m0_to_fp32`,
  `ggml/src/ggml-cuda/common.cuh` `ggml_cuda_ue4m3_to_fp32` and
  `ggml_cuda_e8m0_to_fp32`, and the Blackwell MMQ path's raw `ue4m3`
  scale operand (`mma.cuh`).
- **What:** NVFP4's block scale is UE4M3 (no sign; 0x7F NaN) and MX's
  E8M0 (0xFF NaN). For bytes outside the finite range GGML's readers
  disagree with each other: the CPU reference masks bit 7 (0x80 reads as
  0x00, 0xFF as 240 before its ×0.5) and reads 0x7F as 0; the CUDA
  dequantizers with FP8 support read bytes from 0x80 as negative E4M3 and
  0x7F and 0xFF as 0; the fallback CUDA path masks bit 7 like the CPU but
  still zeroes only 0x7F; tensor cores receive the raw byte. The CPU
  E8M0 reader turns 0xFF into +Inf, CUDA's (CUDA 12.8+) into NaN. Bytes
  GGML's own quantizers write (0x00–0x7E, 0x00–0xFE) decode alike
  everywhere.
- **Llmpalooza handling:** its decoders read every non-finite byte as NaN
  and its importer refuses a checkpoint holding one
  ([engine-components.md](../engine-components.md#weight-and-state-formats),
  "Block scales"), so GGML's kernels never see one.
- **Proposed action:** one definition across the CPU and CUDA readers
  (UE4M3 per NVIDIA, NaN or a documented zero for non-finite bytes), or a
  documented domain that `ggml_validate_row_data` checks.

## Flash-attention signed iteration and efficiency bounds

- **Source:** pinned `fattn-common.cuh` launcher and `fattn-mma-f16.cuh`
  stream-k iteration indexing at llama.cpp b10964.
- **Issue:** `ntiles_KV * ntiles_dst` and kernel iteration products are signed
  int before widening. The launcher's efficiency helpers also multiply by 100
  before division. Bounded tensor extents/output alone do not bound these
  products when operand rows or sequences share storage. Combined Q byte
  spans and K/V head byte offsets also need bounds before their int products;
  K/V sequence products already use int64. Vector mask row starts multiply
  row stride by query index in int too; their byte offsets need a bound.
- **Llmpalooza workaround:** checked D64/D256 vector planning bounds the worst
  candidate tile count at `INT32_MAX/100`, conservatively including trials
  that might never be visited. D128 and shared D256/D512 MMA planning
  bounds output tiles at that efficiency limit and total KV/output iterations
  plus the last unaligned tile advance at `INT32_MAX`, rejecting oversized metadata before submission. Validators separately bound combined Q bytes and
  K/V head offsets and vector mask row starts, preserving int64 K/V
  sequence addressing. KV ceil division must also fund its signed addition
  before dividing, including unpadded D128 extents. Ordinary
  eligible shapes still call unchanged pinned kernels. [RE-046](../rough-edges.md#re-046-ggml-flash-attention-total-iterations-use-signed-integers--2026-10-04-status-worked-around).
- **Additional compiled closure:** Gemma local attention instantiates the
  unchanged F16 D256 vector case and D256/group2 MMA query tiles 4/8/16/32 in
  llmpalooza wrapper units. No upstream source patch or pin change; the lock's
  license inventory records the additional wrapper.

## Earlier upstream adoption assessment

Checked 2026-09-29 at master `8019dc563`; retained as historical provenance.
The owner requested the whole-pin update during M3.5 on 2026-10-06. The
current pin above supersedes this section's earlier scheduling recommendation.

- **Sparse flash attention for DeepSeek V4 prefill**
  ([#29298](https://github.com/ggml-org/llama.cpp/pull/29298)): pp2048 on a
  DGX Spark 1.23× at 64K depth and 1.42× at 128K. Llmpalooza's DeepSeek fast plan now
  gathers every layer's cells with the pinned kernel's one-row sparse case
  (its own condition in `fattn_mma.cu`, long-context phase 2), flat with
  depth; the ds4-study slice now carries the wide union backport above.
- **Sparse flash attention for Qwen3.8**
  ([#28770](https://github.com/ggml-org/llama.cpp/pull/28770)): 1.08–1.26×
  prefill and 1.03–1.18× decode at 10K–100K. Not needed from upstream
  since long context's phase 2: llmpalooza's fast graph gathers the kept cells
  with its own kernel (`llmp.qsa.attn`, a warp a token's KV head, where
  #28770 takes the union of 8 query rows' cells in GGML's MMA kernel), so
  only the reference form would use it.
- **The D 256/512 MMA retune**
  ([#29152](https://github.com/ggml-org/llama.cpp/pull/29152)): 1.00–1.02×
  on the Spark.
- **Optional 8-bit activations for FP4 weights on Blackwell**
  ([#24364](https://github.com/ggml-org/llama.cpp/pull/24364)): KLD 0.022
  against 0.045. A quality mode, not a default.
- **The `ggml_permute` 32-bit truncation fix**
  ([#29227](https://github.com/ggml-org/llama.cpp/pull/29227)): hit by
  Qwen3.8 past ~147K tokens (RE-037, worked around by a chunk bound).

The speedups in this list are reported upstream; the separate backport
entry above has llmpalooza's measurements.

**Cost of bumping the whole pin:** two hunks of 0001 no longer apply
(`common.cuh` and the `mmq.cu` switch); `launch_fattn`'s host arithmetic,
which llmpalooza's plans record, needs a re-audit; and the D 512 retune changes
attention numerics, so the DeepSeek llama.cpp baselines must be re-run.

**Earlier recommendation:** keep the narrow sparse prefill backport and bump
the whole pin at the M3→M4 boundary. Superseded by the owner's M3.5 update
request; new-release quality/performance comparisons use new reference pins,
while historical comparisons retain their original source and image.

## Gemma4 final-FFN row shape (RE-048)

- **Status:** won't fix: native caller discrepancy, no upstream defect claimed.
- **Found:** 2026-10-07, llama.cpp v0.6.0 / GGML 0.26.0,
  `d81235049384534c167caea52b85a694f6103d14`, spark-b GB10.
- **Problem:** native Gemma4 gathered final attention/residual rows before
  post-attention normalization and the FFN. Quantized product arithmetic can
  change with that row shape. The pin's `src/models/gemma4.cpp:277` early gather
  requires `embeddings_nextn_masked`; ordinary contexts default false and gather
  after output normalization at line 415, for both Dense31 and MoE26.
- **Llmpalooza's correction:** bounded ordinary serving keeps the full final FFN
  and still publishes one frontier head per owner. Three full heads per
  profile match the original reference byte for byte with finite own repeats.
  A controller-only observer preserves the original three 26B heads and finds
  no route/reduction memory-gate refusal in this case.
- **Upstream master / action:** not re-audited; no upstream change is requested.
  Preserve the pinned model graph's row shape when qualifying native products.
  Gemma3 explicitly gathers before the final FFN and needs its own contract.
- **Links:** [RE-048](../rough-edges.md),
  [matched controls](../experiments/gemma26-production/README.md#http-lifecycle-screen).

## Shared Q8 preparation dispatch records

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`; patch 0010 changes
  `ggml/src/ggml-cuda/mmvq.cu`, `mmvq.cuh`, `quantize.cu`, `quantize.cuh`, and
  `common.cuh`.
- **Current use (F10, 2026-10-28):** the only caller left is
  `benchmarks/vecq_upstream.cu` (`llmp_vecq_bench`), which calls the
  patched `ggml_cuda_op_mul_mat_vec_q_dispatch` entry point to time upstream's
  ordinary MMVQ against the VecQ columns. The comparison machinery that needed
  the pointer-free describe records was retired in `3be174f0`, so those records and
  `ggml_cuda_quantize_q8_1_dispatch` have no caller. D3b drops the
  quantize.cu/.cuh part (upstream cd4ed902e also removed the quantizer's
  unused `ids`/`type_src0`); the MMVQ dispatch split stays, and the patch
  goes with the benchmark if that is ever retired.
- **Original purpose:** comparison validation needed the exact selected MMVQ and Q8_1
  preparation effects. The shared describe/execute endpoints fill pointer-free
  records at the same dispatch calculations ordinary execution uses. The
  describe path returns before kernel launch; ordinary execution retains its
  existing launch and arithmetic. MMVQ records include the actual terminal
  template, device/table, launch geometry, row footprint, shared-memory
  attributes, and separate immutable-weight and type-specific streaming
  prefetch conditions. Q8_1 records include the actual padded output extent,
  strides, and launch geometry.
- **Provenance:** patch 0010 derives from the locked prepared tree after patches
  0001–0009. It changes only host dispatch description and the shared entry
  points, plus widens the existing row-block ceiling numerator before its
  division so the shared descriptor cannot overflow at large valid row counts;
  ordinary dispatch geometry and kernel arithmetic are unchanged. No upstream
  revision or tuning choice changes.
  The validation-only shared-Q8 witness runs Q4_K/Q6_K siblings at 1, 2, and 8
  rows against the independent CPU executor. It does not produce timing or
  ranking evidence.

## BF16 indexed row copies

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`, `ggml/src/ggml.c`
  and `ggml/src/ggml-cuda/set-rows.cu`; local patch0011.
- **Gap:** the tensor constructor and CUDA dispatcher refuse BF16 source rows,
  although the indexed-copy template already supports BF16 destinations. An
  ordinary decomposition that stores already-rounded BF16 block keys therefore
  cannot execute its original cache-store operation.
- **Repair:** admit only BF16-to-BF16 sources through that existing template,
  with I32 or I64 indices. No widening buffer or new arithmetic. The native
  validator retains shape, stride, alignment and disjointness checks.
- **Controls:** `Bf16IndexedStorePreservesBitsAndUntouchedRows` covers both index
  widths, untouched rows, source preservation and BF16 special-value bits;
  `QsaSelectionAcceptsOnlyItsActualBf16IndexedUpdate` rejects foreign/stale
  destination views, wrong geometry, index types and aliases. Native results
  are recorded with the U6 qualification, not inferred from this source change.

## Typed F32 plus F16 broadcast dispatch

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/binbcast.cu`; local patch 0012, after patch 0011.
- **Gap:** the F32-output branch accepts an F16 right operand but casts its
  storage to `float*`. This reads the wrong element widths and strides. The
  fused broadcast dispatcher repeats the same cast.
- **Repair:** distinguish F32/F32/F32 from F32/F16/F32 and instantiate the
  existing float/half/float templates. Other combinations retain their routes.
  Llmpalooza admits only the additional F32 + F16 -> F32 addition and checks
  alignment, element strides, current views and overlap using each operand's
  actual type width. No conversion buffer or new arithmetic is introduced.
- **Controls:** `FloatAddHalfReadsTwoByteStridedAndBroadcastOperands` checks
  contiguous, strided and broadcast halves, including a two-byte-but-not-four-
  byte-aligned view, exact F32 sums and immutable input bytes.
  `FloatAddHalfUsesEachOperandWidthAndRejectsWrongAliases` covers type, stride
  and mixed-width alias refusals. Native execution results remain separate
  qualification evidence.
- **Provenance:** the patch derives from the pinned prepared tree
  `b1c096f614feada4bea2e21423e8c83eb05fde9e97da56ae15c876a0254603a6`.
  The upstream MIT and llmpalooza Apache-2.0 notices remain recorded in its
  license sidecar. The archive and upstream pin are unchanged.

## Vector flash attention loads queries before its PDL wait

- **Pin:** `d81235049384534c167caea52b85a694f6103d14`,
  `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_memcpy_1`) and
  `ggml/src/ggml-cuda/fattn-vec.cuh` (its query loads); local patch 0017, after patch
  0016 (rough edge RE-069).
- **Gap:** under programmatic dependent launch every kernel lets its successor
  start at once and waits (griddepcontrol.wait) before reading its
  predecessor's output. PR 24030 made kernel parameters non-`__restrict__` for
  that reason (`GGML_CUDA_RESTRICT`). `ggml_cuda_memcpy_1` still takes
  `__restrict__` pointers. NVCC (13.4, sm_121a) turns `flash_attn_ext_vec`'s
  query loads through it into invariant loads (`LDG.E.128.CONSTANT`) and, at two
  query columns a block, schedules some above the wait: the first column's at
  D128 and D256, both columns' at D192 (D64 and every other kernel were clean).
  The rows those loads serve then read queries the previous kernel had not
  finished writing, whenever that kernel produced them. In llmpalooza, Gemma 4
  E4B's KV-shared layers launch Q's norm/rope straight into the attention. The
  same shape arises in llama.cpp wherever a query producer precedes the vector
  kernel at two or more rows.
- **Same class, not yet observed:** `quantize_q8_1_to_shared`'s `__restrict__`
  source (`fattn-common.cuh`, the vector kernel's quantized-K branch) and
  `ggml_cuda_memcpy_1`'s K, V and mask loads in `fattn-tile.cuh`,
  `fattn-mma-f16.cuh` and their callers also read a predecessor's output
  through restrict-const pointers. NVCC 13.4 schedules them after the wait, so
  they are safe only by that schedule; a compiler change could hoist them too.
  The general repair is to keep `__restrict__` off every pointer a kernel
  reads its predecessor's output through under PDL, not only kernel
  parameters.
- **Repair (local):** define `GGML_CUDA_RESTRICT` before the device helpers, add
  `ggml_cuda_memcpy_1_ordered` (`ggml_cuda_memcpy_1` with `GGML_CUDA_RESTRICT`
  pointers: empty under PDL on Hopper and newer, `__restrict__` otherwise), and
  use it for the vector kernel's four query loads. Copies and arithmetic are
  unchanged. Dropping `__restrict__` from `ggml_cuda_memcpy_1` itself also
  fixes the race. A 2-block screen charged it +1.06% on Gemma 3 4B's
  two-request decode, unconfirmed (the same binary drifted 4.3% between
  screens); upstream may prefer that simpler form if it measures no cost.
- **Controls:** `GgmlPdlOrderTest` runs a slow PDL producer (queries, or keys)
  and then each vector entry point at 1-5 query rows, F16 and Q8_0 keys, and the
  GQA2 and group-8 tensor-core kernels with the keys produced, compared bit for
  bit with a rerun on a drained stream. Unpatched it failed 30 rows in 12 cases
  (D128, D192 and D256 at 2-5 rows) in two runs; patched it passes. Kernels are
  warmed first: a first launch loads its module, which can outlast the
  producer. A SASS scan (`tools/pdl_audit.py`: global accesses before the last
  `ACQBULK` in each function) finds these 5 functions unpatched and none after.
- **Provenance:** the patch derives from the pinned prepared tree
  `0b881c59796ef7f2934c2878f814982199b97d82c105d55535a3bf1dbacdb566`; the
  patched tree is `c49e376c173574d2dc5faf82038198d1b233742a44596b6dc6b950de4bc68ec6`.
  The upstream MIT and llmpalooza Apache-2.0 notices stay in its license
  sidecar. The archive and the upstream pin are unchanged.

## Shared common-MMA owner-root variant

The pending [U7a owner capability spike](../experiments/owner-attention-capability/README.md)
instantiates the pinned shared group-one MMA tile algorithm over independent
roots, deriving actual GQA and fixup geometry from the operands. Its new
`fattn_owner_common.cu` retains GGML copyright and `MIT AND Apache-2.0` for
adapted launch/resource arithmetic. The owner outer loop's D192/group-one
exemption matches the existing pinned common-head patch, gated to the new
common template variant; qualified owner specializations retain their path.
No upstream submission, new source pin or measured speed claim is made.

### Common owner post-MMA softcap arithmetic

Local patch `0013-llmp-fattn-post-mma-softcap.patch` adds a default-false policy
to the pinned tile and iterator. The common owner variant enables it: Q converts
at scale1 and the F32 MMA score gets the cap transform afterward. Existing
instantiations retain the original code branch and query-scaled cap0/50 paths.
This fixes the shared tile's half-rounded reciprocal assumption for a broader
F32 cap domain: cap1e7 rounds its inverse19.2% high; cap1e8 rounds to zero;
cap1e-6 overflows it. Finite/nonzero half classification cannot ensure temperature.
The opt-in transform uses stable identity/saturation limits and explicit IEEE
operations for subnormal inputs/results. See the owner-capability report for
bounds and executable controls. Patch and prepared-tree hashes are in the source
lock; original GGML MIT attribution and Apache-2.0 changes are retained in its
license sidecar. Spark B passed16 focused CTest identities and464 independent
eager/replay comparisons (maximum NMSE2.64133e-7, bound5e-4), followed by the
unchanged eight-case legacy gate and default-active Gemma2 C4 operation screen.
See the linked report for exact source identities, retained failures and results;
integrated shared/model gates remain pending.

## llama.cpp `/v1/systemone` (Clef decision API) diverges from upstream `joint_schema_model.py`

- **Status:** open (nothing reported).
- **Project:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), v0.6.0
  `d81235049384534c167caea52b85a694f6103d14` (b11429; image
  `llmp-llamacpp-reference:20261103`), its server's Clef decision route (#29831) on
  `ggml-org/Clef-Flash-GGUF@4a192915` (`clef` arch, `tokenizer.chat_template.systemone`).
- **Problem 1:** a question without `instructions` is refused (400
  `questions.<id>: "instructions" must be provided`). Upstream
  `Cloudflare/clef*` `joint_schema_model.py` `encode_record` renders the question's ID
  instead (`if instructions is None or instructions == "": instructions = str(question_id)`),
  and TypeSafe's OpenAPI makes `instructions` optional.
- **Problem 2:** a JSON `state` can render otherwise than upstream's `json.dumps(sort_keys=True,
  separators=(",", ":"), ensure_ascii=False)`: on a list of 30
  `{"amount","date","flag","merchant"}` objects (two-decimal floats and booleans) llama.cpp's
  record is 1,258 tokens against upstream's 1,274 for the same request, also with every key
  sent pre-sorted (jobs `p1-ref4-*`), so key order is not the cause; the template's
  `tojson` number or string rendering is suspected but not isolated.
- **Problem 3:** `llama serve -dev none` (every op on the CPU) aborts at load on the
  Clef-Flash GGUFs (`ggml-backend.cpp:1434: GGML_ASSERT(*cur_backend_id != -1)` in
  `ggml_backend_sched_split_graph`, from `llama_context::graph_reserve`: no backend takes
  one of the decision graph's ops). `-ngl 0 --no-op-offload` runs on the CPU (jobs
  `p1-ref6-*`), and its probabilities differ from the CUDA run's by up to 0.015 (Q8_0)
  and 0.072 (Q4_K_M) at one request.
- **Repro:** `tools/reference/clef_gguf_golden.py` (llmpalooza), whose `gguf_requests`
  states the IDs (which works around problem 1) and pre-sorts the keys (which does not
  fix problem 2); jobs `p1-ref-gguf3-*` (before) and `p1-ref4-*` (after).
- **What to send:** fall back to the question ID; render a JSON state exactly as
  `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`, once the
  differing token is isolated (dump both prompts' text for the ledger request).
- **Links:** [P1 report](../experiments/m35-p1-clef-decision/README.md).

## mtmd: Pillow's notice missing from the ported resize

- **Where:** `tools/mtmd/mtmd-image.cpp` (`img_tool::resize_pillow`) at
  `d8123504`, whose comment says it is adapted from Pillow's
  `src/libImaging/Resample.c`.
- **What:** the file keeps Pillow's structure (per-pixel double weights,
  22-bit fixed point, horizontal then vertical passes) but carries no Pillow
  copyright or MIT-CMU permission notice, which Pillow's license requires in
  all copies.
- **Llmpalooza's handling:** `src/chat/image_preprocess.cc` (slice P3a)
  carries both notices (`MIT AND MIT-CMU AND Apache-2.0`, docs/licensing.md).
- **Suggested change:** add Pillow's copyright lines and the MIT-CMU notice
  beside the adaptation comment, or a pointer to them in llama.cpp's
  licenses directory.

## mtmd: Gemma 4's gemma4v tower runs GELU-quick, the checkpoint GELU-tanh

- **Where:** llama.cpp `d8123504`: `tools/mtmd/clip.cpp` `load_hparams`
  (`ffn_op` from `clip.use_gelu` / `clip.use_silu`, else `FFN_GELU_QUICK`)
  and `conversion/gemma.py` `Gemma4VisionAudioModel.set_gguf_parameters`,
  which writes neither key for the vision tower.
- **What:** every archived Gemma 4 26B-A4B and 31B mmproj (unsloth's and
  Google's) lacks `clip.use_gelu`, so mtmd's log reports `ffn_op:
  gelu_quick` and the gated MLP runs `ggml_geglu_quick_split`; the release's
  `vision_config.hidden_activation` is `gelu_pytorch_tanh`, which HF
  transformers' `Gemma4VisionMLP` runs. Measured (slice P3a-3,
  `docs/experiments/m35-p3a-vision/README.md`): transformers with its own
  activation against transformers with `quick_gelu` part by relative RMS
  0.034 to 0.075 over seven images; mtmd sits with the `quick_gelu` run
  (0.010 to 0.016 on the five smaller images), not the checkpoint's.
- **Also seen:** on the two largest images (920 and 1,064 soft tokens)
  mtmd's own geometries part far more than on small ones (flash attention
  auto against off: relative RMS 0.14 and 0.11, least row cosine 0.56), and
  its rows of the 1,064-token JPEG part from transformers by 0.22 (least
  row cosine 0.17). Diagnosed in slice P3a-3b: not an mtmd defect. The
  tower's rows move with a pixel's last bit on large images (transformers'
  own F32 rows under ±1-level noise: relative RMS 0.55–0.61 on both; its
  own BF16 forward: 0.11–0.18), and mtmd decodes the JPEG with stb_image
  where transformers' Pillow uses libjpeg-turbo (fitted pixels differing by
  at most 2 levels): transformers fed stb's pixels parts from itself by
  0.22. Fed the same pixels, llmpalooza's tower is 0.05 from transformers.
- **Llmpalooza's handling:** the `clip` mapping's gemma4v topology runs the
  checkpoint's GELU-tanh (`glu.spatial`); its tests also run a GELU-quick
  copy of the tower to check the rest of the graph against mtmd.
- **Suggested change:** write `clip.use_gelu = true` for gemma4v in the
  converter (or set `FFN_GELU` for `PROJECTOR_TYPE_GEMMA4V` in
  `load_hparams`, as existing files lack the key).

## mtmd: gemma4a's audio rows diverge from transformers'

- **Where:** llama.cpp `d8123504`: `tools/mtmd/models/gemma4a.cpp` and the
  audio preprocessing in `tools/mtmd/mtmd-audio.cpp` (`PROJECTOR_TYPE_GEMMA4A`).
- **What:** on four 16 kHz clips (slice P4,
  `docs/experiments/m35-p4-audio/README.md`), mtmd's rows of Gemma 4 E4B's
  audio tower (unsloth `mmproj-BF16.gguf`) sit at relative RMS 0.053 to
  0.092 and least row cosine 0.60 to 0.97 from transformers' F32
  `Gemma4AudioModel` and audio `Gemma4MultimodalEmbedder` on the release's
  weights. That is well outside transformers' own BF16-vs-F32 spread
  (0.008 to 0.033). mtmd's geometries agree with each other (flash
  attention on/off, GPU or CPU), and llmpalooza's tower, fed transformers'
  features, is 0.002 to 0.005 from transformers.
- **Suspected cause:** mtmd's own log-mel front end (it does not run
  `Gemma4AudioFeatureExtractor`'s arithmetic). Not diagnosed: comparing
  mtmd's mel features with the extractor's is the next step.
- **Llmpalooza's handling:** transformers is the truth; mtmd is printed
  beside the gates and does not gate.


## `rms_norm`'s float4 rows (no upstream defect)

- **Where:** `ggml/src/ggml-cuda/norm.cu` `rms_norm_f32_dispatch`, since
  623c16393 (v0.8.0): a row whose length is a multiple of 4, with 16-byte
  aligned operands, takes a float4 variant (a block of 32 to 1,024 threads
  sized to the row, one to four float4s a thread) whose reduction order
  differs from the scalar rows. On sm_121a the variant with one float4 a
  thread compiles `tmp / ncols + eps` to a multiply then an add, the scalar
  and four-float4 variants to one multiply-add.
- **Llmpalooza's handling:** the fused kernels that reproduce `rms_norm`
  bit for bit (DeepSeek V4's HC norm and post-norm, Q head; Qwen3.8's HC
  norm and mix, GDN convolution norm and gated norm) take GGML's order from
  `src/kernels/ggml/rms_norm_order.cuh` (slice D3a). A first D3a tree kept
  the scalar rows with a since-dropped norm-order patch, then numbered 0018
  (not today's `0018-llmp-fattn-dense-kv-rows.patch`), instead; that left Gemma's GGML norms
  on another order than llama.cpp v0.9.0's, and the 31B's verify parity
  0.0962 against the reference's 0.0400 (job `d3a-regate1`). Without it the
  parity passes (job `d3a-y-gemma`). Nothing to send upstream.

## MMVQ's one-column Q6_K schedule moved with VDR 2 (no upstream defect)

- **Where:** 2744e48d1 (v0.9.0) gives Q2_K, Q3_K and Q6_K two ints a thread
  (`VDR_*_Q8_1_MMVQ` 2). On the GB10 `should_halve_iters` then picks the
  eight-warp one-column launch for a Q6_K product of K 2,560 (ten blocks,
  eight a four-warp pass, no idle tail), where the two-to-four-column
  launches keep four warps.
- **Effect here:** a one-column and a multi-column product of the same rows
  now add their sums in different orders. Llmpalooza's row-invariant
  products (`llmp.mmvq.rows`, D-092) are unaffected (they keep the
  one-column schedule for every column). The Qwen3.8 accept tests had relied
  on upstream's three-column MMVQ happening to equal its one-column launch for
  `blk.0.attn_qkv` (Q6_K, K 2,560) and were re-gated on quality (D3a,
  `ComponentRunnerQwen38Gpu.Accept*`). The Llama 3.2 1B Q4_K_M joined decode
  wave, also re-gated, was not traced to a kernel.
- **Proposed action:** none; upstream's MMVQ makes no row-invariance claim.

## Optional KV-row gathering increases dense tensor-core attention stack use

- **Where:** v0.9.0 `ggml/src/ggml-cuda/fattn-mma-f16.cuh` passes the nullable
  `KV_rows_ptr` through dense tile loading. A null pointer at runtime still
  leaves the indexed-load branch in the compiled kernel.
- **Measured on GB10:** the D512, query-tile 8, head-group 8 kernel has
  `ncols=64`, eight warps and `np=2`. In the pinned build, compiling away the
  optional row map reduces its static stack from 264 to 40 bytes; the indexed
  specialization retains 264 bytes. A driver query confirms local bytes
  264→40; static SASS counts fall from 271→10 `LDL` and 343→26 `STL`
  instructions. These counts do not measure dynamic spill traffic. Both use
  255 registers per thread,
  83,584 dynamic shared bytes, and one resident block per SM. In two ABBA
  blocks on `spark-b` (four samples per arm, 128 launches per graph sample),
  the dense D512 33-row median falls from 92.186 to 77.200 microseconds
  (-16.26%), and the 1,025-row median from 1,194.4145 to 960.4355 microseconds
  (-19.59%). These are kernel-graph results, separate from whole-model
  outcomes.
- **Whole-model screen:** two matched Gemma31 ABBA blocks against fixed
  v0.9.0 have lower C1/C4 prefill means by 0.23%/0.95%, with decode slowdown
  means 0.28%/0.53% and wall slowdown means +0.06%/-0.37%. The registered
  seven-block minimum makes the verdict INCOMPLETE; confidence bounds are
  still wide. Against the previous pin, the two-block C1/C4 prefill
  residual means are +0.62%/-0.20%, with confidence intervals
  [-3.00%, +4.36%]/[-0.55%, +0.14%]. Neither a passed full gate nor
  elimination of the prior penalty is claimed from those two-block screens.
  The later seven-clean-block comparison passes for timed `8d516891…`
  against v0.6.0 `df9e6628…`: C1/C4 prefill means −0.587%/−0.145%, upper
  bounds +0.043%/+0.212%; decode and wall also pass. Clean blocks are
  1/2/3/5/6/7/8. Block 4 was excluded whole by the preregistered objective
  I/O rule; the original flagged aggregate is retained. The later Q8
  runtimes `5822e4cf…` and `ca09cec7…` were not timed. Transfer to the latter
  is supported by completed source/actual-plan/GPU-body equivalence: 953
  production files match, the admitted Gemma31 plan uses zero Q8 F32
  vectors, and all 9,202 common GPU functions (424 attention) are identical.
  No identical-ELF, full-task completion or upstream submission claim follows.
- **Cause correction:** the initial suspicion was 1bb2b9fcb's combine-race
  barrier. This D512 geometry has `np=2`, whose end-of-combine block barrier
  was already present before that fix. An initial `np=1` ownership experiment
  did not change this path and is not adopted. All upstream correctness
  barriers remain verbatim in the selected change.
- **Llmpalooza's handling:**
  [patch 0018](../../third_party/patches/ggml/0018-llmp-fattn-dense-kv-rows.patch)
  adds a trailing `use_kv_rows` kernel template parameter. The original case
  entry point selects the present/absent specialization from `dst->src[5]`;
  dense and sparse calls with no row map compile it away, while indexed calls
  retain gathering. Shape queries default to the absent-map specialization,
  matching native dispatch. No arithmetic, barriers, mask rules or precision
  conversions change.
- **Checks:** the indexed specialization executed in an Nsight trace at D256
  and D512, one and nine query rows, softcap zero and four; it matches an
  explicitly gathered cache. FP64 bounds, guards, repeated ragged/sparse/fixup
  cases, the F16-query copy, and the PDL producer controls pass. The active
  PDL control reads 4,096 old words before its producer writes them. Racecheck
  reports zero hazards, errors and warnings; synccheck reports zero errors.
  Full no-index runtime SASS inspection finds zero accesses before a PDL
  wait, with the same 27 existing trigger-without-wait warnings. The separate
  two-line F16-query empty-row correction above followed that SASS audit.
  Integration attention controls and the runtime PDL audit now pass
  (`d3a-integration-shared1`, `d3a-integration-pdl2`). The earlier Gemma26
  diagnostic (+4.20% decode / +2.16% wall) and two-block screens are historical.
  The [final Gemma26 gate](../experiments/m35-d3a-ggml-v090/gemma26-qualified-glu-final-speed.json)
  passes nine blocks on actually timed `7c98…` versus v0.6.0; the
  [Gemma31 consensus gate](../experiments/m35-d3a-ggml-v090/gemma31-history-consensus-v060-speed.json)
  passes seven on `4ad43…`, with a reviewed guard-only no-impact transfer to
  `7c98…` (not timed). All six original bounds pass in each gate. Required affected-family, shared
  and frozen checks pass. Local implementation and validation are complete;
  manual upstream submission remains open.
- **Applicability:** the standalone patch passes `git apply --check` on clean
  v0.9.0 commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8`; it does not
  require llmpalooza's preceding 17 patches. The full strict replay also
  records the resulting prepared-tree hash in the evidence. This is a
  prepared handoff; nothing has been submitted upstream.
- **Upstream handoff:** preserve indexed-row support, but specialize on row-map
  presence at dispatch so ordinary dense callers do not pay for its dynamic
  branch. Exact samples, binary hashes, patch/tree identities and job names
  are in the [evidence](../experiments/m35-d3a-ggml-v090/attention-noindex-results.json);
  the [protocol](../experiments/m35-d3a-ggml-v090/prereg-attention-noindex.json)
  was recorded before its measurements.

## The 16-row ldmatrix remainder and a guarded division spill the D512 kernels

- **Where:** v0.9.0 `ggml/src/ggml-cuda/mma.cuh` `load_ldmatrix_swizzled`
  gained 8-row tiles and, with them, a remainder on the column index
  (`((threadIdx.x / t.I) * (t.J / 2)) % t.J`); for 16-row tiles it is a
  no-op on a warp's lanes. Separately, llmpalooza's empty-row guard in the
  MMA combine (patch 0007 and the F16-query copy
  `src/kernels/ggml/fattn_mma_q16.cuh`) divides under a condition
  (`sum > 0 ? x / sum : 0`).
- **Measured on GB10 (ptxas, sm_121a):** the D512 eight-query, head-group-8
  sparse kernel of the F16-query copy, which DeepSeek V4's prefill runs, spills
  194/148 bytes (stores/loads) at v0.6.0 and 1,152/1,212 at v0.9.0; the
  guard alone accounts for about half, the remainder for the rest, and
  together they restore exactly v0.6.0's 96-byte stack and 194/148 bytes. In
  D3a-f's matched traces the kernel took 8.24 ms a launch at v0.6.0 and
  10.41 ms at v0.9.0 (+26%), with the same 255 registers, grid and shared
  memory ([D3a-g](../experiments/m35-d3a-ggml-v090/README.md#d3a-g-recovering-the-d3a-f-gaps-2026-11-11),
  [spill record](../experiments/m35-d3a-ggml-v090/d3ag-fa-d512-spills.json)).
  With the fix DeepSeek V4's prefill passes the matched gate against v0.6.0 in
  both D3a-g rounds (round 2: C1/C2/C4 prefill −0.28/−0.37/−0.32%,
  [record](../experiments/m35-d3a-ggml-v090/d3ag2-deepseek-speed.json)); on the
  landed tree, whose decode FAIL stopped the gate at three blocks, C4 prefill
  passes (−0.08%) and C1/C2 prefill (+0.24/+0.23%) were still open
  ([record](../experiments/m35-d3a-ggml-v090/d3ag-landed-deepseek-speed.json)).
- **Llmpalooza's handling:**
  [patch 0019](../../third_party/patches/ggml/0019-llmp-ldmatrix-x4-index.patch)
  keeps the v0.6.0 index for 16-row tiles (8-row tiles keep upstream's
  remainder), and the F16-query copy divides by a safe sum
  (`sum > 0 ? sum : 1`) and then selects zero for an empty row: the same
  quotient bits for every non-empty row. Upstream's combine barrier
  (1bb2b9fcb) and `KV_rows` parameter stay; neither changes the spills.
- **Upstream:** the index change is a candidate fix (no behaviour change,
  fewer instructions for 16-row tiles); not yet submitted (upstream policy
  needs human-authored PR text).

## F16 cuBLAS products accumulate in F16 and write F16 (llmpalooza deviates)

`ggml_cuda_mul_mat_cublas` runs an F16 weight's product with
`CUBLAS_COMPUTE_16F` and an F16 destination on NVIDIA from Turing on, so an F16
output head's logits are summed over the hidden width in F16 and rounded to
F16. On Llama 3.3 70B AWQ (K 8,192, 128,256 logits) that put the teacher-forced
mean |ΔNLL| at 0.024 from an FP32 forward of the same weights, against vLLM's
0.003 (RE-073). Llmpalooza's copy (`mul_mat_cublas.cu` `F32Output`) now writes
F32 with `CUBLAS_COMPUTE_32F` on the GB10, as GGML already does for BF16; there
it was also faster (Qwen2.5 0.5B FP16 prefill −7%). Suggested upstream: F16
inputs with F32 accumulation and output for F16 products where the hardware
runs it at full rate, or at least for a vocabulary head (a `GGML_PREC_F32` node
already gets F32 compute, by upcasting the weights).

## `GGML_MAX_SRC` is 12 in llmpalooza's build (patch 0023; no upstream defect)

- **Status:** llmpalooza deviates; nothing to send.
- **Why:** llmpalooza's owner-root attention node (`FlashAttnOwnersNode`,
  `src/kernels/ggml/llmp_ops.cc`) carries a query, a mask, four owners' K
  and V and, since F4a (2026-11-14), the layer's attention sinks: eleven
  real dependencies, one past upstream's ten. Patch 0023 raises the define
  to 12 (`ggml.c` asserts `sizeof(struct ggml_tensor) % 16 == 0`, so an
  odd count does not build);
  every upstream use of it is a loop bound or an array size (`ggml.c`,
  `ggml-alloc.c`, `ggml-backend.cpp`, `ggml-cuda/graph.cuh`), so each tensor
  grows by two pointers and nothing else changes. Upstream has no node of
  more than ten sources, so this is not proposed there.
- **Links:** `third_party/patches/ggml/0023-llmp-max-src-12.patch`,
  [m35-f4a-owner-sinks](../experiments/m35-f4a-owner-sinks/README.md).

## The vector attention's Q4_0 key product subtracts Q's unquantized sum (patch 0024)

- **Status:** to send (a small numerical fix, no speed cost expected).
- **What:** `vec_dot_fattn_vec_KQ_q4_0` (`fattn-common.cuh`) computes
  `d_K · (Σ nib·q · d_Q − 8 · Σx)`, where `Σx` (`Q_ds.y`, from
  `quantize_q8_1_to_shared`) is the sum of Q's unquantized values. The
  rounding error of Q is then weighted by the unsigned code (0..15), not the
  signed one (−8..7): in a block whose scale an outlier sets, every code near
  8 adds about `8 · d_K` times its Q element's rounding error. With attention
  sinks this shifts mass between the sink and the tokens (RE-075; Q4_0 K/V at decode; measured on kv_quant_gpu_test's outlier cases, NMSE 1e-4 to 6.8e-4 before, 1e-5 to 2.3e-5 after). Patch 0024 subtracts 8 from the codes
  (`__vsub4`) and drops the `Q_ds.y` term. The same pattern in
  `vec_dot_fattn_vec_KQ_q5_0` was not changed (not compiled here). On NVIDIA CUDA,
  patch 0024 additionally keeps Q in F32 for `type_K == GGML_TYPE_Q4_0` and
  unpacks adjacent Q4_0 K/V nibbles in pairs with 16 lanes per score (ported
  from `fast-llama.cpp` `cd0fd208b`; `kv_quant_gpu_test` outlier NMSE dropped
  from `1e-5..2.3e-5` to `3.5e-13..1.3e-12`, and GB10 `qwen3-1.7b-q4kv` ABBA
  measured `1.0094x` pp / `1.0057x` tg alongside 0025). The `__vsub4` signed-dot
  fix in `fattn-common.cuh` remains as the fallback for HIP/MUSA.
- **Links:** `third_party/patches/ggml/0024-llmp-fattn-vec-q4-0-signed-dot.patch`,
  [m35-kvq4](../experiments/m35-kvq4/README.md).

## The vector flash attention reads masked-out cells (patch 0025; candidate)

- **Status:** llmpalooza patches; ready to propose.
- **Found:** 2026-11-16 (slice D2f-1d), pin b12318 (`d2712670…` tree).
- **Problem:** `flash_attn_ext_vec` (`fattn-vec.cuh`) reads every K and V cell
  up to `KV_max` (the trailing fully masked tiles, and only when the mask
  scan runs: 1,024 or more queries, several sequences or kv_rows). A
  decode row over a sliding-window layer whose cache holds more cells than
  the window (a ring sized for the window plus a prefill chunk, as
  llmpalooza's are, or llama.cpp's unified KV) reads and weighs every cell
  its mask hides: Muse Glimmer 30B's 39 sliding layers (window 2,048) read
  all 8K cells at an 8K depth.
- **Change:** patch 0025 skips, per warp, the 32 cells of a tile that the
  mask hides (-inf) from every query of the block (`ggml_cuda_any` of the
  warp's mask reads), retains the loaded mask values in `mask_val[ncols]` for
  the retained score addition (including `bias_indexed`) to avoid a second
  `maskh` load, and reduces the per-column maximum with `warp_reduce_max`
  (mask reuse ported from `fast-llama.cpp` `116e95386`). Each warp reads and
  weighs only its own cells (warp syncs only), and a hidden cell adds
  exp(-inf) = 0 to the row sums, keeps the maximum and adds 0 × V, so the
  result is bit-identical.
- **Links:** `third_party/patches/ggml/0025-llmp-fattn-vec-skip-hidden.patch`,
  [m35-d2f1d](../experiments/m35-d2f1d/README.md).

## Stream-K flash attention ignores the mask scan for one-stage kernels (patch 0026; candidate)

- **Status:** llmpalooza patch, scoped to its measured win; measure the other one-stage kernels and
  add a causal-mask hint before proposing.
- **Found:** 2026-11-20 (slice GLM-MX), pin b12318.
- **Problem:** `launch_fattn` (`fattn-common.cuh`) splits stream-K work over the whole KV rectangle
  before the mask scan; on a DGX Spark it prefers whole tiles only for two-stage (async preload)
  kernels. MLA's D576/512 and the other one-stage kernels (`nstages < 2`: D512, D320/256, every
  `ncols2 == 1` kernel) take a causal 4,096-row chunk's full rectangle time (GLM-4.7-Flash: 15.5 /
  30.8 ms a layer for the first two chunks, ratio 1:2, not the visible 1:3).
- **Change:** patch 0026 takes whole tiles for D576/512 at `ncols2 == 4` (GLM-4.7-Flash's 20-head
  group) when 4 rows >= cells, at least two waves and the causal visible share at most the waves'
  efficiency. GLM-4.7-Flash MXFP4_MOE 8K prefill 1.275x (32K 1.035x, 3 runs an arm, disjoint). The first, wider rule gave Mistral Small 4's
  expanded (`ncols2 == 1`) prefill whole tiles at 1.000x, so `ncols2 == 1` keeps stream-K; D512,
  D320/256 and D576 at `ncols2 == 16` were not measured and keep it too.
- **Residual (mask-blindness):** the host cannot see the mask, only that the scan runs; a mask
  hiding less than a causal one (bidirectional media spans, none) could pay up to 1/efficiency
  (1.33x at 75%). An upstream version wants a causal hint from the graph (or the scan's own KV_max
  totals) before widening.
- **Links:** `third_party/patches/ggml/0026-llmp-fattn-whole-tiles-sync.patch`,
  [m35-glm-mx](../experiments/m35-glm-mx/README.md).

## llama.cpp: Mistral 4 GGUFs omit the Llama 4 query scale, and deepseek2 forces mscale^2

- **Status:** open; llmpalooza refuses positions past the scale's length on such GGUFs and
  computes Mistral 4's plain softmax scale.
- **Found:** slice F8 (2026-11-16,
  [m35-f8-mistral-small-4](../experiments/m35-f8-mistral-small-4/README.md) section 1).
- **Problem:** `conversion/mistral3.py` (master 9581154a) writes
  `attention.temperature_scale` for Ministral 3 but not for `Mistral4Model`, so the published
  Mistral 4 GGUFs (unsloth bd93c721) run without the Llama 4 query scale past 8,192 positions.
  Separately, the deepseek2 graph (v0.6.0 `src/models/deepseek2.cpp` lines 440-444 with
  `src/llama-context.cpp` lines 187-213) always applies `mscale^2` to `kq_scale` when YaRN is on:
  `yarn_log_multiplier` 0 keeps `mscale^2` and leaves the RoPE magnitude at 1.4852. Mistral's
  arithmetic (plain scale, RoPE magnitude 1) is reachable only with `rope.scaling.attn_factor`
  `1 / (1 + 0.1 ln 128)` beside `yarn_log_multiplier` 0.
- **Proposed action:** report both: the converter should write `temperature_scale`/`length`
  from `llama_4_scaling_beta`, and Mistral 4 should not take DeepSeek's mscale^2.

## `flash_attn_ext_f16_process_tile` skips `__syncthreads()` before the next Stream-K tile (patch 0030; candidate)

- **Status:** llmpalooza patches; ready to propose.
- **Found:** 2026-12-11 (M3.10 Wave 4G), pin b13046.
- **Problem:** At the end of the `k00` combine loop in `flash_attn_ext_f16_process_tile`
  (`ggml/src/ggml-cuda/fattn-mma-f16.cuh`), the barrier is guarded by
  `if (np > 1 || nbatch_combine != DKQ/2) { __syncthreads(); }`. Under multi-tile Stream-K when
  `np == 1 && nbatch_combine == DKQ/2` (e.g. `D = 256, GQA = 6, ncols = 64`), skipping the barrier
  allows fast warps to enter the next Stream-K tile and overwrite shared memory (`tile_Q`) before
  slower warps finish combining and writing out the current tile, intermittently producing
  non-finite logits (observed on `Clef-Q8_0`).
- **Change:** patch 0030 replaces the conditional barrier with an unconditional `__syncthreads()`.
- **Links:** `third_party/patches/ggml/0030-llmp-fattn-process-tile-sync.patch`, `RE-096`.

## `llama-server b13043` emits `[0, 0, ...]` on `Mistral-Small-4-119B-2603-MXFP4_MOE` and crashes at `mmq.cuh:1496` on `Inkling-2-Mini-GGUF` / `Bolt-24GB-GGUF`

- **Status:** open upstream bug in reference `llama-server b13043` (`llmp-llamacpp-reference:20261207`).
- **Found:** 2026-12-11 (M3.10 ABBA qualification), pin b13043.
- **Problem:** On GB10 (`sm_121`), `llama-server b13043` emits degenerate `[0, 0, ...]` output on `Mistral-Small-4-119B-2603-MXFP4_MOE`, and aborts at `ggml/src/ggml-cuda/mmq.cuh:1496` during 8K prefill on `Inkling-2-Mini-GGUF` (`UD-Q8_K_XL`) and on `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF`.
- **Impact / links:** Blocks `llama-server b13043` as an ABBA comparator for `Inkling-2-Mini-GGUF` and `Bolt-24GB-GGUF` (`RE-097`).

## 1D expert column groups on fused gate/up MMQ (patch 0034; candidate)

- **Status:** llmpalooza patch (ported from `fast-llama.cpp` `94a2df680`).
- **Found:** 2026-12-20 (back-port Batch 1), pin b13046.
- **Problem:** `mmq.cuh`'s `if (has_fusion || !config.stream_k)` early-return
  branch passed `column_group = 0`, bypassing patch `0016`'s 1D expert column
  grouping on all fused gate/up MoE launches.
- **Change:** patch 0034 hoists `int64_t ntiles_dst`, `tiles_nwaves`,
  `tiles_efficiency_percent`, and `column_group` above the `has_fusion` branch,
  launches 1D `dim3(int(ntiles_dst), 1, 1)` with `column_group_tiling` for
  fused NVIDIA expert products (`J >= 64`, `tiles_efficiency_percent >= 90`,
  `ntzw == 1`), and uses `nti_dst = (nrows_x + I_dst - 1) / I_dst` inside
  `mul_mat_q` while keeping non-fused `!config.stream_k` on 2D tiling.
- **Links:** `third_party/patches/ggml/0034-llmp-mmq-fused-expert-column-groups.patch`.

## Vectorized NVFP4 MMQ tile loads (patch 0035; candidate)

- **Status:** llmpalooza patch (ported from `fast-llama.cpp` `c2d4a35f4`).
- **Found:** 2026-12-20 (back-port Batch 5, `BP-16`), pin b13046.
- **Problem:** `ggml_cuda_mmq_load_tiles_nvfp4` (`ggml/src/ggml-cuda/mmq-load-tiles.cuh`)
  loaded NVFP4 scales per sub-block and stored `x_df`/`x_qs` with scalar 32-bit
  shared-memory writes.
- **Change:** patch 0035 loads all four UE4M3 scales with one 32-bit
  `get_int_b4(bxi->d, 0)` read and writes `x_df` (`float4`) and `x_qs` (`int4`)
  with 16-byte shared-memory stores on `AMD_MFMA_AVAILABLE || TURING_MMA_AVAILABLE || AMD_WMMA_AVAILABLE`,
  preserving exact INT8 MMA numerics and the non-MMA fallback path.
- **Links:** `third_party/patches/ggml/0035-llmp-mmq-nvfp4-vec-load.patch`.
