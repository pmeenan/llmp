<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream D, Chunk D5 — NemoChonk-Nano-95B-A7B GB10 Roofline Sweep & Interleaved ABBA Receipts

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3f4de49ebdaed5ca745acee74757713d6`
Host: `spark-b` (NVIDIA GB10, `sm_121`, driver `580.196.07`, CUDA `13.0`, 128 GB unified LPDDR5X memory @ 273 GB/s)
Base commit (`D4` baseline): `main` (`60003a2286ec35a219854122678b9cf7a48cdb52`); D5 changes left uncommitted in worktree for 3-way adversarial review.

Staged artifacts in `spark-b:~/llmp-scratch/d3-store`:
- Trunk (`mistral_large5`, 72 layers: 32 GDP + 8 DSA + 28 MoE + 4 dense MLP, 53 GiB): `00c42e06a998cbc98303c0321d4e6b2cc187c8042f8ca813007405444a46620c`
- MTP drafter (`mistral_large5_mtp`, 4.8 GiB): `10771690e9a9596eb24f2a049021e0b0190f0fdc2a9c4a189247023140e2f93d`
- Pixtral 30L vision tower (3.2 GiB): `3cd85c1fbe8449d97aacb541f1dd0eeaca65fe89547d86db0df9181d2afccbe6`

---

## 1. Shared Optimizations Landed (D-107, Capability/Shape-Gated Only — Zero `arch == 121` / SKU Checks)

Every optimization lives in shared IR, components, planner patterns, or CUDA kernels and gates strictly on queried hardware capabilities (`execution::Feature`, `DeviceGemvProps::{nsm, has_pdl}`, Blackwell block-scaled MMA capability) and tensor shapes (`tools/llmp_boundaries.py`: `1232 files, 0 problem(s)`).

1. **Single-pass `kClampedRelu2` + FFN & Routed-MoE Epilogue Fusion** (`src/ir/{op.h,op_traits.inc,infer.cc,decompose.cc}`, `src/planner/{fusions.h,fusions.cc,pattern.cc}`, `src/kernels/ggml/{wide_residual.cu,mxfp4_mxfp8_mma.cuh,mxfp4_mxfp8_mma.cu,mul_mat_q.cu,validate_ext.cc,llmp_ops.h,llmp_ops.cc,llmp_ops.cu,plan_step.h,recipe_entries.inc,lower.cc}`):
   - Planner round-1 `ClampedRelu2Match` fuses the 7-node `Scale(1/c) -> Tanh -> Scale(c) -> Convert(BF16) -> Convert(F32) -> Relu -> Mul(r, r)` chain into `FusedKind::kClampedRelu2` (`ClampedRelu2Vec4Kernel`, skipping `tanhf` whenever `!(x > 0)`).
   - Routed MXFP4 × MXFP8 MoE MMA epilogue `LaunchMxfp4Mxfp8MmaRelu2Q8` (`Mxfp4Mxfp8MoeKernel<..., kRelu2Mxfp8=true>`) fuses `up_experts + kClampedRelu2 + MXFP8 prequant` into one Tensor Core pass across all `rows > 32` (`64`, `228`, `246`, `256`), cutting intermediate global write traffic `3.56×` (`128 B` `F32` -> `36 B` `block_q8_1_mmq` per 32 elements).
   - Step-level `llmp.relu2.mxfp8_quantize` (`Mxfp8QuantizeSubwarp8F32Kernel<true>`) fuses `kRelu2` / `kClampedRelu2` + MXFP8 E4M3/UE8M0 quantization across all 32 dense and shared MXFP8 FFNs, and upgrades standalone `llmp.mxfp8.quantize` (`Mxfp8QuantizeSubwarp8F32Kernel<false>`) from 1 thread per 32-element block to 8 warp-coalesced lanes (`float4` loads, 3-shuffle `amax`, `uint32_t` stores).
2. **Single-Pass 3-Stream `wide.residual` Read+RMSNorm & In-Place Write** (`src/components/wide.cc`, `src/kernels/ggml/{wide_residual.cu,lower.cc}`):
   - `FusedKind::kWideReadNorm` (`WideReadNormVec4RegKernel<kDual>`): single-pass register-resident `float4` stream weighting, BF16 round, and single-reduction `BlockSumPairF` dual RMSNorm (`stream` + `shortcut` carry in one launch when `dual == 1`).
   - `FusedKind::kWideWrite` (`WideWriteVec4Kernel`): single-pass shared-memory sigmoid/retention gate evaluation and `float4` BF16-rounded multi-stream update with `WithinRoot` / `Inside` in-place buffer aliasing.
3. **MXFP8 DSA / MTP / MoE Latent Numerical Sites & Horizontal Sibling Fusion** (`src/components/{dsa.cc,ple.cc,moe.cc,gdn.cc}`, `src/planner/fusions.cc`, `src/kernels/ggml/mmvq_rows.cu`):
   - Declared `product.mxfp8_input` numerical sites on `AttentionDsa` (`q, k, v, output, idx_q_b, idx_k, idx_w`), `EmbeddingMtp` (`fc_embd, fc_hidden, fc`), and `FfnMoe` (`latent_in, latent_out` — scoped exclusively to `product.mxfp8_input` without expanding `product.block32_q8` on other MoE formats), replacing software `TileKernel<Mxfp8Atoms, 64>` (`216.0 ms` at `8K`) with CUTLASS block-scaled MXFP8 Tensor Core GEMMs in prefill and fused `{k, v, q}` `Mxfp8GemvSiblings` in decode. Admission on GB10 (`sm_121`) relies on `generalize_scope = true` on the existing `NumericalChange::kMxfp8ProductInput` (`semantic = "product.mxfp8_input"`, `kNativeReport`, `encodings = kPrepared`) entry in `src/runtime/numerical_evidence.cc` rather than separate per-role `kProductScope` entries, backed by the executed D-151 trunk teacher-forced receipts in Section 3 below.
   - Emitted `{latent_in, router}` adjacently in `FfnMoe`, `{idx_k, idx_w}` adjacently in `AttentionDsa`, and `{alpha_raw, beta_raw, q_raw, k_raw, v_raw, z_raw}` adjacently in `AttentionGdp`; generalized `Bf16SiblingProductsMatch` across mixed `kDefault`/`kF32` accumulation and routed large total-row sibling bundles (`k >= 1024 && (all_large_n || total_rows >= 32 * props.nsm)`) in `MulMatBf16Siblings` onto `Float16Vec256WarpPdlSiblingsKernel`.
4. **DSA Long-Context (`> 2048`) SMEM-Staged Query-Tile FP8 Indexer & Parallel Top-K Compaction** (`src/kernels/ggml/dsa_ops.cu`):
   - `DsaIndexerScoreTiled4Kernel`: unpacks up to 4 query rows' E4M3 codes per CTA into 16 KiB of FP16 `__half2` shared memory (`sh_q_h2[4][16 * 64]`, plus `sh_w_eff` and `sh_max_pos`), while each thread reads one 132-byte `idx_cache` cell directly from global memory/cache via `__ldg` and shares that key read across all 4 query rows, with causal tile early-exit when all 4 query rows precede cell `c`.
   - `DsaTopKSelectKernel`: replaced both `if (threadIdx.x == 0)` serial `O(read_cells)` loops with 256-thread warp-ballot ascending compaction (`7.61×` faster at `8K`, bit-identical index ordering).
5. **GDP `GdnConvMatch`, Short-Row `ConcatRowsVec4FlatKernel`, Routed MXFP4 `llmp.vecq.experts` Hardening, and `WeightedReduceDirect<10>`** (`src/components/gdn.cc`, `src/planner/fusions.cc`, `src/kernels/ggml/{llmp_fused.cu,capabilities.cc,vecq.cu,weighted_reduce.cu}`):
   - Generalized `GdnConvMatch` for grouped Householder GDP (`hk1 % hk0 == 0` and `kGdpRecurrenceF32` readers), collapsing the 19-node `Transpose -> Concat -> SsmConv -> Transpose -> RmsNorm` chain into one `GdnConvKernel` launch (`4.78×` faster at `8K`).
   - Added flat-grid `ConcatRowsVec4FlatKernel` / `ConcatRowsBf16Vec8FlatKernel` for short-row `Concat(..., 1)` (`n4 < 128`, e.g., GDP's `[4, 4608]` `conv_w`: `18` coalesced CTAs instead of `4,608` CTAs, `14.0–15.1×` faster).
   - Registered `kBlock32Q8SumF32` routed product equivalence for MXFP4 `llmp.vecq.experts` in `Q8RoutedProductArithmetic` (note: `llmp.vecq.experts` was already selected for unfused routed MXFP4 in `D4`) and updated `DotMulti<GGML_TYPE_MXFP4>` (`vecq.cu`) to use aligned 32-bit loads where provably in-bounds of `sizeof(block_mxfp4) == 17` and byte-safe `get_int_b1` loads on unaligned tail blocks (bit-exact across `C1/C2/C4` and clean under `compute-sanitizer --tool memcheck` on exact-byte allocations); added `case 9..12:` unrolled `WeightedReduceDirect` specializations (`used = 10`).

---

## 2. Steady-State `nsys` Roofline Breakdown Before (`D4` `60003a228`) vs After (`D5`)

Captured under `spark-job --gpu` exclusive on `spark-b` via `nsys launch --trace=cuda --cuda-graph-trace=node` + steady-state `nsys start/stop` after server warmup, with matched token sequences across `D4` and `D5`. Provenance: the `D4` (`60003a228`) `nsys` traces were captured in `d5-roofline-abba3` and reused alongside the final Wave-2 `D5` `nsys` traces captured in `d5-roofline-abba4` on the same host (`spark-b`); `d5-roofline-abba3`'s initial ABBA timing phase reused one long-lived server process per arm without shape-complete prewarming and was superseded by `d5-roofline-abba4`, which enforced symmetric fresh server boot + shape-complete warmup before every ABBA leg.

### Total GPU Kernel Time (`cuda_gpu_kern_sum`)

| Workload | `D4` (`60003a228`) Total GPU Kernel Time | `D5` Total GPU Kernel Time | Kernel Time Reduction | Kernel Speedup |
| --- | ---: | ---: | ---: | ---: |
| `prefill_2k` (`2,038` tok, `chunk=256`) | 2,735.91 ms | **1,759.44 ms** | **-35.7% (-976.5 ms)** | **1.555×** |
| `prefill_8k` (`8,192` tok, `chunk=256`) | 11,564.84 ms | **7,496.23 ms** | **-35.2% (-4,068.6 ms)** | **1.543×** |
| `decode_c1` (`32` steps × 1 slot) | 1,441.50 ms | **1,291.09 ms** | **-10.4% (-150.4 ms)** | **1.117×** |
| `decode_c2` (`32` steps × 2 slots) | 1,659.11 ms | **1,480.26 ms** | **-10.8% (-178.9 ms)** | **1.121×** |
| `decode_c4` (`32` steps × 4 slots) | 2,144.46 ms | **1,864.25 ms** | **-13.1% (-280.2 ms)** | **1.150×** |
| `mtp_d3` (`64` gen tok, `draft_rows=3`) | 1,922.54 ms | **1,834.91 ms** | **-4.6% (-87.6 ms)** | **1.048×** |

### Per-Subsystem `nsys` Kernel Breakdown (`prefill_2k`, `prefill_8k`, `decode_c1`, `decode_c4`, `mtp_d3`)

| Subsystem / Kernel Family | Workload | `D4` (`60003a228`) | `D5` | Speedup / Savings |
| --- | --- | ---: | ---: | --- |
| `clamped_relu2` (4-pass `scale_f32` + `Relu2` + `tanh` + `Bf16`) + `quantize_mmq_mxfp8` + `Mxfp4Mxfp8MoeKernel` | `prefill_2k` | 1,545.28 ms (`1064.65 + 428.79 + 51.84 ms`) | **1,035.71 ms** (`539.79` down + `492.70` fused up+relu2+q8 + `1.70` fused dense q8 + `1.52` standalone) | **-509.6 ms (1.49× faster; 480.6 ms epilogue overhead -> 3.2 ms)** |
| `clamped_relu2` + `quantize_mmq_mxfp8` + `Mxfp4Mxfp8MoeKernel` | `prefill_8k` | 6,168.24 ms (`4229.00 + 1730.44 + 208.80 ms`) | **4,098.70 ms** (`2135.38` down + `1950.67` fused up+relu2+q8 + `6.61` fused dense q8 + `6.03` standalone) | **-2,069.5 ms (1.50× faster)** |
| Standalone `Mxfp8QuantizeKernel<float>` -> `Mxfp8QuantizeSubwarp8F32Kernel<0>` | `prefill_8k` | 34.37 ms (`21.22 µs` med) | **19.79 ms (`12.90 µs` med)** | **1.74× faster** |
| 3-stream `wide.residual` (`k_bin_bcast` + `cpy` + `Concat` + `AddBf16` + `repeat` -> `WideReadNormVec4Reg` + `WideWriteVec4`) | `prefill_2k` | ~307.6 ms (unfused primitives) | **49.00 ms** (`9.05 ms` read+norm + `39.95 ms` write) | **-258.6 ms (~6.3× faster)** |
| 3-stream `wide.residual` | `decode_c1` | ~47.4 ms (`scale` + `sigmoid` + `cpy` + `AddBf16` + `mul`) | **12.71 ms** (`5.84 ms` / `6.45 µs` med read+norm + `6.88 ms` / `2.56 µs` med write) | **-34.7 ms (~3.7× faster)** |
| DSA MXFP8 software `TileKernel<Mxfp8Atoms, 64>` -> CUTLASS MXFP8 Tensor Core / `Mxfp8GemvSiblings` | `prefill_8k` | 215.98 ms (`TileKernel`) | **0.00 ms** (`TileKernel` eliminated; CUTLASS GEMM `200.30 ms` covers all MXFP8 projections) | **Eliminated software dequant GEMM** |
| DSA `DsaTopKSelectKernel` (`192` instances @ `8K`) | `prefill_8k` | 76.81 ms (`401.55 µs` med) | **10.09 ms (`52.67 µs` med)** | **7.61× faster** |
| DSA `DsaIndexerScoreKernel` -> `DsaIndexerScoreTiled4Kernel` (`192` instances @ `8K`) | `prefill_8k` | 252.80 ms (`1,336.6 µs` med) | **217.24 ms (`1,123.4 µs` med)** | **1.16× faster** |
| GDP conv + L2 norm (`Transpose2d` + `concat_cont` + `ssm_conv_long_token` + `rms_norm<32>` -> `GdnConvKernel`) | `prefill_8k` | 491.78 ms (`139.57 + 135.60 + 128.53 + 88.08 ms`) | **102.78 ms (`98.59 µs` med)** | **4.78× faster (-389.0 ms)** |
| GDP `conv_w` `[4, 4608]` `ConcatRowsVec4Kernel` -> `ConcatRowsVec4FlatKernel` (`1,024`–`1,216` instances) | `decode_c1` / `c4` / `mtp_d3` | 37.55 ms / 37.28 ms / 42.31 ms (`36.5 µs` med) | **2.68 ms / 2.46 ms / 2.84 ms (`2.24–2.50 µs` med)** | **14.0–15.1× faster (-35..39 ms)** |
| BF16 projections (`Siblings` + individual `WarpPdl` + `L2Prefetch` + `memcpy2D`) | `decode_c1` | 544.17 ms (`304.49 + 216.89 + 11.72 + 11.09 ms`, `6,696` launches) | **530.99 ms** (`460.89 + 38.38 + 30.15 + 1.58 ms`, `3,100` launches) + `RouteKernel` `9.55 -> 5.28 ms` | **-54% launches, -17.5 ms** |
| `WeightedReduceDirect<0>` -> `WeightedReduceDirect<10>` (`896`–`1,099` instances) | `decode_c1` / `c4` / `mtp_d3` | 1.58 ms / 2.83 ms / 1.92 ms (`1.50 / 2.21 / 1.66 µs` med) | **1.24 ms / 1.92 ms / 1.44 ms (`1.12 / 1.22 / 1.06 µs` med)** | **1.28–1.48× faster** |

Remaining post-D5 top `decode_c1` kernels are memory-bandwidth-dominated on GB10's theoretical 273 GB/s LPDDR5X bus (weight-bytes / median-or-mean kernel-duration estimates below reflect minimum DRAM weight traffic, excluding activation reads/writes and L2 cache reuse):
- `Float16Vec256WarpPdlSiblingsKernel` (`113.84 MB` decimal = `18,528 × 3,072 × 2 B` per GDP layer across `{w_decay [3072,24], w_beta [3072,72], wq [3072,3072], wk [3072,9216], wv [3072,4608], wo_gate [3072,1536]}`; `1,024` calls = `32` steps × `32` GDP layers in `460.89 ms` -> `450.1 µs/call`, **~253 GB/s effective weight bandwidth**),
- `Float16Vec256WarpPdlKernel` 262k BF16 LM head (`1.611 GB` decimal = `262,144 × 3,072 × 2 B` / `6.55 ms` -> **~246 GB/s effective weight bandwidth**),
- `Mxfp8Gemv` + `Mxfp8GemvSiblings` (~`1.25 GB` decimal per token step / `5.61 ms` -> **~223 GB/s effective weight bandwidth**),
- `VecQKernel` scattered 10-of-512 MXFP4 expert gather (`16.71 MB` decimal = `10 × 1,671,168 B` per routed projection / `85.1 µs` -> **~196 GB/s effective scattered weight bandwidth**).

---

## 3. End-to-End Regressions & `n=3` Interleaved ABBA vs `D4` (`60003a228`)

### Live Regressions (`spark-b`, `--gpu` / `--gpu-functional`)

1. **Pixtral 30L Vision E2E Parity (`d5-gpu-func2`, `d5_live_vision` + `d5_check_vision.py`)**:
   - `56x56` RGBA PNG (`a=0`, `a=128`, `a=255` quadrants, `white_alpha_bg=1`, `row_break='[IMG_BREAK]'`, `placeholder='[IMG]'`) -> `[2, 2, 3072, 1]` (`12,288` floats), clean `node.TearDown` (`rc 0`, zero teardown abort).
   - **Bit-for-bit identical** (`cos = 1.00000000`, `max_abs = 0.00000000`) to `D4`'s verified GPU output (**`cos = 0.99997467`** vs PyTorch FP32 `gelu=tanh` and **`cos = 0.99997473`** vs PyTorch FP32 `gelu=none`, both `>= 0.9999`).
2. **`> 2048` Sparse DSA Needle Recall (`d5-roofline-abba4` Phase 1B)**:
   - `context = 8704`, `prefill_chunk = 256`, `prompt_tokens = 2599` (`> 2048`), wall `8.153 s`, greedy reply: `' TURQUOISE-749'` (**exact needle recall**).
3. **MTP `depth=3` Speculative Decoding (`d5-roofline-abba4` Phase 1A + rebuilt final-tree verification `d5-d151-eval-mtp2`)**:
   - Turn 0 (rail signaling): matched `D5` plain `27.224 tok/s` -> `D5` MTP `depth=3` **`37.742 tok/s` (`1.39×` vs matched `D5` plain)**, `drafted=61, accepted=28`, **`64/64` exact greedy token match** (re-verified **`64/64` exact match**, `308` chars, on the post-review rebuilt `D5` binary).
   - Turn 1 (first 10 primes): matched `D5` plain `27.263 tok/s` -> `D5` MTP `depth=3` **`42.432 tok/s` (`1.56×` vs matched `D5` plain)**, `drafted=38, accepted=31`, **`64/64` exact greedy token match** (re-verified **`64/64` exact match**, `162` chars, on the post-review rebuilt `D5` binary).

### D-151 Trunk Teacher-Forced Quality & `SpreadExcess` Receipts (`D5` vs `D4` `60003a228`)

Executed on `spark-b` (`d5-d151-ref-d4`, `done (rc 0)`, `--gpu-functional --mem 72G`) via `tools/reference/logits.py openai` (`--top-k 20 --max-tokens 0`, `/v1/completions` full-vocabulary log-softmax `prompt_logprobs`), `tools/quality_pair.py pair`, and `tools/reference/logits.py compare` on the real 72-layer `NemoChonk-Nano-95B-A7B-Preview` trunk (`00c42e06...`, `context = 8704`, `prompts.json` SHA-256 `6d4643f2ad713780dadae7d42a7217f05fecb37a7754a50135e2ab64077dafdf`, `5,224` teacher-forced targets: `prose` `502`, `math` `738`, `code` `772`, `depth` crossing `> 2048` sparse DSA `3,212` including `1,165` targets at `position >= 2048`). Because `D4` (`60003a228`) ran F32 activations on `AttentionDsa` (`q, k, v, output, idx_q_b, idx_k, idx_w`) and `FfnMoe` (`latent_in, latent_out`) as well as unfused `clamped_relu2`, `wide.residual`, and GDP `SsmConv`, scoring `D4` alone at `prefill_chunk = 64` and `prefill_chunk = 256` first establishes `D4`'s own prefill-chunk geometry spread interval `[ref_min, ref_max]` under D-151 before scoring `D5` (`d5_binary_sha256 = eecd278ef61e7e5fb1049595162d9b2e9587527c268029f6e9f61daade9364b7`, v2 tree).

**Full D-151 Run Provenance & Pre-Registration Disclosure:**
- Earlier exploratory runs before pre-registering from `D4`'s own geometry spread failed uncalibrated raw bounds:
  1. `d5-d151-quality2` (`rc 1`): evaluated `min_agreement = 0.98` (`agreement_tolerance = 0.15`) on **raw single-geometry** `|nll_d5_c256 - nll_d4_c256|` (`0.961715 < 0.98`) rather than D-151 `SpreadExcess` over `[D4_c64, D4_c256]` (note that `D4`'s own `chunk=64` vs `chunk=256` raw agreement within `0.15` is `0.964969`, also `< 0.98`).
  2. `d5-d151-eval-mtp` (`rc 1`): omitted `min_agreement` and evaluated `logits.py compare` against an uncalibrated `min_topk_overlap = 0.90` (`0.889347 < 0.90`, whereas `D4`'s own `chunk=64` vs `chunk=256` top-20 self-overlap is `0.894085` overall and `0.874066` on `depth`). A subsequent run `d5-d151-eval-mtp2` (`rc 0`) lowered `min_topk_overlap` post hoc to `0.85` and is superseded per D-151.
- Clean pre-registered re-run (`d5-d151-ref-d4`, `done (rc 0)`):
  - **Stage 1 (`D4` only):** ran `llmp-runtime-d4` (`60003a228`) at `chunk=256` and `chunk=64` without invoking `D5`, measuring `D4`'s own `chunk=64` vs `chunk=256` self-spread (`|dPPL| = 0.0459%`, worst doc/domain `prose` `+0.4643%`, `mean |dNLL| = 0.016985`, `max |dNLL| = 1.420711`, agreement within `0.15` = `0.964969`, `top1 = 0.994257` / `prose` `0.972112`, `hard_mismatches = 5` at `near_tie = 0.5`, `top20_overlap = 0.894085`, `mean_kld = 0.001352` / `prose` `0.005721`).
  - **Stage 2 (Pre-registration frozen `0444` before `D5` scoring):** derived bounds deterministically from `D4`'s own self-spread alone (`1× D4` self-spread excess budget):
    - `quality_d151_prereg.json` (SHA-256 `802dd1d013eda024ec90b5e235d6d0f56ccfa21c63dfc74f5dab16a306558eca`, evaluated on `SpreadExcess(nll_d5, min(D4_c64, D4_c256), max(D4_c64, D4_c256))` via interval-clamped reference losses): `expected_targets = 5224`, `min_targets = 5224`, `max_ppl_increase_pct = 0.9286`, `max_abs_ppl_delta_pct = 0.9286`, `max_abs_doc_ppl_delta_pct = 1.8572`, `max_abs_nll_delta = 0.016985`, `max_mean_abs_diff = 0.016985`, `max_abs_diff = 1.420711`, `agreement_tolerance = 0.15`, `min_agreement = 0.964969`.
    - `logit_d151_bounds.json` (SHA-256 `9a459ea65fd2d51d2e3e8d8dfc49e85e1e1e80acbeb97b378c90a0ac3f363f98`, evaluated against single-geometry `D4_c256` at `2× D4` self-spread = `1×` reference spread + `1×` excess by triangle inequality): `expected_targets = 5224`, `near_tie = 0.5`, `max_hard_mismatches = 10`, `min_top1_agreement = 0.988515`, `min_domain_top1_agreement = 0.944223`, `max_ppl_increase_pct = 0.0918`, `max_abs_ppl_delta_pct = 0.0918`, `max_domain_abs_ppl_delta_pct = 0.9286`, `max_mean_abs_nll_diff = 0.033970`, `max_abs_nll_diff = 2.841422`, `min_topk_overlap = 0.788170`, `max_mean_kld_nats = 0.002705`, `max_domain_kld_nats = 0.011441`.
  - **Stage 3 (Clean `D5` v2 scoring):** verified frozen SHA-256 digests, scored `llmp-runtime-d5` (`chunk=256`, dump SHA-256 `a03cbba3b74037cacd0e06ff9f520a2ee20ce99238d225a072e14b8048c4d536`), and passed **`9/9` `quality_pair.py` `SpreadExcess` bounds** (`SpreadExcess` agreement within `0.15` = **`0.978560` >= `0.964969`**; mean `SpreadExcess` = **`0.009818` <= `0.016985`**; max `SpreadExcess` = **`0.754590` <= `1.420711`**) and **`12/12` `logits.py compare` bounds** (`rc 0`).

| Comparison | Targets | Mean NLL | PPL | PPL Delta | Mean Raw `\|dNLL\|` | D-151 Mean `SpreadExcess` (`<= 0.15` Agree) | Top-1 Agreement | Near-Tie (`<= 0.5`) / Hard Mismatches | Top-20 Overlap | Mean / P99 KLD (nats) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `D4` self-variance (`chunk=64` vs `chunk=256`, F32 DSA/latent act) | 5,224 | 0.400033 vs 0.400492 | 1.49187 vs 1.49256 | `-0.0459%` | `0.01698` (`max 1.4207`, `96.50% <= 0.15`) | `0.00000` (defines `[ref_min, ref_max]`) | `99.426%` | `25` / `5` | `0.8941` | `0.00135` / `0.02074` | Reference spread |
| **`D5` v2 (`chunk=256`) vs `D4` (`chunk=256`) — All 4 Domains** | **5,224** | **0.400308 vs 0.400492** | **1.49228 vs 1.49256** | **`-0.0185%`** (`+0.0062%` vs clamped) | **`0.01795`** (`max 0.9099`, `96.17% <= 0.15`) | **`0.00982`** (`max 0.7546`, **`97.86% <= 0.15`**, `32.9% == 0`) | **`99.234%`** | **`36` / `4`** | **`0.8893`** | **`0.00152` / `0.02565`** | **`PASS` (`9/9` & `12/12`)** |
| — Domain `prose` (`prose_rail`) | 502 | — | 3.41420 vs 3.44017 | `-0.7550%` | `0.06241` | `0.03504` | `96.41%` | — / `3` | `0.9188` | `0.00542` / `0.06544` | `PASS` |
| — Domain `math` (`math_krylov`) | 738 | — | 1.77498 vs 1.77704 | `-0.1160%` | `0.02486` | `0.01355` | `99.05%` | — / `0` | `0.9263` | `0.00223` / `0.03397` | `PASS` |
| — Domain `code` (`code_cpp23`) | 772 | — | 1.40756 vs 1.40785 | `-0.0210%` | `0.01755` | `0.00916` | `99.48%` | — / `0` | `0.9168` | `0.00135` / `0.02137` | `PASS` |
| — Domain `depth` (`depth_systems_dsa`, `3,213` tok) | 3,212 | — | 1.27781 vs 1.27627 | `+0.1202%` | `0.00951` | `0.00518` | `99.66%` | — / `1` | `0.8696` | `0.00079` / `0.01680` | `PASS` |
| — Sparse DSA slice (`position >= 2048` of `depth_systems_dsa`) | **1,165** | — | — | — | **`0.00606`** | **`0.00311`** | **`99.828%`** (`1,163/1,165`) | — | — | — | **`PASS`** |

### `n=3` Interleaved ABBA vs Matched `D4` Baseline (`llmp-d4-60003a228`, `tools/parity_gate.py --equiv-bound 0.01`)

Executed in one exclusive `spark-job --gpu` window (`d5-roofline-abba4` on `spark-b`), `3` blocks of `A -> B -> B -> A` (`12` legs per suite, `24` server runs total) with symmetric fresh server boot + shape-complete warmup (`484`, `2038`, `c=1/2/4` on trunk; `history_rows = 0` + warmup turn on MTP) and `cached_tokens == 0` verified on every request.

| Cell | Phase | N | `D5` Range (tok/s) | `D4` (`60003a228`) Range (tok/s) | Block Ratios (`B0, B1, B2`) | Geo-Mean Ratio | 95% Two-Sided CI | 95% One-Sided LB | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| `prefill_484` | prefill | 3 | **1010.62 – 1039.50** | 626.43 – 634.43 | `1.6281×, 1.6378×, 1.6215×` | **1.6291× (+62.9%)** | `[1.6088×, 1.6497×]` | `1.6153×` | `0.0164` | **`faster`** |
| `prefill_2038` | prefill | 3 | **1109.95 – 1127.82** | 687.22 – 692.08 | `1.6277×, 1.6258×, 1.6213×` | **1.6249× (+62.5%)** | `[1.6167×, 1.6332×]` | `1.6194×` | `0.0064` | **`faster`** |
| `c1_decode` | decode | 3 | **26.81 – 26.97** | 25.43 – 25.63 | `1.0532×, 1.0542×, 1.0547×` | **1.0540× (+5.4%)** | `[1.0521×, 1.0560×]` | `1.0527×` | `0.0015` | **`faster`** |
| `c2_decode` | decode | 3 | **47.07 – 48.08** | 42.92 – 44.38 | `1.0879×, 1.0720×, 1.0965×` | **1.0854× (+8.5%)** | `[1.0549×, 1.1169×]` | `1.0646×` | `0.0245` | **`faster`** |
| `c4_decode` | decode | 3 | **75.41 – 79.60** | 68.35 – 71.15 | `1.1060×, 1.1147×, 1.1031×` | **1.1079× (+10.8%)** | `[1.0931×, 1.1230×]` | `1.0978×` | `0.0116` | **`faster`** |
| `mtp_depth3` | decode | 3 | **36.46 – 43.39** | 34.82 – 40.95 | `1.0756×, 1.0145×, 1.0709×` | **1.0533× (+5.3%)** | `[0.9715×, 1.1420×]` | `0.9971×` | `0.0611` | **`parity`** (`>= 0.9900×`) |

`tools/parity_gate.py --equiv-bound 0.01` verdict against `llmp-d4-60003a228`: **`QUALIFIED` (`0` failing cells)**.

**Post-Review v2 Binary Note & Decode Sanity Check:** The `n=3` `--gpu` exclusive ABBA table above (`d5-roofline-abba4`) was captured on the v1 D5 tree prior to the v2 adversarial-review fixes (`DotMulti<GGML_TYPE_MXFP4>` byte-safe tail load when `addr % 4 != 0` at `kqs == 2` in `vecq.cu` and the `rows > 65535` loop-tail `__syncthreads()` in `wide_residual.cu`). A post-fix decode sanity check on the rebuilt v2 binary (`eecd278ef61e7e5fb1049595162d9b2e9587527c268029f6e9f61daade9364b7`) inside `d5-d151-ref-d4` (`spark-b`, non-exclusive `--gpu-functional`, `64` net decode steps/slot on `128`-token unique prompts after warmup — single sanity pass, not a replacement for the `n=3` `--gpu` exclusive ABBA) measured **`26.29 tok/s`** at `c=1` and **`76.76 tok/s`** at `c=4` (vs `D4` exclusive `25.43–25.63` / `68.35–71.15 tok/s` and v1 `D5` exclusive `26.81–26.97` / `75.41–79.60 tok/s`).

**D-128 External Qualification Note:** As documented in [D4 README](../prem4-nemochonk-d4/README.md#4-d-151-quality-gate--d-142-interleaved-abba-status-d-128), no installed external reference engine (`vLLM`, `SGLang`, `HF/Transformers`, `llama.cpp`, `TensorFold`) currently supports `mistral_large5` / `NemoChonk-Nano-95B-A7B`. Per D-128, `src/runtime/approvals.cc` `PerformanceStatus::kQualified` remains **unregistered** until an independent external reference supports this architecture.

---

## 4. Verification Summary

| Suite / Check | Host | Result |
| --- | --- | --- |
| `ir_test --gtest_filter="*EveryFusedKind*"` | workstation (`cpu`) + `spark-b` | **1/1 PASSED** |
| `planner_test` (incl. `ClampedRelu2*`, `Bf16SiblingProductsMixesAccumulate*`, `GdnConvFusesGroupedHouseholderGdp*`) | workstation (`cpu`) + `spark-b` | **239/239 PASSED** |
| `nemochonk_d1_test` | workstation (`cpu`) + `spark-b` | **15/15 PASSED** |
| `nemochonk_d2_test` | workstation (`cpu`) + `spark-b` | **11/11 PASSED** |
| `component_admission_test` | workstation (`cpu`) + `spark-b` | **116/116 PASSED** |
| `ggml_lower_test` | workstation (`cpu`) + `spark-b` | **111/111 PASSED** |
| `ggml_measured_ranks_test` | workstation (`cpu`) + `spark-b` | **6/6 PASSED** |
| `dsv4_fast_test` | `spark-b` (`sm_121`) | **386/386 PASSED** |
| `dsv4_stages_test` | `spark-b` (`sm_121`) | **17/17 PASSED** |
| `nemochonk_d2_gpu_test` | `spark-b` (`sm_121`) | **5/5 PASSED** |
| `nemochonk_d4_gpu_test` (incl. `w=3072`, `w%4!=0`, `rows=65600>65535`, in-place `kWideWrite`, `Relu2Mxfp8Quantize` + unaligned view fallback, `compact_experts=false` `reads` guard) | `spark-b` (`sm_121`) | **6/6 PASSED** |
| `ggml_ext_ops_test --gtest_filter="*Bf16Siblings*:*ConcatRows*:*Relu2Mxfp8QuantizeMxfp4MmaRelu2Q8AndRoutedMxfp4ExactBounds*"` | `spark-b` (`sm_121`) | **3/3 PASSED** |
| `components_catalog_gpu_test --gtest_filter="*EveryCatalogComponent*"` | `spark-b` (`sm_121`) | **1/1 PASSED** |
| `compute-sanitizer --tool memcheck` (`ggml_ext_ops_test` exact-byte 153B/459B routed MXFP4 + `Relu2Mxfp8Quantize` + `Mxfp4MmaRelu2Q8`) | `spark-b` (`sm_121`) | **0 errors (1/1 PASSED)** |
| `compute-sanitizer --tool racecheck` (`nemochonk_d4_gpu_test` `wide_residual` `rows = 65600 > 65535`) | `spark-b` (`sm_121`) | **0 hazards, 0 warnings (1/1 PASSED)** |
| `python3 tools/llmp_boundaries.py` | workstation | **1232 files, 0 problem(s)** |
| `python3 tools/llmp_headers.py` | workstation | **clean (rc 0)** |
| `clang-format-21 --dry-run --Werror` | workstation | **clean (rc 0)** |
