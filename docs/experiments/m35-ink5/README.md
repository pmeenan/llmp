<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-5: Inkling 2 Mini speed census and first optimization pass (2026-11-21)

Slice INK-5 of the INK plan item (`docs/plan.md`), on `spark-b` over the published Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257` (content
`5d3f85d1...`, F16 K/V, `context = 10240`, `max_slots = 4`, recipe default `prefill_chunk = 1024`).
vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill `2,832.4` tok/s, C1/C2/C4
`35.9 / 54.4 / 45.9` tok/s.

## 1. Baseline census (`main` at `c22edf1f`)

### Primitive fallbacks (`--debug-plans`, job `ink5-base-census4`)
Every installed plan reported `max_primitive_fallbacks: 52` (`max_available_fast_fallbacks: 52`):
- **48 `route` fallbacks** (all 48 layer visits): `ir::RouteKind::kSigmoidTopK` with `router_bias`,
  `normalize`, `route_scale = 8.0`, `experts = 128`, `used = 8` had no eligible fused `kRoute`
  implementation (`llmp.moe.sigmoid_route` only accepted `kSqrtSoftplusBias` <= 16 rows and `kHash`).
- **4 `expert_reduce` fallbacks** (MXFP8 layers 20–23): `ggml.topk_moe.scaled_reduce.fused` required
  a gathered per-slot `down_scale` operand (source 3), which the 4 MXFP8 layers do not have;
  `llmp.moe.weighted_reduce` (`RunDsv4WeightedReduce`) already existed for unscaled `kExpertReduce`
  but was not registered as an `Op::kExpertReduce` capability.

### Per-kernel GPU census (`nsys --cuda-graph-trace=node`, job `ink5-base-census5`)
- **1,024-row prefill step** (`2,146.9 ms` GPU span, `1,993.8 ms` kernel sum, `8,030` launches):
  1. `TileKernel<Nvfp4Atoms, 64>` (88x): `472.5 ms` (23.7%) — NVFP4 routed experts running the
     decode-dequant tile kernel instead of CUTLASS W4A4 grouped GEMM (`llmp.moe.experts.cutlass`
     requires `kGlu` + shared expert + W4A4 path).
  2. `mul_mat_vec_f<float, float, 1, 32>` `grid=(2304, 1024, 1)` (143x): `352.5 ms` (17.2%) +
     `Transpose2dKernel` `grid=(72, 1, 1024)` (191x): `60.0 ms` (3.0%) — `block.mix` (`Mix()` in
     `block_residuals.cc`) lowering `b.MatMul(b.Cont(b.Transpose(u)), p)` as a 1-column GEMV over
     `n = 2..5` entries.
  3. `k_bin_bcast` (1,764x, `278.5 ms`, 14.0%) + `concat_cont` (536x, `141.6 ms`, 7.1%) +
     `scale_f32` (620x, `113.0 ms`, 5.7%) + `soft_max_f32` (`62.9 ms`) + `rms_norm_f32` (`62.5 ms`)
     + `unary_op_kernel` (`62.2 ms`): split across softcapped SwiGLU's 11 primitive launches per
     visit (~200 ms), explicit-scores attention (`bias + rows_mask`, `logits * scale`, `row_sinks`
     concat, ~250 ms), `WriteSlots` stream concats (~90 ms), and the 48 `route` fallbacks (~20 ms).
  4. `TileKernel<Mxfp8Split, 64>` (4x, w13): `47.9 ms` vs `TileKernel<Mxfp8Atoms, 64>` (4x, w2):
     `18.6 ms` (2.57x ratio).
- **C1 decode step at 1K context** (`44.08 ms` GPU span, `44.63 ms` kernel sum, `7,177` launches):
  1. `mul_mat_vec_f<bf16, float, 1, 256>` (497x): `15.63 ms` (35.0%) — dense BF16 projections + unembed.
  2. `TileKernel<Nvfp4Atoms, 16>` (88x): `13.15 ms` (29.5%) — NVFP4 experts.
  3. `k_bin_bcast` (1,589x): `2.24 ms` (5.0%) — softcapped SwiGLU, `route`, explicit attention, gates.
  4. `cpy_scalar` (48x): `1.73 ms` (3.9%) — `b.Cont(b.Transpose(values))` in `EmitBiasedSegmentAttention`
     (scales linearly with context depth; explains C1 dropping from 23.5 tok/s at 1K to 20.8 at 8K).
  5. `TileKernel<Mxfp8Split, 16>` (4x): `1.61 ms` (3.6%) + `Mxfp8Atoms` (4x): `0.78 ms` (1.7%).
  6. `mul_mat_vec_f<float, float, 1, 32>` (332x): `1.21 ms` + `rms_norm_f32` (`1.07 ms`) +
     `concat_cont` (`0.79 ms`) + `scale_f32` (`0.57 ms`) + `unary_op_kernel` (`0.51 ms`) +
     `k_argsort_f32_i32` (`0.40 ms`).

## 2. Optimizations landed (shared IR, components, and GGML CUDA kernels; D-107)

1. **Close all 52 primitive fallbacks (52 -> 0):**
   - Extended `llmp.moe.sigmoid_route` (`RouteKernel` in `src/kernels/ggml/mqa_fast.cu`,
     `RouteSigmoidTopK` / `CheckDsv4Route` in `llmp_ops.{h,cc}`, `AcceptsSelectedRoute` in
     `capabilities.cc`, `SelectedRoutePlane` / `MakeRoute` / `WrittenBytes` in `lower.cc`) to
     implement `ir::RouteKind::kSigmoidTopK` (optional bias, `normalize` with `0x1p-14F` clamp,
     positive finite `scale`, `1..65535` rows — covering both decode and prefill).
   - Registered `llmp.moe.weighted_reduce` (`Dsv4OrderedReduce` / `RunDsv4WeightedReduce`) as an
     `Op::kExpertReduce` capability for unscaled 3-source reductions (`AcceptsOrderedReduce`,
     `MakeReduce`), and narrowed `WrittenBytes` for `Op::kExpertReduce` to scaled 4-source nodes.
2. **Fused softcapped SwiGLU (`ir::GluKind::kSwiGluSoftcap` / `llmp.glu.softcap`):**
   - Added `GluKind::kSwiGluSoftcap` and `GluParams::up_limit` (`src/ir/op.h`, `infer.cc`,
     `kernels/reference/exec.cc`), emitted directly from `src/components/moe.cc` (eliminating
     `b.Cont(g)` / `b.Cont(u)` and 11 primitive launches per visit).
   - Implemented `SwiGluSoftcapKernel` (`src/kernels/ggml/llmp_ops.{h,cc,cu}`, `capabilities.cc`,
     `recipe_entries.inc`, `lower.cc`) supporting strided F32 views directly into packed F32.
3. **Fused block attention-residual mix (`ir::FusedKind::kBlockMix` / `llmp.block.mix`):**
   - Added `FusedKind::kBlockMix` with `BlockMixParams{.eps}` (`src/ir/op.h`, `op_traits.inc`,
     `infer.cc`, `decompose.cc` keeping the exact primitive decomposition for CPU/fallback),
     emitted by `Mix()` in `src/components/block_residuals.cc` (shared by `block.mix` and
     `gate.message`).
   - Implemented `BlockMixKernel` (`src/kernels/ggml/llmp_ops.{h,cc,cu}`): one 256-thread CTA per
     token row, `float4`-vectorized when `W % 4 == 0` and 16-byte aligned, computing RMS norms and
     query dot products in one read pass with a single warp+shared reduction and softmax over `N`,
     followed by one output pass (2 `__syncthreads()` total per launch).

## 3. Matched A/B speed results (`spark-b`, `--gpu` job `ink5-final-ab`)

Both `base` (`main` `c22edf1f`) and `opt` (INK-5) ran back to back in one exclusive `--gpu` job
after page-cache drop (`bench.py speed --depths 8192 --repeats 3 --warmup` and
`bench.py batch --cells 1,2,4`). Every cell improved; all batch cells passed `greedy_ok = True`.

| Metric | `main` (base) | INK-5 (opt) | Speedup | vLLM plain (INK-1) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill median tok/s (min–max) | 372.6 (372.4–373.3) | **474.2** (473.6–477.7) | **1.273x** | 2,832.4 |
| 1K prefill GPU step (`nsys` span) | 2,146.9 ms | **1,534.6 ms** | **1.399x** | — |
| 8K C1 decode median tok/s (min–max) | 20.8 (20.0–20.8) | **21.4** (20.8–21.5) | **1.029x** | — |
| 1K C1 decode tok/s (wall s) | 23.5 (7.683 s) | **24.1** (6.907 s) | **1.026x** (1.112x wall) | 35.9 |
| 1K C2 decode tok/s (wall s) | 30.2 (12.768 s) | **31.1** (11.300 s) | **1.030x** (1.130x wall) | 54.4 |
| 1K C4 decode tok/s (wall s) | 39.3 (21.632 s) | **41.0** (18.661 s) | **1.043x** (1.159x wall) | 45.9 |
| Plan `max_primitive_fallbacks` | 52 | **0** | **-52** | — |
| Decode GPU launches / token (`nsys`) | 7,177 | **5,609** | **-1,568 (-21.8%)** | — |

Component-level `nsys` wins (1,024-row prefill):
- `block.mix` `Mix()`: ~480 ms -> **`42.5 ms`** (`BlockMixKernel`, **~11.3x faster**); in C1 decode `BlockMixKernel` is `1.38 ms` across 192 calls.
- Softcapped SwiGLU: ~200 ms -> **`23.9 ms`** (`SwiGluSoftcapKernel`, **~8.4x faster**).

## 4. Quality and test verification (`spark-b`)

- `python3 tools/llmp_boundaries.py`: 923 files, 0 problems.
- `ink5-opt-func6` (`--gpu-functional`): `--debug-plans` verified `max_primitive_fallbacks: 0`,
  `warning: ""`, and selection of `llmp.block.mix`, `llmp.glu.softcap`, `llmp.moe.sigmoid_route`,
  and `llmp.moe.weighted_reduce`.
- `ink5-final-func` (`--gpu-functional`): `ComponentsTest`, `ComponentsCatalogGpuTest` (including
  `EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu`), and `InklingGoldenGpuTest` all passed
  (180/180 existing tests).
- `ink5-final-gate` (`--gpu-functional`): `IrTest` 65/65 passed (including new contract test
  `SwiGluSoftcapAndBlockMixHaveStrictContracts`), and INK-4b's logits gate against vLLM 8192:
  - **short (1,023 targets):** PPL `5.9468` vs `6.0766` (`-2.14%`, toward F32 truth, as INK-4b's
    `-2.49%`), mean `|dNLL|` `0.0998` (PASS <= 0.1199), max `|dNLL|` `2.136` (PASS <= 2.362), hard
    `9` (PASS <= 9), top-1 `0.9501` (PASS >= 0.9365), top-20 `0.9202` (PASS >= 0.9125).
  - **depth (9,215 targets):** **ALL 6/6 PASS** — PPL `7.4751` vs `7.4947` (`-0.26%`, limit 0.52%),
    mean `|dNLL|` `0.1085` (limit 0.1241), max `|dNLL|` `2.343` (limit 2.651), hard `78` (limit 113),
    top-1 `0.9430` (limit 0.9342), top-20 `0.9202` (limit 0.9121).

## 5. Remaining bottlenecks for the next Inkling slice (INK-6+)

From `ink5-final-ab`'s post-opt `nsys` breakdown (`1,534.6 ms` 1K prefill, `43.2 ms` C1 decode):
1. **NVFP4 MoE CUTLASS W4A4 grouped GEMM in prefill (`471.7 ms`, 33.5% of 1K prefill):**
   `TileKernel<Nvfp4Atoms, 64>` still runs on 88 expert GEMMs per prefill chunk. Supporting
   shared-less + softcapped-GLU `kMoeExperts` over `llmp.moe.experts.cutlass` (or W4A4 grouped
   GEMM for `kMatMulId`) is the single largest remaining prefill win (~350–400 ms / 1K chunk).
2. **Fused biased flash attention (`~250 ms` 1K prefill, `1.75–8+ ms` C1 decode):**
   `EmitBiasedSegmentAttention` accounts for `k_bin_bcast` (`~110 ms`), `scale_f32` (`42 ms`),
   `concat_cont` (`43 ms`), `soft_max_f32` (`64 ms`), `RelativeBiasKernel` (`33 ms`), and
   `cpy_scalar` (`1.75 ms` at 1K, scaling to `~8 ms` at 8K for `Cont(Transpose(values))`), and
   bounds `prefill_chunk` to 1,024 / 256. Fusing relative bias + row sinks into flash attention
   addresses both prefill and long-context decode.
3. **Dense BF16 projections in C1 decode (`15.69 ms`, 35.8%) + NVFP4 decode GEMV (`13.50 ms`, 30.8%):**
   Together `29.2 ms` of the `43.2 ms` C1 step; vLLM runs W4A4/FP8/BF16 with CUDA graphs and fused
   QKV/gate/rel projections (`wq_du`/`wk_dv`/`wv_dv`/`gate_attn`/`wr_du` are 5 separate BF16 GEMVs
   on the same input).
4. **Slot-write op for `WriteSlots` (`~90 ms` 1K prefill, `0.79 ms` C1 decode)** and **MXFP8 w13
   scale atoms (`47.1 ms` prefill / `1.58 ms` decode vs `18.1 ms` / `0.79 ms` for w2)**.
5. **DSpark drafter** (`mtp.safetensors`, vLLM C1 `117.6` tok/s).
