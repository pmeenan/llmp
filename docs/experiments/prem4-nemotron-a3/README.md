<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream A3: Nemotron-3-Nano & Cascade-3 Roofline & D-142 Qualification

## Changes Summary (capability-gated, zero `arch == 121` or SKU whitelists)

1. **FP8 routed `kRelu2` fusion & 16-row verify routing**
   - `src/kernels/decode/decode_fp8_moe.cu`, `implementations.cc`, `products.cc`, `selected_grouped.cc`: fused `kRelu2` into `Fp8GroupedVectorKernel` (decode) and `Fp8MmaGroupedPipeKernel` (W8A8 prefill).
   - Routed `a.rows == 0 && a.tile_rows == 16 && a.tile_form != 1U` in `LaunchFp8ScaledGrouped` (and the matching guard in `LaunchFp8ScaledGroupedGlu` for `kRelu2`) to `LaunchFp8GroupedVecPlain<4, 2>` instead of falling through to unspecialized `TileKernel<Fp8ScaledSplit, 16>` (`1,533 µs/layer` in `prem4-a3-c4graph`), cutting `nano-fp8` `w=4` speculative verify cost from `3.428` -> `2.026` (`-41%`). Note: in `RunGroupedGlu`, `a.tile_rows` is currently `16` only on `vector_rows` (1–8 rows), so the 9–16 row verify path applies to plain `RunGrouped`; `kRelu2` uses fused vector decode for 1–8 rows and W8A8 prefill for `> 16` rows.
2. **BF16 grouped prefill pipe (`cascade-bf16` & `nano-bf16`)**
   - `src/kernels/decode/decode_dense.cu`, `implementations.cc`, `selected_grouped.cc`: upgraded `Bf16GroupedPipeKernel` with flat `GroupedTileDesc` scheduling (`kGroupM=4` L2 expert-panel swizzling), 3-stage `cp.async` (`BM=64, kStages=3`), optional BF16 input/output (`x_bf16`/`y_bf16` for 64-row tiles with `K % 32 == 0` and `kBf16Mma`), and fused `kRelu2`, lifting `prefill_8k` from `0.786×` -> `1.215–1.219×`.
3. **NVFP4 padded `kScaleAtoms`, `Nvfp4GroupedPipeKernel`, `fp4_gemm_relu2`, and vector kernel optimization**
   - `src/import/expert_relayout.cc`, `route.cc`, `indexed_parts.cc`, `src/kernels/ggml/llmp_ops.cc`: allowed padded `kScaleAtoms` relayout for NVFP4 `rows % 64 == 0`, zero-padding trailing bands on completion; unlocked `llmp.moe.gemm.cutlass` W4A4 routed MoE on `nano-nvfp4`.
   - `src/kernels/decode/fp4_gemm.{h,cu}`, `launch.h`, `products.cc`, `selected_products.cc`, `implementations.cc`: added `Template::kFp4GemmRelu2` (`fp4_gemm_relu2`).
   - `src/kernels/decode/decode_nvfp4.cu`, `templates.cuh`: upgraded `Nvfp4GroupedPipeKernel` to 3-stage `cp.async` + `GroupedTileDesc`; guarded padded `Nvfp4StagedAtomsSafeKernel` outputs (`allow_padded = true`); narrowed multi-row plain products (`Cols == 2 || 4, Regions == 1`) from `outs=4` to `outs=2` (`Depth=2`); enabled `CoopX` SMEM activation staging for `Cols == 2` (`8 KiB`); hoisted `rscale` (`tensor_scale`) out of the inner K-loop across `Nvfp4StagedAtomsSafeKernel`, `Nvfp4SplitOutsSafeKernel`, `Nvfp4VectorSafeKernel`, and `Nvfp4VectorGluSafeKernel` (via `NvLoadUnscaled<D>`, keeping full `NvRowNeedsF64` / Pass 2 exact F64 safety and bit-exactness between staged and unstaged paths). On `NVIDIA GB10`, `Nvfp4StagedAtomsSafeKernel<4,4,2,1,2,true,true>` register usage dropped `REG: 102` -> `REG: 64` (`Cols=2`: `REG: 63`), doubling SM occupancy.

## D-142 Interleaved ABBA Results (`spark`, `prem4-a3-abba-final`, `n=3` swap, `--equiv-bound 0.01`)

Comparator: `vLLM 0.35.0rc1` (`llmp-vllm-reference:20261207`), `context=16384`, `slots=4`, `kv_encoding=f16`, `prompt=1024`, `gen=128`, `repeats=1`.

| Model | `prefill_8k` | `decode_8k` | `c1_decode` | `c2_decode` | `c4_decode` | `c1/c2/c4_wall_tok_s` | Greedy | Cache Viol. | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| **`cascade-bf16`** | **1.2150×** (`faster`, `[1.1789, 1.2522]`) | **1.8662×** (`faster`, `[1.3140, 2.6505]`) | **1.8293×** (`faster`, `[1.0547, 3.1727]`) | **1.1856×** (`faster`, `[1.1101, 1.2663]`) | **1.0689×** (`faster`, `[1.0109, 1.1301]`) | **1.6180×** `[1.0331, 2.5341]` / **1.1109×** `[1.0484, 1.1770]` / **1.0516×** `[1.0015, 1.1042]` (`faster`) | `true` | `0` | **`QUALIFIED`** |
| `nano-bf16` | **1.2188×** (`faster`) | **1.4831×** (`faster`) | **2.6980×** (`faster`) | **1.1966×** (`faster`) | 1.1326× (`unresolved`, `[0.9163, 1.4000]`) | **2.2165× / 1.1200×** / 1.1200× (`unresolved`) | `true` | `0` | `NOT_QUALIFIED` |
| `nano-fp8` | **1.1756×** (`faster`) | **1.0918×** (`faster`) | **1.8179×** (`faster`) | **1.1662×** (`faster`) | 1.0235× (`unresolved`, `[0.9211, 1.1373]`) | **1.6371× / 1.1070×** / 1.0095× (`unresolved`) | `true` | `0` | `NOT_QUALIFIED` |
| `nano-nvfp4` | **1.1757×** (`faster`) | **1.1304×** (`faster`) | **1.3282×** (`faster`) | 1.0506× (`unresolved`, `[0.8913, 1.2383]`) | 0.9739× (`unresolved`, `[0.9180, 1.0332]`) | **1.2636×** / 1.0086× / 0.9582× | `false` (`c2`) | `0` | `NOT_QUALIFIED` |

### Open Notes for Qualification Follow-Up
- **`cascade-bf16`**: registered in `src/runtime/approvals.cc` as `nemotron-labs-cascade-3-30b-a3b` with `PerformanceStatus::kQualified` (`8/8` cells `faster`, `greedy_ok=true`, `cache_n_violations=0`).
- **`nano-bf16`** and **`nano-fp8`**: every cell exceeds `1.000×` on mean (`nano-bf16` min `1.1200×`, `nano-fp8` min `1.0095×`) with `greedy_ok=true`, `cache_n_violations=0`, but `n=3` CI crossed `0.990×` on `c4_decode` (`spread 0.1872` / `0.0855` from block-to-block history-spec variance). Neither is marked `kQualified` until a tighter run clears the D-142 bound.
- **`nano-nvfp4`**: `prefill_8k` jumped `0.9220×` -> **`1.1757×`**, `c1_decode` **`1.3282×`**, `c2_decode` `0.9969×` -> **`1.0506×`**, and `c4_decode` `0.9654×` -> **`0.9739×`** (`plain_wave_ms[3] = 24.57–24.63 ms`, `162.6 tok/s` plain vs vLLM `162.29 tok/s`). Two warm reused-server arms (`b2_llmp_1`, `b3_llmp_1`) hit `c4 = 163.19 / 162.40 tok/s` (`c2` `greedy_ok=true`), while the 4 fresh-server arms hit `c4 = 155.36–156.22 tok/s` and parted deterministically on `c2` (`request 0 parts_at=11, solo_margin=0.504854` vs `0.5` near-tie; `request 1 parts_at=6, solo_margin=0.033541`, `near_tie=true`). Left out of `approvals.cc` until both `c4` and `c2` greedy clear cleanly.

## D-151 Quality Gates vs Independent HF BF16 Truth (`near_tie = 0.5`)

| Model / Arm | Phase (`targets`) | PPL | HF Truth PPL | Rel PPL | `mean\|ΔNLL\|` | Top-1 | Hard | Near |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cascade-bf16` (A3) | `short` (`1,023`) | `12.3501` | `12.2114` | `+1.136%` | `0.11310` | `0.9306` | `13` | `58` |
| `cascade-bf16` (A3) | `depth` (`9,215`) | `16.0028` | `16.0209` | `-0.113%` | `0.11665` | `0.9330` | `78` | `539` |
| `cascade-bf16` (`vLLM b1024`) | `depth` (`9,215`) | `16.0667` | `16.0209` | `+0.286%` | `0.12383` | `0.9290` | `92` | `562` |
| `nano-bf16` (A2) | `short` (`1,023`) | `16.0259` | `16.0018` | `+0.150%` | `0.08423` | `0.9482` | `1` | `52` |
| `nano-bf16` (A2) | `depth` (`9,215`) | `20.0723` | `20.1079` | `-0.177%` | `0.07188` | `0.9564` | `0` | `402` |
| `nano-bf16` (`vLLM b1024`) | `depth` (`9,215`) | `20.0695` | `20.1079` | `-0.191%` | `0.08034` | `0.9568` | `5` | `393` |
| `nano-fp8` (A2 v3) | `short` (`1,023`) | `16.3566` | `16.0465` | `+1.932%` | `0.12443` | `0.9316` | `6` | `64` |
| `nano-fp8` (A2 v3) | `depth` (`9,215`) | `20.2557` | `20.1667` | `+0.441%` | `0.10658` | `0.9360` | `15` | `575` |
| `nano-fp8` (`vLLM b1024`) | `depth` (`9,215`) | `20.1635` | `20.1667` | `-0.016%` | `0.13755` | `0.9216` | `26` | `696` |
| `nano-nvfp4` (A3 W4A4 routed) | `short` (`1,023`) | `16.1983` | `15.8800` | `+2.004%` | `0.21670` | `0.8710` | `24` | `108` |
| `nano-nvfp4` (A3 W4A4 routed) | `depth` (`9,215`) | `20.3745` | `20.1294` | `+1.218%` | `0.19585` | `0.8899` | `102` | `913` |
| `nano-nvfp4` (`vLLM b1024`) | `depth` (`9,215`) | `20.2725` | `20.1294` | `+0.711%` | `0.20439` | `0.8835` | `118` | `956` |

## Verification Run on `spark`
- Static checks: `clang-format-21 --dry-run --Werror`, `python3 tools/llmp_boundaries.py` (`1211 files, 0 problem(s)`), `python3 tools/llmp_headers.py`.
- CPU unit tests (`--shared`): `import_route_test` (`28/28`), `import_expert_relayout_test` (`22/22`), `approvals_test` (`7/7`), `planner_test` (`236/236`), `ComponentAdmission` (`49/49` via SDK CTest 4.4).
- GPU tests (`--gpu-functional`): `decode_selected_products_test` (`38/38`, `1` skipped), `decode_selected_grouped_test` (`15/15`), `fp4_gemm_gpu_test` (`14/14`), `fp8_moe_gpu_test` (`14/14`), full `decode_gpu_test` (`151/151`, `2` skipped, incl. `DeclarationsBindAndSelect`, `VectorRelu2MatchesSeparateBitExact`, `Bf16GroupedPipeMatchesReferenceAndEdgeCases`, `Bf16GroupedPipeTileDescRelu2AndBf16Io`, `StagedScaleAtomsWithPaddedFinalBand`).
- Skipped tests read (RE-053):
  - `DecodeSelectedProducts.Nvfp4SelectedDequantGemmScratchMatchesFusedPipe` (requires `kBf16Mma && !kHwFp4`; GB10 has `kHwFp4`).
  - `DecodeGpuTest.Nvfp4DequantGemmAndGluMatchReference` (requires `kBf16Mma` without `kHwFp4`; GB10 has `kHwFp4`).
  - `DecodeGpuTest.Fp8W8A8AdaCrossoverMatchesAcrossInputStorage` (requires `kHwFp8` without `kTma`; GB10 has `kTma`).
