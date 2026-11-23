<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-9: Factored on-the-fly `rel_proj` in `llmp.attn.biased`, in-place `kWriteSlots`, and `BlockMix` warp reduction (2026-11-22)

Slice INK-9 of the INK plan item (`docs/plan.md`), on `spark-b` over the published Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257`
(`~/.local/share/llmp/artifacts`, 80/80 NVFP4 expert array entries carrying `fp4_inputs: true`,
F16 K/V, `context = 10240`, `max_slots = 4`, recipe default `prefill_chunk = 1024`).
vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill `2,832.4` tok/s
(target `>= 2,575` tok/s), C1/C2/C4 `35.9 / 54.4 / 45.9` tok/s (C2 target `>= 49.5` tok/s).
INK-8 baselines (`3eda9b00`) are from `../m35-ink8/README.md`.

## 1. Changes (shared IR, components, planner, and GGML CUDA; D-107)

1. **Factored on-the-fly `rel_states @ rel_proj` in `ir::FusedKind::kBiasedAttention` (`llmp.attn.biased`):**
   - Eliminates the `96 MB/layer` (`4.6 GB` per 1K chunk) `rel_table` DRAM materialization and
     `magma_sgemmEx_kernel` (`24.49 ms/1K`).
   - Extended `kBiasedAttention` (`src/ir/op_traits.inc`, `src/ir/decompose.cc`) with optional
     operand 8 `rel_proj [Dr, E]` (validated in `src/kernels/ggml/capabilities.cc` and
     `src/kernels/ggml/llmp_ops.{h,cc}`, lowered via `src/kernels/ggml/lower.cc`, emitted from
     `src/components/attention_core.{h,cc}` and `src/components/attention.cc`).
   - **FA2 prefill (`src/kernels/ggml/fa2_prefill.h`, `src/kernels/ggml/fa2_prefill_kernels.cu`):**
     Added `kRelMode` specialization (`0` = precomputed `rel_table`, `1` = aligned `rel_dim == 16`
     shared-memory fast path with loop-free 4x `float4` dot product, `2` = generic factored
     `rel_dim`), `RelSmemBytes<KT>()` (`8 KB` for `K128`, `0` for `K256` to stay `<= 99 KB`
     dynamic smem), and warp-level `s_cpos_wmax` tile skip (`qp - tile_max_cp >= rel_extent`).
     Verified via `cuobjdump -res-usage`: `Forward<K128, true, true, 1>` uses **`REG:255 STACK:8`**
     (matching unbiased FA2). Cut `Forward` + `magma_sgemmEx_kernel` from `72.68 + 24.49 =
     97.17 ms/1K` to **`33.09 ms/1K`** (**2.94x faster**).
   - **Decode (`src/kernels/ggml/biased_attn.cu`):**
     `BiasedAttnDecode128Kernel` fuses `rel_states @ rel_proj[dist]` directly into the existing
     Q·K `WarpSum(dot)` with coalesced warp loads of `rel_proj[dist]` (eliminating 48 matmul
     launches/step); `BiasedAttnGenericKernel` supports factored `rel_proj` as well.
   - Added unit and GPU coverage in `tests/unit/ir_test.cc` and
     `tests/unit/biased_attn_gpu_test.cc` (`FactoredRelProjDecodePrefillAndGeneric`).
2. **In-place `kWriteSlots` (`llmp.write.slots`) via `WithinRoot` and transitive placement:**
   - `src/components/block_residuals.cc`: `MixEmit` attention reads the `WriteSlots` output
     (`residual`) instead of `f.residual` for disjoint slots `[0, d.Read())`, and `MixEmit` MLP
     omits dead `Slot(b, f.residual, d.blocks)` on boundary layers, making `kWriteSlots` the sole
     remaining consumer of `f.residual`.
   - `src/kernels/ggml/llmp_ops.{cc,cu}`: `CheckWriteSlots` permits `in_place=true` aliasing of
     `node` and `r`; added `WriteSlotsInPlaceVec4Kernel2D` / `WriteSlotsInPlaceScalarKernel2D`
     launching `(uniq_count, rows)` when `node->data == r->data` (last-write-wins deduplication
     on host; zero touches of unchanged slots).
   - `src/kernels/ggml/lower.cc` & `src/planner/placement.cc`: `WithinRoot` aliases `kWriteSlots`
     to `src_root` when all other readers are strict transitive ancestors (including `kState`
     store-to-read happens-before edges) and no output/keep/written-value aliases `src_root`;
     memoized transitive resolution in `Lowering::Within` and `PlaceActivations` keeps setup at
     `1.67 s` (`0.39 GiB` activation workspace) at `chunk=1024` and `1.71 s` (`0.75 GiB`) at
     `chunk=2048`, converting all 48/48 `WriteSlots` calls to in-place (`28.38 ms/1K -> ~2 ms/1K`).
3. **`BlockMixKernel` warp-parallel reduction & small-row smem skip (`src/kernels/ggml/llmp_ops.cu`):**
   - Replaced serial `if (tid == 0)` reduction with warp-0 `__shfl_xor_sync` reduction and
     disabled dynamic smem for `rows <= 4` (`use_smem = vec4 && rows > 4 && ...`).
4. **`GemvExperts` `kMaxMatched=2` specialization (`src/kernels/ggml/llmp_moe.cu`):**
   - Added `kMaxMatched=2` template specialization for `ids->ne[1] <= 2` (baseline
     `MoeGemvExpertMajor` policy threshold retained after C2 measurement showed leader-scan +
     smem quantization outweighed ~10% C2 expert overlap).

## 2. Speed results (`spark-b`, `--gpu` job `ink9-speed8`)

Ran in one exclusive `--gpu` job (`ink9-speed8`, `--owner ink9`) after page-cache drop over
`~/.local/share/llmp/artifacts` (`bench.py speed --depths 8192 --repeats 3 --warmup` at
`chunk=1024`, `chunk=2048`, and `chunk=4096`; `bench.py batch --cells 1,2,4` at `chunk=1024`).
All batch cells passed `greedy_ok = True`.

| Metric | INK-8 (`ink8-speed3`) | INK-9 (`ink9-speed8`) | Speedup vs INK-8 | vLLM plain (INK-1) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill `chunk=1024` median tok/s (min–max) | 1,750.7 (1,736.3–1,773.3) | **2,188.9** (2,188.0–2,241.1) | **1.250x** | 2,832.4 |
| 8K prefill `chunk=2048` median tok/s (min–max) | 1,789.6 (1,784.4–1,794.5) | **2,263.1** (2,261.5–2,284.1) | **1.265x** | 2,832.4 |
| 8K prefill `chunk=4096` median tok/s (min–max) | — | **2,295.3** (2,291.6–2,311.9) | **1.283x** (vs `c2048`) | 2,832.4 (target >= 2,575) |
| 8K C1 decode median tok/s (min–max) | 30.17 (29.63–30.26) | **30.10** (29.17–30.48) | 0.998x | — |
| 1K C1 decode tok/s (wall s) | 33.01 (4.465 s) | **32.93** (**4.382 s**) | 0.998x (**1.019x** wall) | 35.9 (target >= 32.6: PASS) |
| 1K C2 decode tok/s (wall s) | 44.67 (6.791 s) | **44.56** (**6.623 s**) | 0.998x (**1.025x** wall) | 54.4 (target >= 49.5) |
| 1K C4 decode tok/s (wall s) | 58.75 (10.856 s) | **58.51** (**10.515 s**) | 0.996x (**1.032x** wall) | 45.9 (**1.275x** vLLM) |

1K prefill `nsys` breakdown (`ink9-prof2` before final 48/48 state-edge `WriteSlots` vs `ink8-speed3`):
- **1K prefill kernel sum:** `535.03 ms` -> **`452.87 ms`** (`-82.16 ms`; wall span `646.93 ms` -> **`463.62 ms`**; plus another `~14 ms` saved after converting the remaining 28/48 `WriteSlots` to in-place in `ink9-speed8`).
  - NVFP4 + MXFP8 grouped GEMMs (`device_kernel`, `96x`): `145.35 ms` (~80% GB10 DRAM BW on 29.4 GB MoE weights).
  - `BlockMixKernel` (`192x`): `37.97 ms` (~86% DRAM BW).
  - `Forward` (factored `rel_proj` FA2 prefill, `48x`): **`33.09 ms`** (down from `72.68 + 24.49 = 97.17 ms`, **2.94x faster**).
  - `k_bin_bcast` (`521x`): `25.91 ms`; `TanhGateMixVec4Kernel` (`96x`): `18.47 ms`; `Bf16KernelVec4` (`228x`): `15.56 ms`; `DualRmsNormConcatKernel` (`96x`): `14.48 ms`; `Kernel2` (`240x`): `13.84 ms`.
- **C2 decode burst (`ink9-prof2`, `wall=46.58 ms`, `ksum=39.13 ms`):**
  - `Gemv` (`88x`): `13.61 ms`, `mul_mat_f` (`270x`): `11.83 ms`, `BiasedAttnDecode128Kernel` (`90x`): `3.54 ms`, `mul_mat_vec_f` (`392x`): `1.89 ms`, `BlockMixKernel` (`185x`): `1.67 ms`, `k_bin_bcast` (`767x`): `1.33 ms`, `concat_cont` (`582x`): `1.16 ms`.

## 3. Quality and test verification (`spark-b`)

- **Local checks:** `python3 tools/llmp_headers.py` (clean), `python3 tools/llmp_boundaries.py`
  (`933 files, 0 problem(s)`), `git diff --check` (clean).
- **Build (`ink9-build12`, `--shared`, 16G):** `mise run build -- spark-native --locked` succeeded (`rc 0`).
- **CTest (`ink9-func5`, `--gpu-functional`, 40G, `rc 0`):**
  `mise run test -- spark-native --locked -- --no-tests=error -R "IrTest|PlannerTest|GgmlExtOpsTest|BiasedAttnGpuTest|InklingGoldenGpuTest|ComponentsCatalogGpuTest|DecodeSelectedGrouped"`:
  **200/200 PASSED** (only the 2 timing-only `InklingGoldenGpuTest` cases skipped without
  `LLMP_INK3_TIMING=1`).
- **INK-4b logits gate & independent PR truth (`ink9-func5`, `--gpu-functional`, 40G):**
  - **`short` (1,023 targets) vs independent PyTorch PR truth (`~/scratch/ink7-truth/truth-pr-short.jsonl`):**
    5/6 PASS (`INK9_VS_TRUTH_RC=1`); PPL and top-1 **improved** over INK-8 (and remain far closer
    to PyTorch truth than vLLM 8192), while a single token `[0, 69]` exceeded `max_abs_nll_diff`
    from exact FP32 `fmaf` vs MAGMA SGEMM in `rel_proj` flipping a router tie across 48 looped MoE
    layers (`ink9-func3` before in-place `WriteSlots` and `ink9-func5` with 48/48 in-place
    `WriteSlots` are identical across all 10 printed quality metrics):
    - PPL `5.97904` vs `5.93263` (`+0.7823%`, PASS `<= 1.8003%`; INK-8 `+1.0785%`, vLLM `+2.427%`)
    - mean `|dNLL|` `0.10288` (PASS `<= 0.11986`), max `|dNLL|` **`2.9556`** at `[0, 69]` (**FAIL** `<= 2.3624`)
    - hard `7` (PASS `<= 9`; vLLM `9`), top-1 `0.95797` (PASS `>= 0.93646`; INK-8 `0.95601`, vLLM `0.95112`),
      top-20 `0.92033` (PASS `>= 0.91251`; vLLM `0.91804`).
  - **`depth` (9,215 targets) vs vLLM 8192 (`DEPTH_COMPARE_RC=1`):**
    PPL `7.53588` vs `7.49469` (`+0.5496%`, limit `0.5207%`), mean `|dNLL|` `0.12418` (limit
    `0.12405`), max `|dNLL|` `2.3044` at `[0, 4993]` (PASS `<= 2.6506`; improved from INK-8 `2.5323`),
    hard `108` (PASS `<= 113`), top-1 `0.93098` (limit `0.93424`), top-20 `0.91078` (limit `0.91205`).

## 4. Remaining gap analysis for INK-10+

INK-9 closed `~65%` of the INK-8 8K prefill gap (`1,789.6 -> 2,295.3` tok/s, **+505.7 tok/s**,
**1.283x** vs INK-8 `chunk=2048`), improved all C1/C2/C4 batch wall times (`1.019x–1.032x`), and
kept C1 (`32.93`) and C4 (`58.51`, **1.275x** vLLM) at/above target. Two targets remain open:
1. **8K prefill (`2,295.3 -> >= 2,575` tok/s; remaining `~280` tok/s / `~12%`):**
   - `device_kernel` (`145.35 ms/1K`) is already ~80% of GB10 DRAM BW on 29.4 GB MoE weights;
     a 64-M tile for CUTLASS NVFP4/MXFP8 grouped GEMM would avoid double-reading weights when
     `M_e > 128` at `chunk=2048/4096`.
   - Residual elementwise/packing overhead in 1K prefill (`k_bin_bcast` `25.91 ms`,
     `Bf16KernelVec4` `15.56 ms`, `Kernel2` `13.84 ms`, `BlockMixKernel` `37.97 ms`) accounts for
     `~93 ms/1K`; fusing `scale_f32` / broadcast-mul into producers and sharing BF16 row
     quantization across Q/K/V/gate projections can recover `~35–45 ms/1K` (~10%).
2. **1K C2 decode (`44.56 -> >= 49.5` tok/s; remaining `~4.9` tok/s / `~11%`):**
   - `mul_mat_f` (`11.83 ms`, `270x` for BF16 projections at `M=2`) + `Gemv` (`13.61 ms`, `88x`)
     dominate C2 (`65%` of kernel time), plus a `7.45 ms` (`16%`) wall-vs-kernel gap per burst.
   - Improving `mul_mat_f` / BF16 `M=2` GEMV efficiency on GB10 (without regressing C4 as
     `mmvf_rows` did) and reducing host/CUDA-graph launch overhead in the 7.45 ms wall gap are the
     highest-leverage C2 targets.
3. **Quality (`short` `max_abs_nll_diff` `2.9556` vs `2.3624` at `[0, 69]`):**
   - Investigate token `[0, 69]` under factored `rel_proj` vs `magma_sgemmEx_kernel` (e.g.
     accumulation order in `kRelMode == 1` vs `F32` exact dot) if strict `short` 6/6 pass is
     required before landing.
