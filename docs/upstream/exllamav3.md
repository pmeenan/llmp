<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ExLlamaV3

- **Repository:** [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3),
  MIT.
- **Llmpalooza's pin:** release v1.7.5, `030a1bd4e710207af7d1020d59dfc69eece2b337`
  (2026-12-21; [sources.lock.json](../../third_party/sources.lock.json); before
  it, v1.7.0 `56e5298751`, v1.6.6 `bd1f519172`, and `6b84a21b`).
  Llmpalooza compiles only the kernels its native EXL3 linear launches, from its
  own launchers (`src/kernels/exl3/`, D-053, D-080), and links that same audited kept set into the production backend, tests
  and benchmarks (`use: product`, R6). Its changes are in
  [third_party/patches/exllamav3/](../../third_party/patches/exllamav3/),
  all 37 patches rebased onto v1.7.5 (expanding `kLockBytes` from 8,397,072 to
  12,591,376 bytes for upstream's doubled `EXL3_SLOT_ROWS` (8->16) and
  `EXL3_SLOT_FLOATS` (1M->2M), renumbering
  upstream `MOE_ACT_CLAMPED_RELU2_NOGATE` to `7` beside llmpalooza's
  `MOE_ACT_SILU_CLAMP = 6`, and dropping C++20-invalid `register` qualifiers in
  `reconstruct.cu`). Earlier, v1.7.0 kept the same 119-file kept set (105
  unchanged, 14 modified) and added `DqLaneMeta` / K=5..8 dequantization
  optimizations (`exl3_dq.cuh`, `exl3_gemm_inner.cuh`, `exl3_moe_coop_kernel.cuh`,
  `reconstruct.cu`), slot-based parallel split-K reduction (`EXL3_SLOT_ARGS`,
  `EXL3_SLOT_OFFSET`/`EXL3_SLOT_FLOATS` in `exl3_devctx.cuh`, expanding
  `kLockBytes` from 4,202,760 to 8,397,072 bytes), softcapped SwiGLU
  (`ACT_SOFTCAP`/`MOE_ACT_SOFTCAP` + `act_limit2`), and host-ordered MoE ticket
  dispatch (`order`/`num_order`). Earlier, v1.6.6 added two kept headers, `arch.cuh`
  and `ptx_portable.cuh`, and grew the GEMM shape table from four to
  seven shapes (32-, 48- and 64-row tiles, upstream `3bbc777`); patch
  `0008-llmp-seven-shapes.patch` updates llmpalooza's build comments for them.
  U7d patch `0004-llmp-low-bit-instances.patch` extends the build tables to
  upstream MCG K2/K3 GEMM, multi-GEMM, GEMV and reconstruction instances;
  it changes no upstream kernel body. The four added rate headers/units
  use the existing audited headers and root MIT license at the same pin.
  Patch `0005-llmp-3inst-instances.patch` adds explicit codebook lookup and
  the three unchanged K2/K3/K4 cb0 units, under the same MIT license;
  3inst GEMV remains K4-only, matching upstream. No kernel body changes.
  Patch `0006-llmp-mul1-instances.patch` adds the unchanged upstream mul1
  integer K1..8 units, reconstruction instances and K2/K3/K4 GEMV. K1/K7
  add their small extern headers; all other includes were already retained.
  The pin and MIT/core terms are unchanged ([source closure](../experiments/m35-exl3-mul1/README.md)).
  Patch `0007-llmp-all-integer-instances.patch` completes integer rate coverage
  across all three codebooks (`3inst`, `MCG`, and `mul1` at K1..8), adding the
  remaining 7 unchanged upstream compilation units (`exl3_comp_unit_{1,5,6,7,8}_cb0.cu`
  and `exl3_comp_unit_{1,7}_cb1.cu`) and instantiating all 24 variants for GEMM,
  multi-GEMM, and reconstruction in `llmp_exl3_kernels.cu` (384 total instances).
  The pin and MIT/core terms are unchanged ([source closure](../experiments/m35-exl3-integer-complete/README.md)).
  Patch `0009-llmp-moe-coop.patch` (slice D2f-2) compiles upstream's fused
  decode MoE (`quant/exl3_moe_coop_kernel.cuh` through its unchanged
  instance units `comp_units/exl3_moe_coop_inst_{k1..k8,h1..h3}.cu`) and
  adds `llmp/llmp_exl3_moe.cu`, a port of `exl3_moe_coop_launch` without
  ATen, getenv or the device context. It removes the ATen declarations from
  `exl3_moe_coop.cuh` and the c10 check from `bits_k.cuh`, and makes
  `MoeCoopParams`'s routing int32 ids and fp32 weights (two field types and
  one line of `slot_info`). A candidate upstream option: accept int32/fp32
  routing beside int64/half, so engines whose routers emit those need no
  conversion.
  Patch `0010-llmp-moe-prefill.patch` (slice D2f-2b) instantiates upstream's
  unchanged `reconstruct_had_batch_kernel` (`quant/reconstruct.cu`) at every
  compiled rate in `llmp/llmp_exl3_kernels.cu` for the grouped MoE prefill
  (llmpalooza's own routing and CUTLASS grouped GEMM around it,
  `src/kernels/exl3/grouped_moe.cu`). Nothing to send upstream.
  Patch `0011-llmp-moe-fused.patch` (slice F8b) compiles upstream's fused
  prefill MoE (`quant/exl3_moe_kernel.cuh`, `exl3_moe_common.cuh` and the 47
  unchanged `comp_units/exl3_moe_inst_*.cu`) behind `llmp/llmp_exl3_moe_fused.cu`,
  a port of the launch of `exl3_moe` and its deterministic gather
  (`quant/exl3_moe.cu`, not compiled). One change to upstream's kernel: an
  expert with more rows than the temp buffers hold runs in windows of
  `max_tokens_per_expert` rows (a group barrier between windows) instead of
  being skipped for upstream's reconstruct tiers, which llmpalooza runs as a
  separate product. Llmpalooza's change for its own dispatch, not a bug
  report; a candidate upstream suggestion only if useful.
  Patch `0012-llmp-moe-heavy.patch` (slice D2f-2e) changes llmpalooza's own
  files only: `llmp_reconstruct_live_kernel` (a port of upstream's
  `reconstruct_batch_kernel` behind a device-side matrix count; its file,
  `llmp_exl3_kernels.cu`, created by patch 0002 as Apache-2.0, is now tagged
  `MIT AND Apache-2.0` with Turboderp's copyright line, as 0009 and 0011 tag
  their ports) and a `count_max` that clamps the fused
  launch's row tiers, so llmpalooza's heavy-expert tier
  (`src/kernels/exl3/heavy_moe.cu`) takes the experts above it, as upstream's
  `block_sparse_mlp.py` hands experts above `fused_rows` to
  `moe_batch_recon.py`. Nothing to send upstream.
  Patch `0013-llmp-moe-oai-bias-pad.patch` extends upstream's fused decode
  (`exl3_moe_coop`) and fused prefill (`exl3_moe`) MoE kernels with clamped
  OpenAI SwiGLU (`MOE_ACT_SILU_OAI = 3` + `act_limit`), optional per-expert
  `F16`/`F32` biases (`gate_bias`, `up_bias`, `down_bias`, `bias_is_f32`)
  bounded to logical hidden/intermediate dimensions, and 128-padded trellis
  widths (`H <= Hi`, `I_logical <= I`, `H_out <= Ho`) needed by `gpt-oss` EXL3
  MoE models; unpadded, unbiased calls retain the original fast paths. Candidate
  upstream extension for EXL3 `gpt-oss` MoE support.
  Patch `0014-llmp-decode-l2-stream-and-barrier.patch` adds a caller-hoisted
  `cp.async.cg.shared.global.L2::cache_hint` helper (`cp_async_policy`) in
  `ptx.cuh`, hoists `createpolicy.fractional.L2::evict_first.b64` once before
  the main loop of `exl3_gemm_kernel_inner` for 16-row decode tiles
  (`TILEBLOCKS_M == 1`) so single-use quantized weight `B` loads do not evict
  activations and KV cache from L2, and skips the redundant `group_barrier` /
  `EXL3_GRID_SYNC()` in `exl3_mgemm_kernel` when `had_src_list != nullptr`,
  where the sliced input Hadamard already synced the grid. (The trailing
  `EXL3_GRID_SYNC()` removal in `exl3_gemm_kernel` when `size_m_ <= 0` was
  adopted upstream in v1.7.0 and dropped from `0014`.) Candidate upstream
  improvement (small, self-contained, generic across all EXL3 models).
  Patch `0015-llmp-moe-coop-gb10-wide-l2-barrier.patch` extends `PickWide` in
  `llmp/llmp_exl3_moe.cu` on Blackwell to select the wide 128-column tile
  (`WIDE=1`, `GPC=1`, `WKK=4`) whenever the wide grid already fills at least
  one full wave of the device's SMs (`base_wide >= sms && kslices >= 32`,
  preventing 48-SM GB10 from staying on 32-column narrow tiles with 4x block
  count, 4x atomic barriers and 8–12 k-slices/warp), hoists
  `createpolicy.fractional.L2::evict_first.b64` once per `gemv_tile` in
  `quant/exl3_moe_coop_kernel.cuh` to load single-use expert weights via
  `ld.global.cs.L2::cache_hint.b32` on `sm_80+`, and removes redundant
  `__syncthreads()` barriers at the end of `gemv_tile`, before `arrive_last`
  in `exl3_moe_coop_b_kernel` (computing `token_active_slots` directly on
  thread 0), and on the final `(r, j)` epilogue iteration of
  `exl3_moe_coop_{a,b}_kernel`. Candidate upstream improvement (small,
  self-contained, generic across all EXL3 MoE models).
  Patch `0016-llmp-m37-exl3-moe-prefill-decode.patch` adds M3.7 W1/W2 MoE
  prefill/decode tuning and PDL (`cudaTriggerProgrammaticLaunchCompletion` on
  `sm_90+`).
  Patch `0017-llmp-m37-exl3-wave5.patch` adds Wave 5 2-CTA/SM 1-barrier MoE
  prefill (`FSTAGE_1BAR`), fused gate+up cooperative decode (`fused_gu`), and
  HALF wide GEMV support (rebased onto v1.7.0's `DqLaneMeta` and `act_limit2`).
  Patch `0018-llmp-m37-exl3-dense-2cta.patch` adds Wave 9 dense 2-CTA/SM
  prefill Shapes 8 (`32x16x128`) and 9 (`64x16x128`, replacing v1.7.0's
  `32x32x256` and `128x16x128` at indices 8 and 9 to preserve `src/kernels/exl3/`
  tables), parallel M-slabs for `TILESIZE_M > 16`, and
  `llmp_exl3::GemmShapeSharedMemory()`, while preserving v1.7.0's
  `EXL3_SLOT_ARGS` decode reduction for `TILESIZE_M == 16`.
  Patch `0027-llmp-exl3-w4-roofline.patch` adds Wave 4A 2.5-bpw cooperative MoE
  roofline optimizations (`quant/exl3_moe_coop_kernel.cuh`, `quant/exl3_moe_coop.cuh`,
  `llmp/llmp_exl3_kernels.h`, `llmp/llmp_exl3_moe.cu`): fuses `PrepareMoeCoopKernel`
  routing, table population, counter zeroing, and F32->F16 conversion into
  `exl3_moe_coop_rot_kernel` (skipping redundant `ctr_a` zeroing in `b_kernel` when
  pre-zeroed and synchronizing writes cleanly before PDL completion), reduces
  2.5-bpw `VEC2_LOAD` warp shuffles from 4 to 2 (`dq8_regs_half`), adds a branch-free
  pointer-stepping hot loop (`while (rem >= 2 * K_PF)`) with `__ldg` activation loads
  and PTX predicated weight loads for `!TO_SMEM` at `STACK: 0`, and selects unfused
  `exl3_moe_coop_a_kernel` for 2.5-bpw across all token counts. Candidate upstream
  decode MoE optimization (self-contained in `gemv_tile`, `exl3_moe_coop_rot_kernel`,
  and launch selection).
  Patch `0028-llmp-exl3-w5a-roofline.patch` adds Wave 5A roofline and memory-footprint
  optimizations (`llmp/llmp_exl3_kernels.cu`, `quant/exl3_moe_coop_kernel.cuh`,
  `llmp/llmp_exl3_moe.cu`, `llmp/llmp_exl3_moe_fused.cu`): queries
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`EnsureGemv128PdlCarveout` /
  `Gemv128PdlMaxBlocksPerSm`, including `m_mode = 0` in `Gemv128PdlPrepare`) so
  `PickGemv128Ksplit` scales `wave_slots = per_sm * sms` (reaching `3 * sms` where
  register pressure admits it) and unlocks single-wave `ks <= 12` saturation;
  fixes `gemv_tile` `WIDE && VEC2_LOAD` folding for `K_PF >= FOLD`, removes the
  redundant `p.x` global conversion write in `exl3_moe_coop_rot_kernel` (and skips
  `rotate_chunk` when `!p.a_global`), widens `exl3_moe_coop_{a,b}_kernel` `K_PF`
  to `8` for `CTA_WK == 8` at `bsz >= 2` (`base > 6 * sms`) while preserving
  6-CTA/SM single-wave `CTA_WK == 4` for `bsz = 1`, and batches `d_out`/`d_svh`
  preloads in `exl3_moe_coop_b_kernel`, checks `x_f32` unconditionally in
  `MoeCoopLaunch`, caches GEMV carveout/occupancy/PDL device state with
  acquire/release atomics on success only, and makes legacy `state_g`/`state_u`/
  `interm_g`/`interm_u`/`scratch` checks in `MoeFusedLaunch` conditional on
  `TryLaunchPromptMoe` not handling the call cleanly. Candidate upstream decode
  and GEMV improvements.
  Patch `0029-llmp-exl3-w6a-roofline.patch` adds Wave 6A fixes and roofline
  improvements (`quant/exl3_moe_coop_kernel.cuh`, `llmp/llmp_exl3_moe.cu`,
  `llmp/llmp_exl3_kernels.cu`, `llmp/llmp_exl3_prompt_moe.cuh`,
  `llmp/llmp_exl3_prompt_moe.cu`, `llmp/llmp_exl3_moe_fused.cu`): reverts the
  `base <= 6 * sms` cap and `(256, 2)` launch-bound reduction in `exl3_moe_coop`
  so C4 (`bsz=4`) and Verify (`bsz=8`) stay on high-occupancy 6-CTA/SM
  `CTA_WK == 4` (`REG:80, STACK:0`) while keeping `K_PF = 4` (`STACK: 0`) and
  SM-balanced `PickKsplit`; allows 2-wave exact-multiple split-K (`ks <= 12`,
  `grid % wave_slots == 0`, `180 <= kslices <= 384`) in `PickGemv128Ksplit` so
  `N=4096` (`total_groups=32`) saturates `2 * wave_slots` without regressing
  large-K `8192`/`12288` shapes; and adds 2-wave item-packed execution to
  PromptMoE (`a > 4096`, `row_cap = a/2 + 128`) in `BuildPromptItemsFastKernel`
  and `TryLaunchPromptMoe` to cut `prompt_xgu + prompt_xd` peak memory by ~50%
  (`-637.5 MiB` at 8K) under any routing skew while preserving `1.0x` expert
  weight reads and CUDA graph capture. Candidate upstream decode, GEMV, and
  prefill MoE improvements.
  Patch `0030-llmp-exl3-w7a-roofline.patch` adds Wave 7A roofline improvements
  (`quant/exl3_gemv_128_pdl.cuh`, `quant/exl3_moe_coop_kernel.cuh`,
  `llmp/llmp_exl3_kernels.cu`, `llmp/llmp_exl3_moe.cu`,
  `llmp/llmp_exl3_moe_fused.cu`): packs `(k0, k1, sh5, odd0)` into one `k5_meta`
  word and recomputes sibling epilogue indices after the K-loop in
  `exl3_gemv_128_pdl_kernel` so `bits == 5, M_MODE == 0` reaches 4 CTAs/SM
  (`REG:64`, 0 spill, `kLocalPf = 3`, `wave_slots = 192`) and `bits == 6,
  M_MODE == 0` reaches 3 CTAs/SM (`REG:79`, 0 spill, `wave_slots = 144`),
  allowing `PickGemv128Ksplit` to revert `0029`'s `ks > 8` special case;
  updates `MoeCoopLaunch`'s `PickKsplit` to query per-SM occupancy via a
  lock-free `cudaOccupancyMaxActiveBlocksPerMultiprocessor` cache (keeping
  6 CTAs/SM `REG:80, STACK:0` on `exl3_moe_coop_{a,b}_kernel` after measuring
  8 CTAs/SM spilling and slower on GB10) while making `build_runs` and
  `exl3_moe_coop_rot_kernel` `blockDim.x`-aware (shrinking `!p.a_global &&
  p.bsz == 1` to `grid=1, block=256`); and trims per-wave `PromptMoE` launch
  grids in `TryLaunchPromptMoe` to the tight per-wave item upper bound.
  Candidate upstream decode, GEMV, and prefill MoE improvements.
  Patch `0031-llmp-exl3-w75a-bsz1-fp8moe.patch` adds Wave 7.5A capability-gated
  FP8 E4M3 `m16n8k32` prefill PromptMoE (`llmp/llmp_exl3_kernels.h`,
  `llmp/llmp_exl3_prompt_moe.cuh`, `llmp/llmp_exl3_prompt_moe.cu`,
  `llmp/llmp_exl3_moe_fused.cu`): adds opt-in `MoeFusedArgs::fp8_prefill` +
  `hw_fp8` capability gate on `MoeFusedLaunch` (compiled for `__CUDA_ARCH__ >=
  890`, keeping the F16 path 100% intact for non-`kHwFp8` devices and default
  calls); adds `PromptRotInItemFp8Kernel` (per-row FP8 E4M3 quantization of
  post-WHT-128 `Xgu` in a single register pass for `H <= 4096`, `REG:64
  STACK:0`), `PromptGuFp8Kernel` (`M=128`, `TBK=64`, `ST=4`, `REG:128 STACK:0`,
  `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` with `kWScale=64`
  pre-scaled decoded trellis weights, emitting `int8` intermediate `Xd`),
  `PromptRequantXdFp8Kernel` (in-place `int8` -> per-row FP8 E4M3 re-quantizer,
  `REG:40 STACK:0`), and `PromptDownFp8Kernel` (`M=128`, `256` threads,
  `2 CTAs/SM`, `REG:127 STACK:0`), running in `n_waves = 1` within `644.5 MiB`
  scratch at 8K prefill. Candidate upstream prefill MoE improvement.
  Patch `0032-llmp-exl3-w8a-roofline.patch` adds Wave 8A dense 6-bpw and MoE
  decode roofline optimizations (`quant/exl3_gemv_128_pdl.cuh`,
  `llmp/llmp_exl3_kernels.cu`, `llmp/llmp_exl3_moe.cu`): replaces the
  SMEM-staged `bits == 6` path in `exl3_gemv_128_pdl_kernel` (`StageSmem<6>`,
  3 KiB/CTA, 3 CTAs/SM, `REG:79`) with zero-SMEM `uint2` register-shuffle
  dequant (`dq8_regs_6bits`, 24 `uint2` loads/tile, `kLocalPf = 3` at
  `M_MODE == 0`), reaching 4 CTAs/SM (`REG:64`, `SHARED:1024`, `wave_slots =
  192`); enables L2-streamed `a_global` in `Gemv128PdlLaunch` when
  `total_groups >= 256` (avoiding redundant per-CTA Hadamard rotation on wide
  projections like `lm_head`); and relaxes `MoeCoopLaunch`'s `PickKsplit`
  early `ks = 1` threshold to `base >= wave_slots && base_bal >= 0.85f`
  (eliminating split-K overhead at `T = 2` while keeping `T = 1` at `ks = 3`).
  Candidate upstream decode GEMV and MoE improvements.
  Patch `0033-llmp-exl3-w9a-roofline.patch` adds Wave 9A LPDDR5X row-buffer
  locality and 5-bpw vectorized load optimizations
  (`quant/exl3_moe_coop_kernel.cuh`, `quant/exl3_gemv_128_pdl.cuh`): switches
  `exl3_moe_coop_{a,a_fused,b}_kernel` and `exl3_gemv_128_pdl_kernel` to
  `group`-fastest CTA indexing so adjacent 128-column groups stream from
  adjacent row buffers, guards the unused `createpolicy` in `gemv_tile` behind
  `if constexpr (!WIDE || !VEC2_LOAD)`, and vectorizes `bits == 5` weight loads
  in `exl3_gemv_128_pdl_kernel` from two 64-bit `uint2` loads to a single
  128-bit `uint4` (`ld.global.cs.L2::cache_hint.v4.b32`, `lanes < 20`) with
  `kLocalPf = 4 == kFold` (50% fewer `LDG`s and zero runtime modulo).
  Candidate upstream decode GEMV and MoE improvements.
  Patch `0034-llmp-exl3-w10a-pdl-sync.patch` fixes a latent PDL completion
  hazard in `llmp/llmp_exl3_prompt_moe.cu` and `llmp/llmp_exl3_prompt_moe.cuh`
  by inserting `__syncthreads()` immediately before
  `cudaTriggerProgrammaticLaunchCompletion()` in `BuildPromptItemsFastKernel`
  (`0029`) and the four FP8 PromptMoE kernels (`PromptRotInItemFp8Kernel`,
  `PromptRequantXdFp8Kernel`, `PromptGuFp8Kernel`, `PromptDownFp8Kernel`,
  `0031`) so all threads in the CTA complete global writes before signaling
  dependent grids. Candidate upstream prefill MoE correctness fix.
  Patch `0035-llmp-exl3-w11a-prompt-accum.patch` adds an optional
  `accumulate_out` flag to `MoeFusedArgs` and `MoeFusedGather` in
  `llmp/llmp_exl3_kernels.h` and `llmp/llmp_exl3_moe_fused.cu` so `PromptMoE`
  can skip `cudaMemsetAsync(out, 0, ...)` and accumulate directly onto a
  pre-populated output buffer (e.g. `shexp_out` aliased in-place) via
  `red.global.add.v2.f32`, while `GatherKernel` adds onto `out` when the
  non-direct / heavy-expert gather path runs. Llmpalooza-specific fusion
  wrapper; nothing to send upstream.
  Patch `0037-llmp-exl3-capability-gating.patch` (M6 F6) builds `llmp/` for
  the profile's `CMAKE_CUDA_ARCHITECTURES` instead of a fixed `121-real`.
  `MoeCoopLaunch` now takes `MoeCoopDevice` (narrow tiles at short K, PDL)
  derived from the caller's queried capabilities instead of a Blackwell
  flag, and `Gemv128PdlLaunch` takes the device's PDL support from the
  caller. Llmpalooza-specific (upstream keys these on its `DevCtx` CC
  class); nothing to send upstream.
  M6 F21: llmpalooza assigns upstream's `DevCtx` CC classes from the
  central probe's queried features (`UpstreamCcClass(features)`: block-scaled
  MMA, TMA, hardware FP8, BF16 MMA), class for class what `get_cc` gives
  every NVIDIA device. Upstream's three `__CUDA_ARCH__ == 860` code-generation
  choices (`codebook.cuh` IMUL, `exl3_gemm_inner.cuh` FP16 accumulation,
  `exl3_moe_coop_kernel.cuh` 3-bit register dequant) stay as upstream wrote
  them: they select instructions inside the sm_86 SASS image only (no
  dispatch; every other image, PTX JIT included, takes upstream's generic
  code), and upstream marks them unvalidated elsewhere. Worth suggesting
  upstream key them on a property (half-rate FP32-accumulate HMMA) rather
  than one architecture.
  Patch `0041-llmp-exl3-independent-inputs.patch` adds a byte stride for
  independent head inputs to both PDL rotation paths. A zero stride keeps
  the shared input used by sibling projections.
  Patch `0040-llmp-gemm-slot-reduction-order.patch` keeps the D-092
  reduction order for both halves of a 16-row GEMM tile. Patch 0026 used
  the upper half as scratch for up to eight rows and switched to forward
  summation for nine through sixteen. Independent accumulators now fold
  nonempty slots in reverse order with the same intermediate rounding
  as the non-slot path. This restores llmpalooza's exact-mode invariant.
- **Last upstream check:** 2026-12-21, release v1.7.5 = `030a1bd4e710`
  (rebased all 37 patches onto v1.7.5 and verified build and EXL3 tests).

## The `register` storage class breaks NVCC with a Clang host compiler

- **Status:** open.
- **Found:** 2026-09 (M2), pin `6b84a21`, NVCC 13.4.92 with Clang 22 as host
  compiler.
- **Problem:** `register` is ill-formed since C++17. NVCC's front end rejects
  it with a Clang host compiler; upstream builds with GCC, which only warns.
  It has no effect on code generation. Four local arrays in
  `exllamav3/exllamav3_ext/quant/exl3_gemm_inner.cuh` (`frag_a`, `frag_b`,
  `frag_c`, `frag_c_h`, about line 217) and two in `quant/reconstruct.cu`
  (`FragB frag[2]`) carry it.
- **Llmpalooza's workaround:** `0001-llmp-adaptations.patch` and
  `0003-llmp-kernel-split.patch` drop the keyword. The kernels' SASS was
  unchanged at the earlier pin (checked against the reference build's hashes,
  [licensing.md](../licensing.md)). Cost: two small hunks to rebase.
- **Upstream master:** still there at v1.7.5 (`030a1bd4`):
  the four in `exl3_gemm_inner.cuh` and four in `quant/reconstruct.cu`.
- **Upstream refs:** none found.
- **Proposed action:** a tiny PR removing `register` from those arrays
  (about 6 lines), noting the Clang-host failure and the unchanged SASS.
  Check the project's contribution guidance on AI-written code first.
- **Links:** the patches above.

## Process-exiting error helpers and ATen wrappers share files with the kernels

- **Status:** carry.
- **Found:** 2026-09 (M2), pin `6b84a21`.
- **Problem (for llmpalooza):** `util.cuh`'s `cuda_check`, `gpu_assert`,
  `cublas_check` and `cublas_assert` print and call `exit()`. And
  `quant/reconstruct.cu`, `quant/hadamard.cu` and `add.cu` hold both the
  kernels and their ATen host wrappers, which need PyTorch headers.
  Llmpalooza owns dispatch and returns errors as values (D-066), so it removes
  the helpers (0001) and the wrappers and their includes (0003), and
  instantiates only the kernels it launches (0002 adds its CMake and
  `llmp/llmp_exl3_kernels.cu`).
- **Upstream master:** at v1.6.6 the helpers no longer exit: `gpu_assert`
  and `cublas_assert` raise a Torch error through `TORCH_CHECK`, and
  `util.cuh` now includes `<c10/util/Exception.h>` for it (`347e80c`). That
  include makes every kernel unit that includes `util.cuh` need Torch's
  headers, so 0001 removes it with the helpers. The three mixed files still
  mix kernels and ATen wrappers; every upstream change to them since
  `6b84a21` is inside the wrappers (empty-input and validation checks), so
  0003's reduced kernel text is unchanged.
- **Proposed action:** none by default: this is upstream's design, not a
  bug. If the owner wants a smaller patch 0003, a PR moving each file's
  kernels into a header of their own, without ATen includes, would do it.
  Medium effort; upstream may not want it.

## x86-only CPU helpers fail to compile on AArch64 (RE-009)

- **Status:** fixed upstream at `d3739fd` (read, not built).
- **Found:** 2026-09-22, pin `6b84a21`, a Spark, GCC 13.3, CUDA 13.0.88,
  PyTorch 2.14.0+cu130.
- **Problem:** importing the extension builds every unit, including
  `avx512_target.cpp` (`__builtin_cpu_supports`) and host spin waits using
  `__builtin_ia32_pause`, so the unmodified build fails on ARM.
- **Llmpalooza's workaround:** only the external reference build carries
  [arm-reference.patch](../experiments/exl3-reference/arm-reference.patch).
  Llmpalooza's own build never compiles those files.
- **Upstream master:** at `d3739fd`, `avx512_target.cpp` guards the probe
  with an x86 check and `cpu/moe_handoff.cu` uses `yield` on AArch64. The
  other files in the reference patch (`avx2_target.cpp`, the CPU MoE and the
  CPU all-reduce) were not read.
- **Proposed action:** none. The v1.6.6 reference image
  (`llmp-exl3-reference:20261103`) builds on a Spark without the patch
  ([reference-comparisons.md](../reference-comparisons.md)).
- **Links:** RE-009 in [rough-edges.md](../rough-edges.md);
  [exl3-reference](../experiments/exl3-reference/README.md).

## Cooperative lock storage must survive the launch context

- **Status:** addressed in llmpalooza (RE-058); no upstream kernel change.
- **Problem:** the native launcher initializes lock slots once and keeps a
  live-context overlap guard. Sharing their addresses across retained model
  backends prevents a second backend from binding; placing them in
  discardable scratch also loses initialized contents after eviction/remap.
- **Llmpalooza's fix:** each backend receives separately funded, cataloged
  pinned runner memory retained until positive completion, plan/recording
  destruction and launch retirement. Scratch remains discardable. The live
  context overlap guard remains enforced, and no lock slot is borrowed from
  a peer backend or the shared pool.

## Idle multi-GEMM slots indexed the input table (fixed upstream)

- **Status:** fixed upstream in v1.6.6; llmpalooza takes the fix with the pin.
- **Found:** upstream, between `6b84a21` and v1.6.6.
- **Problem:** in `exl3_mgemm_kernel`, z-slots past `bszm` carry
  `mat_index == -1` and still read `had_src_list[mat_index]`, one entry
  before the table, when the caller passes the list.
- **Upstream fix:** v1.6.6 guards the read (`had_src_list && mat_index >= 0`),
  in `quant/exl3_gemm_kernel.cuh`. It is the only change in the multi-GEMM
  kernels' SASS between the two pins at shapes 1 to 4 (slice D2,
  [m35-d2-exllamav3](../experiments/m35-d2-exllamav3/README.md)).
- **Proposed action:** none.

## Mistral 4's plain softmax scale (agrees with Mistral; no defect)

- **Status:** no upstream defect; llmpalooza computes the same.
- **Found:** slice F8 (2026-11-16,
  [m35-f8-mistral-small-4](../experiments/m35-f8-mistral-small-4/README.md) section 1b).
- **Note:** v1.6.6 `architecture/mistral4.py` lines 70-82 keep `sm_scale = qk_head_dim ** -0.5`,
  as Mistral's own transformers port, `params.json` and vLLM's Mistral-format path do;
  transformers main and llama.cpp fold DeepSeek's `mscale^2` in instead (other.md, ggml.md).
  Stock ExLlamaV3 is the EXL3 reference; `logits_exl3.py --yarn-mscale-fold` is recorded only.
- **Proposed action:** none.
