// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// How ExLlamaV3's kernels must be launched (docs/backend-proof.md, P1 and
// P3). Every llmpalooza launcher of a kept ExLlamaV3 kernel includes this
// header (launch.h), as the kernel tables do (tests/unit/exl3_tables.h),
// and a tooling test (tools/tests/test_sources.py) requires it to name
// every __global__ kernel the locked subset keeps or its patches add under
// the upstream tree. Line numbers below are of the locked, patched tree.
//
// Cooperative kernels: exl3_gemm_kernel and exl3_mgemm_kernel, both in
// quant/exl3_gemm_kernel.cuh, with their two-blocks-per-SM entry points
// exl3_gemm_kernel_2cta and exl3_mgemm_kernel_2cta (the same bodies under
// __launch_bounds__(256, 2); patch 0018), in all 972 instances of the tables
// tfp_exl3_gemm_kernel_* and tfp_exl3_mgemm_kernel_* (24 integer and 3 half
// rates, FP16 and FP32 outputs, nine shapes; shapes 8 and 9 are the _2cta
// entry points); and exl3_gemv_kernel (quant/exl3_gemv_kernel.cuh), in the
// 24 MCG K2/3/4, 8 3inst K4, 24 mul1 K2/3/4 and 24 half-rate H1/2/3
// instances of llmp/llmp_exl3_kernels.cu.
//
// 1. Launch cooperatively, with every block co-resident:
//    cudaLaunchCooperativeKernel (or cudaLaunchKernelEx with
//    cudaLaunchAttributeCooperative) and no more blocks than the occupancy
//    calculator allows across the device's SMs.
//    - exl3_gemm_kernel and exl3_mgemm_kernel (and their _2cta entry
//      points): a block of
//      EXL3_GEMM_BLOCKDIM[shape] threads (quant/exl3_kernel_map.cuh) and
//      SMEM_MAX bytes of dynamic shared memory (quant/exl3_gemm_inner.cuh;
//      raised with cudaFuncSetAttribute first). Upstream's exl3_gemm.cu
//      launches exl3_gemm_kernel on (num_sms, 1, 1) and exl3_mgemm_kernel on
//      (num_sms, 1, concurrency) with num_sms * concurrency <= the SM count.
//    - exl3_gemv_kernel: 512 threads for configuration 0, 256 for 1, no
//      dynamic shared memory, on (min(n / columns, co-resident blocks), 1,
//      1) (exl3_gemv.cu, exl3_gemv_try_launch).
//    - All of them call cooperative_groups' grid sync (EXL3_GRID_SYNC
//      outside ROCm builds), which traps (_CG_ABORT, __trap) when the launch
//      was not cooperative, and a trap loses the CUDA context.
//      exl3_gemm_kernel always reaches one (line 58; another between row
//      slabs, 112), exl3_gemv_kernel always two (213 and 446).
//      exl3_mgemm_kernel reaches one only with min_index >= 0 (191),
//      had_src_list (219) or B_weights (349), and per matrix only below
//      sm_90 (264, 304).
//    - Their other waits spin on global memory and never trap: the split-K
//      locks of exl3_gemm_kernel_inner (barrier_acquire, ptx.cuh) and, from
//      sm_90 on, exl3_mgemm_kernel's group_barrier (ptx.cuh). A grid whose
//      blocks are not all resident at once hangs there. On sm_121 an
//      exl3_mgemm_kernel launch without min_index, had_src_list or
//      B_weights reaches no grid sync, so no trap reveals a launch that was
//      not cooperative: it hangs if its grid is too large, which only a
//      cooperative launch refuses up front
//      (cudaErrorCooperativeLaunchTooLarge).
//
// 2. Give each launch lock slots no concurrently running launch uses.
//    `locks` is the device context's int buffer (quant/exl3_devctx.cuh:
//    MAX_TILES_C split-K locks, then 2 * MAX_BARRIERS barrier counters and
//    sense words at BARRIER_LOCKS_OFFSET; past them, from sm_90 on, the
//    partial-sum slots at EXL3_SLOT_OFFSET, data each block writes before
//    another reads it), zeroed before first use, as
//    upstream's DevCtx::get_locks does with cudaMemset. A launch that
//    completes returns its locks and counters to zero (sense words flip,
//    which is harmless); one that fails or traps leaves them undetermined,
//    so the buffer is zeroed again before reuse. exl3_gemv_kernel takes
//    the argument and never reads it. exl3_mgemm_kernel also
//    keeps its selection (v_indices, v_weights, bszm_sync, at most
//    MAX_INDICES = 128 entries) in __device__ variables of its compilation
//    unit, shared by every launch of that unit's kernels on the device, so
//    two of its launches with min_index >= 0 must not overlap either; it
//    touches them only then (lines 134-194).
//
// Ordinary kernels, launched on a normal grid and waiting on no other
// block: reconstruct_kernel, reconstruct_had_kernel and reconstruct_had_batch_kernel (quant/
// reconstruct.cu), had_hf_r_128_kernel and had_ff_r_128_kernel
// (quant/hadamard.cu) and add_kernel_hhh (add.cu), the ones llmpalooza's
// linear launches (launch.h), with upstream's grids and block sizes. The
// kept files also define kernels llmpalooza never launches, and instantiates
// only where a kept file does so itself: reconstruct_batch_kernel,
// had_hf_r_128_dual_kernel,
// had_ff_r_128_dual_kernel, had_hf_r_128_batch_kernel,
// had_ff_r_128_batch_kernel, had_hf_r_128_mma_kernel,
// had_hf_r_128_dual_mma_kernel, had_hf_r_128_batch_mma_kernel,
// had_hf_r_128_rdna_wmma_kernel, had_hf_r_128_dual_rdna_wmma_kernel,
// had_hf_r_128_batch_rdna_wmma_kernel, copy2d_kernel, moe_bias_add_kernel,
// moe_bias_add_weighted_kernel and add.cu's other seven adds
// (add_kernel_hhf, add_kernel_hfh, add_kernel_hff, add_kernel_fhh,
// add_kernel_fhf, add_kernel_ffh, add_kernel_fff).
//
// The PDL decode GEMV (quant/exl3_gemv_128_pdl.cuh, llmpalooza's own file in
// the upstream tree, patch 0020 on): exl3_gemv_128_pdl_kernel and
// exl3_gemv_128_pdl_rot_kernel, ordinary launches of 256 threads
// (llmp/llmp_exl3_kernels.cu), with programmatic stream serialization when
// the device has it; each waits for its predecessor with
// cudaGridDependencySynchronize. No block waits on another: with split-K the
// last block to arrive at a group's counter in `locks` (atomicAdd) reduces
// the partials and returns the counter and partial slots to zero, so any
// grid size completes and rule 2's zero-locks invariant holds.
//
// The fused MoE kernels:
// - Decode (quant/exl3_moe_coop_kernel.cuh, patch 0009 on):
//   exl3_moe_coop_rot_kernel, exl3_moe_coop_a_kernel,
//   exl3_moe_coop_a_fused_kernel (gate and up in one pass, patch 0020 on),
//   exl3_moe_coop_b_kernel, exl3_moe_coop_a_mixed_cb2_kernel and
//   exl3_moe_coop_b_mixed_cb2_kernel (mixed-K2 mul1 codebook, patch 0038/0039),
//   ordinary launches of 128, 256 or MOE_COOP_THREADS
//   (512) threads as the instance table says (llmp/llmp_exl3_moe.cu, ported
//   from exl3_moe_coop_launch), with programmatic stream serialization when
//   the device has it and the A and B kernels' dynamic shared memory opted
//   into first (MoeCoopPrepare). No block waits on another: the last block to arrive at
//   a completion counter (atomicAdd, arrive_last) finishes the chunk, so any
//   grid size completes. Their counters (MoeCoopCounterInts) are zero before
//   a launch's A kernel reads the gate/up ones: the rotation kernel, the
//   first of each launch on the same stream, zeroes them before it lets the
//   A kernel past its grid-dependency wait, so no state passes between calls,
//   and the run table is rebuilt by each launch.
// - Prefill (quant/exl3_moe_kernel.cuh): exl3_moe_kernel, ordinary launch with
//   dynamic shared memory opted into via cudaFuncSetAttribute before launch and
//   no cross-block grid sync.

#ifndef LLMP_KERNELS_EXL3_LAUNCH_CONTRACT_H_
#define LLMP_KERNELS_EXL3_LAUNCH_CONTRACT_H_

#endif  // LLMP_KERNELS_EXL3_LAUNCH_CONTRACT_H_
