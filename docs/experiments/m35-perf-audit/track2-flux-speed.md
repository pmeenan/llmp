<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: FLUX.2-klein-9B BF16 Speed Optimization (Generic Shared-Path Fusions)

**Date:** 2026-11-25  
**Milestone:** M3.5 (`IMG2` / Track 2 Perf Audit)  
**Host:** `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121`, 128 GB unified memory)  
**Baseline:** `img2-flux-speed1` (`32.063s` vs `diffusers 0.42.1` `6.660s`, `0.208×`, [IMG2-Flux report](../m35-img2-flux/README.md)); current `main` (`c0a76da8`) warm latency `12.635s` (`flux2-prof-base4`).  
**Artifacts:** v1 composition `c7d8739ee6bb0c354ab41ab6fc9f92e1f4eddc4ef88f3e30717c99b52347d441` in `/mnt/llm/.llmp-m35-img2-flux-store`.  
**Reference:** `llmp-hf-reference:20261103` (`diffusers 0.42.1`, PyTorch BF16, `flux2_speed_diffusers.py`).

## Summary

Using exclusively generic, shared-path IR, component, lowering, and CUDA kernel optimizations (D-107, zero per-model branches), warm `1024×1024` 4-step `/v1/images/generations` latency on GB10 dropped from **`32.063s`** (`0.208×` diffusers) / **`12.635s`** (`main` `c0a76da8`) to **`6.271s`** (median across 3 ABBA blocks) — a **5.11× speedup** over the `IMG2-Flux` baseline and **2.02× speedup** over `main`.

In a single exclusive `--gpu` `n=3` interleaved ABBA (`flux2-abba-opt5`, ticket `4547`, `A1, B1, B2, A2, A3, B3`, `llmp-drop-caches` before every arm), `llmp` achieved **`0.9817×`** (`[0.9703, 0.9932]`, spread `0.0092`) against `diffusers 0.42.1` BF16 (`6.135–6.178s` on the 2026-11-25 stack):

- **Q-gate (`flux2-opt5-qgate`, ticket `4548`, `--gpu-functional`):** **PASS** (improved over baseline) — **`26.21 dB` PSNR**, **`5.894/255` MAE**, **`219/255` max**, **`0.997172` cosine** vs upstream `diffusers 0.42.1` reference (vs baseline `25.90 dB / 6.002 / 222 / 0.996964`), byte-identical repeat PNG on `seed = 42`, and clean HTTP `400` refusal on `1025×1024`.
- **D-142 Performance Gate (`tools/parity_gate.py`):** **`NOT_QUALIFIED`** (`slower`, `0.9817×` `[0.9703, 0.9932]`, `~115 ms` remaining gap). `FLUX.2-klein-9B` remains `open` (not added to `approvals.cc`) until the remaining `~115 ms` gap is closed (`>= 1.000×`).

---

## Shared-Path Changes Landed (D-107)

All changes live in shared IR, components, lowering, and GGML CUDA kernels with zero model-name branches:

1. **Fused `FusedKind::kGroupNorm` (`llmp.image.group_norm`):**
   - Added `GroupNormParams` in `src/ir/{op.h,infer.cc,op_traits.inc,decompose.cc}`, emitted by `GroupNormSpatialEmit` in `src/components/image_blocks.cc`.
   - Deterministic two-pass CUDA implementation (`GroupNormStatsKernel` with FP64 partial reduction + `GroupNormApplyKernel<kSilu>` in `src/kernels/ggml/ops_ext.cu`), wired through `plan_step.h`, `llmp_ops.{h,cc}`, `capabilities.cc`, `lower.cc`, `executor.cc`, `recipe_entries.inc`.
   - Cut VAE GroupNorm from `>2.0s/gen` to **`100 ms/gen`** (`32 ms` stats + `68 ms` apply).
2. **BF16 weights & biases in `ggml.conv2d.tiled_f32` and `llmp.image.conv1x1`:**
   - Enabled BF16 weight/bias support in `Conv3x3ImplicitF32Kernel` + `KrscFromBf16Kernel` (`src/kernels/ggml/{conv2d_tiled.cc,conv2d_tiled.cu,capabilities.cc,lower.cc}`) and `PlanConv1x1` / `RunConv1x1` (`WidenBf16ToF32Kernel` + TF32 compute for BF16 weights + BF16 bias in `src/kernels/ggml/{capabilities.cc,lower.cc,llmp_ops.{h,cc},executor.cc,ops_ext.cu}`).
   - Cut all 33 VAE 3×3 convolutions from `>4.0s/gen` to **`183 ms/gen`**.
3. **Multi-axis fused RoPE with shared-memory frequency precompute and fused F16 tail (`llmp.rope_2d`):**
   - Generalized `llmp.rope_2d` to 2–4 contiguous RoPE axes (`RopeNdPairs`/`CheckRopeNd`/`RunRopeNd`/`RopeNdKernel<kNeox, kTranspose, kOutF16>` in `src/kernels/ggml/{llmp_ops.h,validate_ext.cc,lower.cc,recipe_entries.inc,llmp_fused.cu}`) and grouped Q-axes before K-axes in `AttentionEmit` (`src/components/spatial_blocks.cc`).
   - Precomputed per-pair `inv_freq`/`axis`/`i0`/`i1` in shared memory (eliminating 9.4M `powf()` calls/launch) and looped over heads per `(t, pair)` (32× fewer `__sincosf()` calls), cutting `RopeNdKernel` from `782 ms/gen` to `202 ms/gen`.
   - Fused trailing contiguous F32→F16 `GGML_OP_CPY` into `RopeNdKernel<false, false, true>`, eliminating all 256 `F32ToF16ContigVec4Kernel` launches (`67 ms/gen`) and cutting K-path RoPE+F16 from `1,313 us` to `575 us` per layer (`-94 ms/gen`).
4. **Vectorized SwiGLU, gated-residual, LayerNorm-modulate-shift, and Concat fusions:**
   - Updated `HalvesEmit` (`src/components/audio_blocks.cc`) to emit `b.Glu(..., kSwiGlu)` and drop redundant `b.Cont` when `images == 1`, activating `llmp.swiglu_bf16` on double-stream FFNs.
   - Added `llmp.concat_swiglu_bf16` (`ConcatDim0SwiGluBf16Vec4Kernel`), cutting single-stream `Glu + Concat + Bf16` from `664 ms/gen` to **`292 ms/gen`** (`-372 ms/gen`).
   - Added `llmp.mul_add` (`MulAddVec4Kernel`), `llmp.add_bf16` (`AddBf16Vec4Kernel`), `llmp.ln_mod_shift` (`LayerNormModulateShiftRows4096Kernel`), and `llmp.mul_add_ln_mod_shift` (`MulAddLayerNormModulateShiftRows4096Kernel`) with hazard-checked `GGML_OP_REPEAT` hoisting in `lower.cc` (`5d`/`5d2`), eliminating all standalone `AddBf16Vec4Kernel` and `LayerNormModulateRows4096Kernel` launches.
   - Added `llmp.concat_vec4` (`ConcatDim0Vec4Kernel`, `ConcatDim1Vec4Kernel` supporting dims 0, 1, and 2), eliminating all 128 scalar `concat_cont<unsigned int, 1>` launches (`-76 ms/gen`).

---

## Optimization Progression on GB10 (`spark`)

| Stage | Job | Mode | Warm Latency (s) | Speedup vs `IMG2` | Q-gate PSNR / MAE / Cos |
| --- | --- | --- | --- | --- | --- |
| `IMG2-Flux` baseline (2026-11-23) | `img2-flux-speed1` | `--gpu` | `32.063s` | `1.00×` (`0.208×` ref) | `25.90 dB` / `6.002` / `0.996964` |
| `main` (`c0a76da8`) | `flux2-prof-base4` | `--gpu-functional` | `12.635s` | `2.54×` | — |
| `opt1` (GroupNorm + BF16 Conv2d + RopeNd) | `flux2-opt1-prof2` | `--gpu-functional` | `8.043s` | `3.99×` | `25.93 dB` / `6.003` / `0.996982` |
| `opt2` (RopeNd smem + SwiGLU + MulAdd/AddBf16) | `flux2-opt2-prof` | `--gpu-functional` | `7.046s` | `4.55×` | `26.39 dB` / `5.691` / `0.997287` |
| `opt3` (`concat_swiglu_bf16` + `concat_vec4` d0/1) | `flux2-opt3-prof` / `flux2-abba-final` | `--gpu` (Blk 1) | `6.561s` | `4.89×` | `26.08 dB` / `5.987` / `0.997086` |
| `opt4` (`mul_add_ln_mod_shift` + `ln_mod_shift`) | `flux2-opt4-prof` | `--gpu-functional` | `6.320s` | `5.07×` | passed (`/v1/images/generations`) |
| **`opt5`** (`concat_vec4` d2 + `RopeNd` F16 + repeat hoist) | **`flux2-opt5-qgate`** / **`flux2-abba-opt5`** | **`--gpu` (n=3)** | **`6.271s`** | **`5.11×` (`0.9817×` ref)** | **`26.21 dB` / `5.894` / `0.997172`** |

---

## Exclusive `--gpu` Interleaved ABBA (`n=3`, `flux2-abba-opt5`, Ticket `4547`)

- **Host:** `spark` (`spark-c4e2`, GB10 `sm_121`)
- **Schedule:** `A1, B1, B2, A2, A3, B3` folded into one exclusive `--gpu` job (`--timeout 2400`, `rc 0`). `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm; fresh `LLMP_TEST_SCRATCH` per native arm.
- **Workload:** `1024×1024`, `4` steps, prompt `"A cat holding a sign that says hello world"`, 1 warmup + 3 timed warm runs (`seed = 42, 43, 44`) per arm.

| Block | Arm A: `llmp` `opt5` runs (s) | `llmp` median (s) | Arm B: `diffusers 0.42.1` runs (s) | `diffusers` median (s) | Ratio (`ref/llmp`) | Delta (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `6.266`, `6.254`, `6.263` | `6.263` | `6.179`, `6.178`, `6.170` | `6.178` | `0.9864×` | `+85` |
| 2 | `6.260`, `6.280`, `6.278` | `6.278` | `6.135`, `6.145`, `6.134` | `6.135` | `0.9772×` | `+143` |
| 3 | `6.272`, `6.271`, `6.271` | `6.271` | `6.156`, `6.155`, `6.143` | `6.155` | `0.9815×` | `+116` |

### `tools/parity_gate.py` Output

```text
D-142 Parity Gate: NOT_QUALIFIED (FLUX.2-klein-9B BF16)

Cell                     Phase    Metric       N    Ratio 95% CI                Spread Status      Reference
------------------------------------------------------------------------------------------------------------
gen_1024x1024_4step_s    wall     latency      3  0.9817x [0.9703, 0.9932]      0.0092 slower      diffusers 0.42.1 BF16

Blocking findings (no offsetting under D-142):
  - gen_1024x1024_4step_s (wall): slower — reproducible loss: 95% CI [0.9703x, 0.9932x] < 1.0000x
```

Resident / peak memory: `llmp` **`31.12 GiB` resident** vs `diffusers` **`35.58 GiB` peak alloc** (`4.46 GiB` lower).

---

## `nsys` Per-Generation Kernel Breakdown (`opt3` → `opt5`)

Measured with `nsys profile --cuda-graph-trace=node` across 2 generations (1 warmup + 1 timed; values below are per-generation):

| Kernel / Category | `opt3` (ms/gen) | `opt5` Instances / Status | Remaining Per-Gen Estimate |
| --- | --- | --- | --- |
| BF16 cuBLASLt GEMMs (`nvjet_sm121_tss_mma_*`) | `~2,960 ms` | unchanged | `~2,960 ms` |
| FA2 D128 (`llmp_fa2::Forward`) | `622 ms` | unchanged (`256` inst / 2 gens) | `~622 ms` |
| `ConcatDim0SwiGluBf16Vec4Kernel` + `SwiGluToBf16F32Vec4Kernel` | `374 ms` | unchanged (`~90%` DRAM BW) | `~374 ms` |
| `MulAdd` + `LayerNormModulate` + `AddBf16` | `431 ms` | fused into `MulAddLnModShift` (`304`) + `LnModShift` (`144`); `AddBf16` & `LnMod` `0` | `~280 ms` |
| `Conv3x3ImplicitF32Kernel` (33 VAE 3×3 convs) | `183 ms` | unchanged (F32 SIMT) | `~183 ms` |
| `RopeNdKernel` + `F32ToF16ContigVec4Kernel` | `286 ms` | `RopeNd<0,0,0>` (`248`) + `RopeNd<0,0,1>` (`256`); `F32ToF16` `0` | `~173 ms` |
| `rms_norm_f32` (QK-norm + fused weight mul) | `169 ms` | unchanged (`~284 GB/s`) | `~169 ms` |
| `Transpose2dKernel` | `118 ms` | unchanged (`412` inst / 2 gens) | `~118 ms` |
| `concat_cont<uint, 1>` + `ConcatDim1Vec4Kernel` | `175 ms` | `concat_cont` `0`; `ConcatDim1Vec4` (`328` inst / 2 gens) | `~105 ms` |
| `GroupNorm` (`Stats` + `Apply<kSilu>`) | `100 ms` | unchanged | `~100 ms` |
| `Copy4dDim0ToF16Vec4Kernel` + `Transpose2dToF16Kernel` (V→F16) | `67 ms` | unchanged | `~67 ms` |
| `AddVec4Kernel` | `73 ms` | reduced (`168` → `40` inst / 2 gens) | `~45 ms` |
| VAE F32 SIMT SGEMM (`magma_sgemmEx` + `cutlass_80_simt_sgemm`) | `40 ms` | unchanged | `~40 ms` |

### Remaining `~115 ms` Gap — Concrete Next Levers

1. **VAE 3×3 BF16 Tensor Core / implicit GEMM (`Conv3x3ImplicitF32Kernel`, `~183 ms/gen`):** Converting `ggml.conv2d.tiled_f32` to BF16/TF32 Tensor Core MMA (matching cuDNN's `~25–35 ms` VAE decode) alone closes the entire `~115 ms` gap with `~35 ms` to spare.
2. **Fused `Transpose2d` into `RopeNdKernel` (`~118 ms/gen`)** or **V→F16 direct transpose/copy (`~67 ms/gen`)**: eliminates the `[N, C] → [C, N]` transpose pass before 4-axis RoPE.
3. **VAE F32 SIMT SGEMMs (`~40 ms/gen`)**: enabling TF32/BF16 Tensor Core dispatch on the two `1024×1024` VAE GEMMs (`magma_sgemmEx` + `cutlass_80_simt_sgemm_128x256`).

---

## Workstation Verification (x86-64 + RTX 3080 Ti `sm_86`)

All checks executed on final `opt5` tree under `hostlock shared`:

- `python3 tools/llmp_boundaries.py`: `967 files, 0 problem(s)`
- `python3 tools/llmp_headers.py`: `0 problem(s)`
- `clang-format`: clean on all modified files
- `planner_test`: `174/174` PASSED
- `image_family_test`: `14/14` PASSED (`1` skipped: workstation lacks Qwen-Image artifact)
- `component_admission_test --gtest_filter="ComponentAdmissionTypedTest.*"`: `3/3` PASSED
- `image_ops_gpu_test` (RTX 3080 Ti): `15/15` PASSED
- `ggml_ext_ops_test --gtest_filter="*Rope2d*"` (RTX 3080 Ti): `1/1` PASSED (`NMSE ~1e-14`)
