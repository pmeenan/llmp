<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GB10 SM Functional-Unit Overlap & Direct-to-Hardware Prefill Findings for M3.7

**Date:** 2026-11-29  
**Target Hardware:** NVIDIA DGX Spark GB10 (`sm_121` / `sm_121a`, 48 SMs, 101 KiB SMEM/SM, 65,536 regs/SM, 24 MiB L2, `245 GB/s` sustained / `273 GB/s` peak LPDDR5X; `100` BF16 / `200` FP8-INT8 / `400` NVFP4 TFLOPS dense Tensor-Core ceilings)  
**Companion Baseline:** [gb10-roofline-baseline-2026-11-28.md](gb10-roofline-baseline-2026-11-28.md)  
**Purpose:** Evaluate where bypassing library boundaries and co-scheduling idle GPU functional units (inspired by TensorFold's direct-to-GPU AMD RDNA work) yields real hardware-roofline gains on NVIDIA GB10 during compute-bound prefill, and map concrete sub-items into M3.7 (`W1`–`W6` in `docs/plan.md`).

---

## 1. Executive Summary: Where CUDA/CUTLASS Is Optimal vs. Where GB10 Units Sit Idle

1. **Do NOT bypass the CUDA driver or rewrite standard dense BF16 / block-FP8 GEMMs:**
   - Unlike AMD consumer RDNA (`gfx1151` / `gfx1201`)—where `rocBLAS`/`hipBLASLt`/`rocWMMA` are tuned primarily for datacenter CDNA (`MFMA` wave64), generic barriers flush L0 vector caches, and HIP queue overhead motivates raw AMDGCN builtins or `/dev/kfd` submission—NVIDIA's stack on GB10 already saturates both layers:
     - **Command submission:** CUDA Graphs + Programmatic Dependent Launch (`PDL`) keep inter-kernel idle time inside graphs at `1%–6%` with `0.04 ms` replay turnaround (`XM3`).
     - **Dense standard-type GEMMs:** CUTLASS 4.x's `Sm120` collectives (`KernelTmaWarpSpecializedPingpong` in `src/kernels/decode/fp4_gemm.cu` and `fp8_gemm.cu`) **already co-schedule three SM engines simultaneously**—producer warps on the **TMA engine**, Consumer Warp Group A on **Tensor Cores**, and Consumer Warp Group B on **FP32/SFU CUDA cores** for the epilogue. Our dense BF16 prefills already achieve **`81–108.5 TFLOPS` (`81%–109%` of GB10's 100 TF nominal BF16 ceiling)** and dense block-FP8 achieves **`122–145 TFLOPS`**.
2. **DO go direct to custom warp-specialized PTX / fused CUTLASS collectives on quantized & MoE prefill—where `55%–93%` of GB10's Tensor Cores currently sit dark:**
   - Across our 61 measured models ([gb10-roofline-baseline-2026-11-28.md](gb10-roofline-baseline-2026-11-28.md)), **MoE prefill across all formats sits at `18.5–65.1 TFLOPS` (`7%–34%` of tier peak)**, and **dense NVFP4 (`29%–40%` of 400 TF) / GGUF (`31%–44%` of 200 TF)** leave more than half of GB10's Tensor Cores idle—even where `llmp` already beats `vLLM`, `llama.cpp`, and `ExLlamaV3` by `1.2×–2.1×`.
   - **Hardware root cause (GB10's Ridge-Point Trap):** GB10 pairs datacenter-class Blackwell Tensor Cores (`100 / 200 / 400 TFLOPS`) with `245 GB/s` LPDDR5X, yielding ridge points of **`408` (BF16), `816` (FP8/INT8), and `1,633 FLOPs/byte` (NVFP4)**—roughly **3× more bandwidth-constrained per Tensor Core FLOP than a datacenter B200** (`~560 FLOPs/byte`). Every library boundary that materializes dequantized weights, scatter/gather buffers, or unfused SwiGLU / quantization / residual intermediates to DRAM stalls all 48 SMs on LPDDR5X while Tensor Cores sit at 0% duty cycle.

---

## 2. GB10 SM Functional-Unit Audit Across Current `llmp` Prefill Paths

Each of GB10's 48 SMs exposes five concurrent execution/data pipelines:
1. **TMA (Tensor Memory Accelerator):** Bulk async global ↔ SMEM tile transfers (`cp.async.bulk.tensor`), near-zero register/ALU cost.
2. **LSU / `cp.async` / `ldmatrix`:** Per-thread global/shared/DSMEM memory pipelines (`ld.global.L1::no_allocate.L2::evict_first.L2::256B.v8.b32`).
3. **Blackwell Tensor Cores (`sm_121a`):** `mma.sync` BF16/FP16 (`100 TF`), FP8/INT8 (`200 TF`), and hardware block-scaled `.kind::mxf8f6f4` / `.kind::mxf4nvf4` (`200–400 TF`).
4. **FP32 / INT32 / Bitwise (`lop3`, `prmt`, `shf`) + Hardware Narrow-Float Converters:** `cvt.rn.f16x2.e2m1x2` and `__nv_cvt_fp8x2_to_halfraw2`.
5. **SFU / MUFU (Special Function Units):** Hardware `ex2.approx`, `tanh.approx`, `rcp`, `rsqrt` (`SwiGLU`, `GeGLU`, `Softplus`, online softmax).

| Prefill Path & Source | Measured GB10 `prefill_8k` | TMA Engine | Tensor Cores | INT32 / Bit-Unpack / `cvt` | SFU (`ex2`/`tanh`) | Primary Idle-Unit Bottleneck |
| --- | --- | --- | --- | --- | --- | --- |
| **Dense BF16** (`cuBLASLt`) | `81–108.5 TF` (**81–109%**) | Active | **Saturated** | Epilogue / Addr | Idle (no GLU) | Near hardware ceiling; only residual/norm epilogues outside GEMM leave brief TC gaps. |
| **Dense Block-FP8** (`fp8_gemm.cu`) | `122.4 TF` e2e / `145 TF` op (**61–73%**) | Active (Ping-Pong/Coop) | **High** during GEMM; **0%** during quant/norm | Idle during GEMM | Idle during GEMM | Separate `RMSNorm+QuantizeFp8` launches and `MatMulAdd` gated at `M >= 1024`. |
| **Dense NVFP4 W4A4** (`fp4_gemm.cu`) | `116.8–160.6 TF` (**29–40%** of 400 TF) | Active (Ping-Pong) | **Fast bursts**, then **0%** between ops | Idle during GEMM | Idle during GEMM | At `1,633 FLOPs/B`, standalone `RMSNorm`, `SwiGLU`, `QuantizeFp4`, and non-persistent `Residual` (`fp4_gemm.cu:83`) dominate wall time while TCs sit dark; attention/GDN projections run at BF16/FP8 tier. |
| **NVFP4 MoE W4A4** (`moe_cutlass.cu`) | `28.2–65.1 TF` (**7–16%** of 400 TF) | Active (`128×128×256`) | **37–87% wasted** on zero-padded M-rows; **0%** between `gate_up` & `down` | Idle during GEMM | **Idle** in GEMM epilogue | `M_e = 16..80` rows/expert padded to `BM=128`; plain BF16 epilogue leaves Consumer Warp Group B's SFU/cvt idle, forcing separate scatter + GLU + `QuantizeFp4` DRAM passes. |
| **NVFP4 Weight-Only W4A16** (`decode_nvfp4.cu`) | `33.1–43.2 TF` (**33–43%** of 100 TF BF16) | **Idle** (`cp.async` only) | Moderate (`m16n8k16`) | Active (`e2m1×e4m3` in regs) | Idle in `BM=64` MoE | Same warps serialize `cp.async` wait + unpack + MMA; MoE `Nvfp4GroupedPipeKernel` fixed at `BM=64` (`1×8` warps) without fused `kRelu2` BF16 output on `Lightning-30B`. |
| **GGUF Dense & MoE MMQ** (`mul_mat_q.cu`) | Dense `57–88 TF` (**29–44%**); MoE `18.5–40.9 TF` (**9–20%** of 200 TF) | **Idle** (`Sm80`-style `cp.async`) | **Low–Mod** (`s8×s8` `m16n8k32`); `mxf8f6f4` **idle** on default MXFP4 | Heavy software unpack in MMA warps | Idle in GEMM (`MXFP4`/`NVFP4` excluded from `GluPair`) | `validate_ext.cc:304,320,494` blocks `MXFP4`/`NVFP4` from `Compact` (`T07`), `Pair` (`T04`), and `GluPair` (`T09`); separate `quantize_mmq_q8_1` & residual passes stall TCs. |
| **EXL3 MoE Prefill** (`heavy_moe.cu`, `grouped_moe.cu`) | `26.5–33.8 TF` (**27–34%** of 100 TF) | **100% Idle** (CUTLASS 2.x `Sm80`) | **0%** during `reconstruct_had_batch`; Mod during `64×128×32` GEMM | **100% Serialized** before GEMM | Idle in GEMM | Two-pass `reconstruct_had_batch_kernel` writes up to `512 MiB` F16 weights to DRAM (blowing `24 MiB` L2 20× over) while TCs sit idle, then runs non-TMA `Sm80` grouped GEMM while Hadamard/trellis ALU sits idle. |
| **FA2 Prefill Attention** (`llmp.flash_attn_ext.fa2`) | `80.5–86 TF` (**81–86%** of 100 TF) | **Idle** (`cp.async`) | High (`81–86%`) | Mask ballot | Serialized per-warp with MMA | Same warp alternates `Q·K^T` (TC) and `exp2f` (SFU). Only `3%–15%` of 8K prefill FLOPs on SWA/GQA models; material only at `32K–128K` full causal context. |

---

## 3. Five Concrete Findings & Actionable Additions for M3.7 (`W1`–`W6`)

### Finding 1 (For M3.7 `W1`) — MoE Prefill Co-Scheduling Across NVFP4, GGUF (`MXFP4`/MMQ), and EXL3 (`7%–34%` → `35%–60%+` Tier Peak)

1. **NVFP4 W4A4 Grouped MoE (`src/kernels/ggml/moe_cutlass.cu`):**
   - **Idle-unit root cause:** `moe_cutlass.cu:44-60` hardcodes `Tile = cute::Shape<_128, _128, _256>` with `LinearCombination<bfloat16_t>`. At `chunk = 4096` across `128–512` experts (`M_e = 16..80` tokens/expert), `BM = 128` wastes `37%–87%` of Tensor Core cycles on padded zeros, and Consumer Warp Group B's CUDA/SFU cores write plain BF16 out to DRAM instead of computing the activation and next quantization in-flight.
   - **M3.7 `W1` action:**
     - Add an adaptive `BM = 64` (`64×128×256` Ping-Pong / Cooperative TMA block-scaled collective, or custom persistent PTX `m16n8k64` tile-list kernel for `M_e < 64`) alongside `BM = 128` for heavy experts.
     - Fuse **`SwiGLU` / `ReLU²` (on SFU) + dynamic per-16 `NVFP4` scale-atom quantization (on CUDA + `cvt` pipes) directly into Consumer Warp Group B's epilogue** of the `gate_up` grouped GEMM (requiring paired/interleaved `[gate | up]` expert weight layout at import per `D-113`), so `down_proj` immediately consumes scale-atom `NVFP4` activations with zero intermediate BF16 DRAM scatter/read or separate quantize launch.
2. **GGUF `MXFP4` & `NVFP4` MoE Unlock (`src/kernels/ggml/mul_mat_q.cu`, `src/kernels/ggml/validate_ext.cc`):**
   - **Idle-unit root cause:** `validate_ext.cc:304,320,494` explicitly rejects `GGML_TYPE_MXFP4` and `GGML_TYPE_NVFP4` from `CheckMulMatIdQCompact` (`T07`), `CheckMulMatIdQPair` (`T04`), and `GluPair` (`T09`), and `mul_mat_q.cu:197-207` defaults `MXFP4` to `GGML_PREC_Q8` (software unpack to INT8 `s8×s8` instead of Blackwell's hardware `.kind::mxf8f6f4.block_scale` `E2M1 × E4M3` Tensor Core instruction) unless `mxfp8_activations` is set.
   - **M3.7 `W1` action:** Enable compact expert-major tile lists (`T07`), shared input quantization (`T04`), and fused `SwiGLU` epilogue write-back (`T09`) for `GGML_TYPE_MXFP4` and `GGML_TYPE_NVFP4` on `sm_121a`, and evaluate lossless/D-126-qualified `E2M1 × E4M3` (`mxf8f6f4`) block-scaled Tensor Core execution for `MXFP4` MoE (`gpt-oss-120b-mxfp4`, `mistral-small-4-119b-mxfp4_moe`, `glm-4.7-flash-mxfp4_moe`).
3. **EXL3 MoE Inline/L2-Resident Unpack + `Sm120` TMA (`src/kernels/exl3/heavy_moe.cu`, `grouped_moe.cu`):**
   - **Idle-unit root cause:** `heavy_moe.cu:26-36` uses CUTLASS 2.x `cutlass::arch::Sm80` (`cp.async`, leaving **TMA 100% idle**) after `reconstruct_had_batch_kernel` materializes up to `512 MiB` of F16 weights in DRAM (leaving **Tensor Cores 100% idle** during Hadamard/trellis reconstruction and evicting GB10's `24 MiB` L2).
   - **M3.7 `W1` action:** Either (a) build a warp-specialized `Sm120` persistent grouped kernel where TMA streams activations + packed trellis slabs into SMEM, an unpack warp group performs codebook lookup + `Hadamard128` on INT32/FP32 cores, and a math warp group runs `mma.sync` concurrently; or (b) cap persistent L2-staged reconstruction slabs to `<= 12 MiB` (staying inside GB10's `24 MiB` L2 with `L2::evict_last`) feeding a CUTLASS 3.x/4.x `Sm120` TMA grouped GEMM with fused SwiGLU epilogue.

---

### Finding 2 (For M3.7 `W4`) — Closing the Inter-GEMM Tensor-Core Blackouts in Dense NVFP4 & GGUF Prefill

- **Idle-unit root cause:** On dense NVFP4 (`400 TF` ceiling; `gemma-4-31b-it-nvfp4` at `116.8 TF = 29%`, `qwen3.8-27b-nvfp4` at `160.6 TF = 40%`) and dense GGUF (`200 TF` ceiling; `31%–44%`), Tensor Cores sit at **0% utilization** during standalone `RMSNorm`, `SwiGLU`/`GeGLU`, `QuantizeFp4`/`quantize_mmq_q8_1`, and unfused `Residual Add` passes. Furthermore, `Residual` in `src/kernels/decode/fp4_gemm.cu:83` uses `Scheduler = void` (non-persistent) and allocates 3 float `ElementC` SMEM stages, shrinking the mainloop TMA pipeline depth.
- **M3.7 `W4` actions:**
  1. Switch `fp4_gemm.cu`'s `Residual` config to `cutlass::gemm::PersistentScheduler` (matching `Plain` with distinct symbol tag if needed to avoid `RE-085`), support `BF16` residual `ElementC` where valid (halving epilogue SMEM carveout and DRAM residual bytes), and lower `MatMulAdd` row thresholds to the measured GB10 crossover across `fp4_gemm`, `fp8_gemm`, and `mxfp8_cutlass`.
  2. Port `XM4`/`nv4bias` fusions to GGUF (`SwiGLU`/`GeGLU` folded into `quantize_mmq_q8_1`, and `MatMulAdd` residual epilogue in `MMQ` tiles).
  3. **Early `PDL` overlap across GEMM tails:** Trigger `cudaTriggerProgrammaticLaunchCompletion` (`griddepcontrol.launch_dependents`) inside persistent GEMMs as soon as a CTA finishes its final K-loop `mma.sync`—*before* the epilogue warp group finishes draining `TMA`/global stores—so the downstream `RMSNorm + Quantize` kernel immediately occupies freed warps/ALU pipes in the GEMM tail shadow.

---

### Finding 3 (Design Guardrail for `W1` / `W4` / `W5`) — GB10 SMEM/Register Occupancy vs. Single-CTA Pipeline Depth

- **Empirical lesson from `c82d2bc3` (reverting `cf04949d` in `decode_affine.cu`):**
  - Pushing a non-warp-specialized `cp.async` + register-unpack + `mma.sync` kernel (`AffineDensePipeKernel` / `AffineGroupedPipeKernel`) to `78–84 KiB` dynamic SMEM (`128×256×64`, 3–4 stages) cut global traffic by `-31.5%` in theory, **but dropped SM occupancy on GB10 (`101 KiB` SMEM/SM) from `2 CTAs/SM` (`<= 48 KiB`) to `1 CTA/SM`**. Without independent producer/unpack/math warp groups inside that single CTA, `__syncthreads()` and unpack ALU bubbles serialized with Tensor Core issue!
- **Rule for M3.7 custom PTX pipelines on GB10 (`sm_121a`):**
  - **Homogeneous-warp `cp.async` + inline-unpack kernels** (where every warp both unpacks and issues `mma.sync`) **must stay `<= 48 KiB` SMEM and `<= 128` registers (`256` threads = `2 CTAs/SM`)** so the SM warp scheduler can overlap CTA 0's INT32/cvt unpack and barrier stalls with CTA 1's Tensor Core `mma.sync` instructions!
  - **`1 CTA/SM` (`49–99 KiB` SMEM)** is justified **only** when the CTA uses true **intra-CTA warp specialization** (e.g., CUTLASS `Sm120` Ping-Pong / Cooperative with `named_barrier`s: dedicated TMA/unpack producer warps + 2 alternating MMA/epilogue consumer warp groups) so Tensor Core utilization exceeds `70%+` within a single resident CTA.

---

### Finding 4 (For M3.7 `W6`) — Cross-Branch Concurrent Stream Overlap & Long-Context `FA3` Ping-Pong

1. **Cross-component heterogeneous stream overlap (high ROI on hybrid/MoE models):**
   - In hybrid/MoE layers (DeepSeek V4, Qwen3.8 Flash Next, Nemotron Mamba-2 + MoE, Gemma 4 PLE), **ALU/LSU/SFU-bound branches** (`router + top-k/histogram`, `Mamba-2 / GDN recurrent scans`, `PLE`, `KV cache quantize/write`) are data-independent of **Tensor-Core-bound branches** (`shared_expert` dense GEMMs, or `o_proj` vs state commit).
   - Scheduling the ALU/state branch on a concurrent graph lane (`AssignLanes`) alongside the Tensor-Core branch lets GB10's warp schedulers dual-issue/interleave ALU and memory instructions into Tensor Core math-pipe shadows whenever either grid under-fills 48 SMs.
2. **Attention `Tensor Core` + `SFU` (`MUFU.EX2`) Ping-Pong (`FA3`-style warp specialization — scope-bounded ROI):**
   - Inside `llmp.flash_attn_ext.fa2`, each warp runs `Q·K^T` (Tensor Cores) and online softmax `exp2f` (`SFU`) sequentially. Overlapping Warp Group A's `SFU` `exp2f` with Warp Group B's `Tensor Core` `MMA` + `TMA` KV loads can push attention from `82–86 TFLOPS` toward `~95 TFLOPS`.
   - **Priority guidance:** At `8K` context, attention accounts for only **`3%–15%` of prefill FLOPs** on most GQA/SWA models (`1.6 / 52.8 GF/tok` on Qwen3.8-27B; `10.7 / 149.7 GF/tok` on Llama-3.3-70B), so `85% → 95%` yields `<1%` end-to-end at 8K. Prioritize `W1` and `W4` first; revisit `FA3`-style SFU/TC overlap only for **`32K–128K` full-causal prefill** (or high-attention-ratio models like `glm-4.7-flash` where attention is `35%` of 8K FLOPs).

---

### Finding 5 (For M3.7 `W5` & Portability) — `ncu` Pipe-Overlap Telemetry & `sm_120` Consumer Blackwell Note

1. **Standardized non-timed `ncu` pipe-overlap counters for M3.7 (`W1`–`W5`):**
   When profiling any prefill or Band-C kernel in M3.7 (outside timed `--gpu` runs), capture these exact hardware duty-cycle counters to prove whether SM units are genuinely overlapping:
   - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` (Tensor Core duty cycle)
   - `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed` & `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed` (INT32 unpack / FP32 epilogue duty cycle)
   - `sm__pipe_xu_cycles_active.avg.pct_of_peak_sustained_elapsed` (SFU `ex2`/`tanh` duty cycle)
   - `smsp__warp_issue_stalled_math_pipe_throttle.avg.pct_of_peak_sustained_active` vs `stalled_long_scoreboard` vs `stalled_barrier`
   - `dram__bytes.sum.per_second` & `lts__t_sectors_srcunit_tex_op_read.sum` (L2 thrashing check)
2. **Portability note for consumer GeForce Blackwell (`sm_120` RTX 50-series vs. `sm_121` GB10):**
   - On `GB10` (`sm_121`) and workstation `RTX PRO` Blackwell, plain `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` runs at full `1.0×` FP8 Tensor Core rate. On **consumer GeForce `sm_120`** (RTX 5070 Ti / 5080 / 5090), silicon enforces a `0.5×` rate cap on plain FP8→FP32 MMA, **whereas block-scaled `.kind::mxf8f6f4.block_scale.scale_vec::1X...ue8m0` with unity scale `0x7F` (`1.0`) runs unthrottled at full `2.0×` (`~1.99×` measured) with 0-ULP identical FP32 sums** (tracked in `TensorFold#5651` / LeanSonic). Worth recording in `docs/portability.md` if `llmp` adds `sm_120a` consumer-GPU FP8 targets later.

---

## 4. Suggested `docs/plan.md` Integration Map for M3.7

- **M3.7 Entry paragraph:** Link `[gb10-sm-unit-overlap-m37-2026-11-29.md](experiments/m35-perf-audit/gb10-sm-unit-overlap-m37-2026-11-29.md)` beside `gb10-roofline-baseline-2026-11-28.md` as the SM unit-utilization & occupancy guardrail reference.
- **Under `W1` (Persistent grouped-GEMM MoE prefill):**
  - Adaptive `BM=64` vs `BM=128` TMA tiles + Ping-Pong epilogue `SwiGLU`/`ReLU²` + dynamic `NVFP4` scale-atom quantization in `moe_cutlass.cu` (eliminating inter-GEMM BF16 scatter & quantize passes).
  - Lift `validate_ext.cc:304,320,494` exclusions so GGUF `MXFP4`/`NVFP4` MoE gets compact expert tile lists (`T07`), paired input prep (`T04`), fused GLU epilogue (`T09`), and Blackwell `mxf8f6f4` block-scaled MMA.
  - Replace EXL3 MoE's two-pass `512 MiB` DRAM `reconstruct_had_batch` + CUTLASS 2.x `Sm80` grouped GEMM (`heavy_moe.cu`) with warp-specialized `Sm120` TMA + inline/L2-resident (`<= 12 MiB`) trellis+Hadamard unpack overlapped with `mma.sync`.
  - Enforce the GB10 `2 CTAs/SM` (`<= 48 KiB` SMEM, `<= 128` regs) occupancy rule on homogeneous-warp unpack+MMA pipes unless true intra-CTA warp specialization (`named_barrier` Ping-Pong) is used (`c82d2bc3` lesson).
- **Under `W4` (Dense NVFP4 & GGUF prefill compute utilization):**
  - Persistent `Residual` (`ElementC` float/BF16) in `fp4_gemm.cu`, GGUF `SwiGLU`+`quantize_mmq_q8_1` + `MMQ` `MatMulAdd` epilogue fusion, and early `PDL` (`cudaTriggerProgrammaticLaunchCompletion` right after final K-loop MMA) to overlap GEMM epilogue store drain with next-layer `RMSNorm + Quantize`.
- **Under `W5` (`ncu` hardware-counter audits):**
  - Capture the 5 SM pipe-overlap duty-cycle counters (`pipe_tensor`, `pipe_alu`, `pipe_fma`, `pipe_xu`, stall breakdown) on representative prefill & Band-C kernels.
- **Under `W6` (Cross-component PDL/stream overlap):**
  - Concurrent graph lanes overlapping ALU/state subgraphs (MoE router/sort, Mamba-2/GDN scans, PLE, KV quant) with `shared_expert` / `o_proj` Tensor Core GEMMs; scope `FA3`-style SFU+TC Ping-Pong attention strictly to `32K–128K` full-causal prefill where attention FLOP share warrants it.
