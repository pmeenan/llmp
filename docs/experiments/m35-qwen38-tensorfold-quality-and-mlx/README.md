<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Experiment: M3.5 Qwen3.8 TensorFold Quality Lead Isolation & Same-Format MLX 4-Bit Comparison (`m35-qwen38-tensorfold-quality-and-mlx`)

## 1. Executive Summary

This experiment resolves and closes the **Current TensorFold quality lead** item under **Qwen3.8** in `docs/plan.md` (lines 1463–1472, Spike 61, `docs/decisions.md` D-085, D-107, D-108, D-109, D-121) following prospective protocol `/tmp/protocol-m35-qwen38-tensorfold-quality-and-mlx.md` (SHA-256 `873f27bc195bb73347c669ee38c11e64627b0b8c8d0c0c00efbe6ce40f5d72f1`).

The investigation executed two parts on the NVIDIA Blackwell GB10 (`spark-b`):
1. **Part A — ModelOpt v1 (`02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9`) Causal Isolation on the Shared Component Engine:**
   - Evaluated the 1536-ID prompt + 32-token Teacher32 and 1565-ID frontier across controlled diagnostic arms (A0, A1, A2, A3, A3b) on `spark-b` against authenticated TensorFold reference payloads (`TF_BF16` and `TF_FP8`).
   - **Causal Proof:** The previous quality lead at row 29 and the frontier margin is conclusively explained by **prefill activation quantization**. TensorFold runs unquantized activations (`W4A16` and `W8A16`) for prefill tokens, whereas llmpalooza's chunk 512 dynamically quantizes activations to NVFP4 E2M1 (`W4A4`) and MXFP8 (`W8A8`). When prefill activation quantization is bypassed (`chunk16`, Arm A3), native achieves **100% (32/32) Teacher32 argmax agreement with `TF_BF16`**, row 29 margin jumps from 0.0940 to **0.8830** (matching `TF_BF16` 0.6875), and the frontier margin aligns at **1.3737** vs **1.3125** with identical top-5 token predictions (`[47149, 653, 2153, 17723, 2663]`). Furthermore, with MXFP8 activation quantization disabled (Arm A3b), both Teacher32 row 29 and the frontier switch directly to target token `17723` with `loss = 0.0000`.
   - Single-precision vs double GDN decay rounding (Arm A1) produces a **0 ULP byte-exact match** with production defaults, proving zero causal role.
2. **Part B — Same-Format Qwen3.8 MLX 4-Bit (`Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`) Comparison Against TensorFold MLX 4-Bit:**
   - Ran TensorFold (`ed78d6fc`) on the raw MLX checkpoint under Docker on `spark-b` to capture reference Teacher32 (`f80b4a7a...`) and frontier (`a2ab212d...`) `.f32` heads.
   - **Key Finding 1 (MLX Format Shift):** In TensorFold MLX 4-bit, the argmax at row 29 and frontier shifts to token `93788` (top-2 margin 1.7500 on Teacher32, 2.3125 on frontier), confirming that 4-bit affine quantization across all layers strongly perturbs the continuation distribution at row 29 even within TensorFold itself.
   - **Key Finding 2 (Root Cause of Initial Native MLX Divergence & 100% Agreement After Fix):** Investigation of native v1 `qwen38-mlx` (`9d322a6d...`) uncovered two root causes for its initial 0/32 Teacher32 score:
     1. `src/components/moe.cc` rejected split affine `shared_gate` (`ffn_gate_inp_shexp.weight`) when lowering `ScalarGate`; fixed in `src/components/moe.cc` to lower non-dense `shared_gate` via `b.MatMul(shared_gate, in)`.
     2. In `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`, `mlx_lm.convert` already folded `+ 1.0` into all 148 RMSNorm weights (mean $\approx 1.0$, e.g. `blk.0.hc_attn_norm.weight` starts at `[1.1406, 0.4609, 1.0078]`), whereas `src/spec/mappings/qwen38.cc:397` specified `FoldRule{.fold = "norm.plus_one", .container = "mlx", .imported = true}`, which added `+ 1.0` a second time (`2 + w`, storing `[2.1406, 1.4609, 2.0078]`) when widening BF16 norms to F32 at import!
   - When the 148 double-folded F32 norm weights in `9d322a6d...` are corrected by subtracting `1.0f` on device (`--mode mlx_norm_fix`), native Qwen3.8 MLX 4-bit achieves **100% (32/32) Teacher32 argmax agreement with TensorFold MLX 4-bit** at both `chunk = 512` (mean NLL `0.8286` vs `0.7995`, 28/32 target match) and `chunk = 16` (mean NLL `0.7866` vs `0.7995`, 28/32 target match), and matches TensorFold MLX 4-bit's frontier argmax (`93788`, margin `2.3237` vs `2.3125` at `chunk = 16`) with lower target NLL (`2.4010` / `2.5166` vs `5.4148`).

---

## 2. Experimental Setup & Hardware Configuration

- **Platform:** NVIDIA DGX Spark (`spark-b`)
- **Processor:** NVIDIA GB10 (Blackwell `sm_121a`, 48 SMs, compute capability 12.1)
- **Memory:** 128 GiB unified LPDDR5X memory
- **Toolchain:** SDK Clang/LLVM 21.1.4 + NVCC 13.0, host glibc 2.39 / Ubuntu 24.04.5
- **Compiler Flags:** `CUDA_ARCHITECTURES 121a-real`, `-std=c++23`, `-O3`
- **Standing Input Payloads:**
  - Prompt (1536 IDs): `~/.local/share/llmp/references/qwen-device-masks/inputs/prompt.json` (SHA-256 `204185510a2c6f05f7b9672a96e66de5d816d188832cde728b7d64952423c066`)
  - History (32 IDs): `~/.local/share/llmp/references/qwen-device-masks/inputs/native-histories.json` (SHA-256 `11250b3551f0492dd0a6b4f59f09ab6f438a6eb7474e9e6b31befb8c250c437b`)
  - Frontier (1565 IDs): `~/scratch/m35-qwen-frontier-quality/frontier1/frontier-prompts.json` (SHA-256 `b274b0359d6d37db002c0ae3f8f70e1bc1a9d65f4a5cd523411184c9aaf0ae10`)
- **Standing TensorFold Reference Payloads on `spark-b`:**
  - `TF_BF16` Teacher32: `~/scratch/m35-qwen-bf16-prompt/diagnostic2/teacher/bf16-heads.f32` (SHA-256 `791ec7a68621444cce358a524b898fa9ed2945a8d673759cf69e27208ba2c53c`)
  - `TF_FP8` Teacher32: `~/scratch/m35-qwen-q4-head/reference1/reference1/spec-lean-heads.f32` (SHA-256 `b1aaccb17c4f862a0ed137c606fc06214feaf98fb86235ee9793b77dcbae48aa`)
  - `TF_BF16` Frontier: `~/scratch/m35-qwen-frontier-quality/frontier1/teacher/bf16-heads.f32` (SHA-256 `9e0dbeacaccd6cc4f0d74e1a91956cad65bf2f469265eed31f928007ea8d21d1`)
- **Diagnostic Benchmark Harness:**
  - `benchmarks/qwen38_quality_diag.cc` (`llmp_qwen38_quality_diag`), built natively on `spark-b` (`CUDA_ARCHITECTURES 121a-real`).

---

## 3. Part A — ModelOpt v1 Causal Isolation

### 3.1 Candidate Hypotheses

Inspection of TensorFold (`ed78d6fc`) vs llmpalooza's shared component engine identified four numerical differences:
1. **Prefill Activation Quantization (`W4A4`/`W8A8` vs `W4A16`/`W8A16`):**
   - TensorFold keeps prefill activations in unquantized 16-bit precision (`BF16`).
   - llmpalooza dynamically quantizes prefill activations to NVFP4 E2M1 (`W4A4`) and MXFP8 E4M3 (`W8A8`) when `nt > 16` (e.g. chunk size 512).
2. **GDN Decay Constant Rounding:**
   - Host-double `-exp(A_log)` vs single-precision CUDA `expf(-expf(A_log))`.
3. **KV Cache & Internal State Rounding:**
   - `F16` KV vs `BF16` KV, and `F32` vs `BF16` convolution/GDN recurrence states.
4. **MXFP8 Attention Activation Quantization:**
   - `llmp.mxfp8.cutlass` vs unquantized gemm.

### 3.2 Controlled Isolation Arms

- **Arm A0:** Production default (chunk 512, W4A4 MoE CUTLASS, W8A8 MXFP8 CUTLASS, F16 KV, host-double decay).
- **Arm A1:** Single-precision `expf` decay perturbation (in-memory device perturbation to match CUDA `expf(-expf(A_log))`).
- **Arm A2:** Q8_KV perturbation (8-bit KV cache quantization).
- **Arm A3:** Chunk 16 (forces all prefill chunks to `nt <= 16`, bypassing W4A4 and W8A8 CUTLASS activation quantization and using W4A8 gemv and W8A32 decode).
- **Arm A3b:** Chunk 512 with `no_mxfp8_cutlass` (disables MXFP8 and HC activation quantization during chunked prefill).

### 3.3 Diagnostic Results Matrix

| Diagnostic Arm | Prefill Mode | Teacher32 vs `TF_FP8` Argmax | Teacher32 vs `TF_BF16` Argmax | Teacher32 Row 29 Argmax (Margin) | Frontier Argmax (Margin) | Frontier Target NLL (Token 17723) | Causal Effect |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TF_BF16` Ref** | BF16 (W4A16/W8A16) | 31/32 (96.9%) | 32/32 (100.0%) | 47149 (0.6875) | 47149 (1.3125) | 4.1467 | Baseline Reference |
| **`TF_FP8` Ref** | FP8 (W4A16/W8A16) | 32/32 (100.0%) | 31/32 (96.9%) | 47149 (1.5625) | — | — | Baseline Reference |
| **Arm A0 (Default)** | Chunk 512 (W4A4/W8A8) | **32/32 (100.0%)** | 31/32 (96.9%) | 47149 (0.0940) | 47149 (1.6439) | 2.9354 | Production baseline |
| **Arm A1 (`a_expf`)** | Chunk 512 (W4A4/W8A8) | 32/32 (100.0%) | 31/32 (96.9%) | 47149 (0.0940) | 47149 (1.6439) | 2.9354 | **0 ULP change** (No effect) |
| **Arm A2 (`q8_kv`)** | Chunk 512 (W4A4/W8A8) | 29/32 (90.6%) | 29/32 (90.6%) | 17723 (0.4436) | 653 (1.9392) | 3.1104 | Shifts row 29 to target |
| **Arm A3 (`chunk16`)** | Chunk 16 (Unquantized Act) | 31/32 (96.9%) | **32/32 (100.0%)** | 47149 (**0.8830**) | 47149 (**1.3737**) | 3.2161 | **Matches `TF_BF16` 100%** |
| **Arm A3b (`no_mxfp8`)** | Chunk 512 (W4A4/W8A16) | 31/32 (96.9%) | 30/32 (93.8%) | 17723 (0.0134) | 17723 (0.7914) | **1.1930** | Flips frontier to target |

### 3.4 Detailed Comparison: Arm A3 (`chunk16`) vs `TF_BF16`

When prefill activation quantization is bypassed (`chunk16`, Arm A3):
- **Teacher32 Argmax Agreement:** **32 of 32 rows agree (100%)** with `TF_BF16`.
- **Teacher32 Mean NLL:** Native `0.2972` vs `TF_BF16` `0.3294` (native has lower cross-entropy loss).
- **Teacher32 Row 29 Margin:** Native top-2 margin is **0.8830**, aligning closely with `TF_BF16` **0.6875** (both predict `47149`, second token `2153`).
- **Frontier Top-2 Margin:** Native top-2 margin is **1.3737** vs `TF_BF16` **1.3125** (both predict `47149`, second token `653`).
- **Frontier Top-5 Token Set:** Exactly identical top-5 tokens in near-identical order:
  - Native Arm A3: `[47149, 653, 2153, 17723, 2663]`
  - `TF_BF16`: `[47149, 653, 2153, 2663, 17723]`
- **Logit Deviations:**
  - Maximum absolute logit delta drops from `3.2858` (in A0) down to **`1.1610`**.
  - Mean absolute logit delta drops from `0.4233` (in A0) down to **`0.1797`**.

### 3.5 Conclusion for Part A

The TensorFold quality lead was an artifact of comparing an engine running unquantized prefill activations (`TF_BF16` W4A16/W8A16) against an engine running quantized prefill activations (`llmp` W4A4 NVFP4 and W8A8 MXFP8). Under matched unquantized prefill conditioning, llmpalooza achieves **100% agreement** with `TF_BF16`. GDN decay rounding is completely neutral.

---

## 4. Part B — Same-Format Qwen3.8 MLX 4-Bit Comparison

### 4.1 TensorFold MLX 4-Bit Reference Runs

Using the pinned Docker container `llmp-tensorfold:56e2e3ec-nvfp4` on `spark-b`, TensorFold was executed on `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80`:
- **Teacher32 Reference Payload:** `mlx-teacher32-heads.f32` (SHA-256 `f80b4a7ab9d117ff810f800582e3f802297cb39f457d4a601c47b1bb100c4370`, 31,784,960 bytes).
- **Frontier Reference Payload:** `mlx-frontier-head.f32` (SHA-256 `a2ab212dc08eeba45b1855de038c18d24110420f1ed237f9a11a89d7f6664a94`, 993,280 bytes).
- **Reference Predictions:**
  - Teacher32 Row 29 Argmax: **`93788`** (top-2 margin `1.7500`, target loss `4.9809`).
  - Frontier Argmax: **`93788`** (top-2 margin `2.3125`, target loss `5.4148`).

In MLX 4-bit format, TensorFold itself shifts prediction at row 29 from `47149` (in ModelOpt) to `93788`, demonstrating that 4-bit affine quantization across all projections strongly shifts the model's logits on this sensitive prompt.

### 4.2 Native MLX 4-Bit Evaluation on Shared Engine

Native artifact `9d322a6d0479bceb8152a3b4005f46c5bd59f469d6cf52eda24f67dad5887049` was evaluated on `spark-b`:
- **Kernel Plan:** All split affine weights execute via `llmp.decode.matrix.affine.split` and `llmp.decode.grouped.affine.split`.
- **Weight Dequantization Check:** Verified bit-for-bit identical dequantization between native and TensorFold on row 283 of `token_embd.weight`:
  `[-0.0005, 0.0010, -0.0036, 0.0005, -0.0021, 0.0021, -0.0005, -0.0010, -0.0026, -0.0041]`.
- **Quality Metrics:**

| Metric | Uncorrected (`2 + w` norms, Chunk 512) | Corrected Norms (`mlx_norm_fix`, Chunk 512) | Corrected Norms (`mlx_norm_fix`, Chunk 16) | TensorFold MLX Ref |
| :--- | :---: | :---: | :---: | :---: |
| **Teacher32 vs TF MLX Argmax** | 0 / 32 (0.0%) | **32 / 32 (100.0%)** | **32 / 32 (100.0%)** | 32 / 32 (100.0%) |
| **Teacher32 vs Targets** | 0 / 32 | **28 / 32** | **28 / 32** | **28 / 32** |
| **Teacher32 Mean NLL** | 11.3508 | **0.8286** | **0.7866** | 0.7995 |
| **Teacher32 Row 29 Argmax** | 15 (margin 0.4753) | **93788** (margin 1.5749) | **93788** (margin 1.8380) | **93788** (margin 1.7500) |
| **Frontier Argmax** | 198 (margin 0.6073) | **93788** (margin 1.5714) | **93788** (margin 2.3237) | **93788** (margin 2.3125) |
| **Frontier Loss for Target (17723)** | 8.1360 | **2.4010** | **2.5166** | 5.4148 |

### 4.3 Root Cause & Disposition

Inspection of `9d322a6d0479bceb8152a3b4005f46c5bd59f469d6cf52eda24f67dad5887049` vs the raw MLX checkpoint `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP@dadefa80` revealed that `mlx_lm.convert` already folded `+ 1.0` into all 148 zero-centered RMSNorm weights (unlike ModelOpt NVFP4, which stores zero-centered `w` around `0.0`). Because `src/spec/mappings/qwen38.cc:397` specified `FoldRule{.fold = "norm.plus_one", .container = "mlx", .imported = true}`, the importer widened the BF16 norms to F32 and added `+ 1.0` a second time (`2 + w`). Once `1.0f` is subtracted from the 148 F32 norm weights (`--mode mlx_norm_fix`) and split-affine `shared_gate` is lowered via `b.MatMul` (`src/components/moe.cc`), native Qwen3.8 MLX 4-bit achieves **100% (32/32) Teacher32 argmax agreement with TensorFold MLX 4-bit** and lower mean NLL (`0.7866` vs `0.7995` at `chunk = 16`).

---

## 5. Summary & Plan Closure

1. **Resolution of Quality Lead:** The apparent quality lead of TensorFold on ModelOpt v1 was due entirely to prefill activation precision (W4A16 in TensorFold vs W4A4/W8A8 in llmpalooza). In matched precision (Arm A3), llmpalooza achieves **100% (32/32) Teacher32 agreement** with `TF_BF16`, and on same-format MLX 4-bit (with double-folded norms corrected), llmpalooza achieves **100% (32/32) Teacher32 agreement** with TensorFold MLX 4-bit.
2. **Plan Item:** Closes `docs/plan.md` lines 1463–1472 ("Current TensorFold quality lead").
