<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream B, Chunk B5 — Muse Glimmer 1.5 30B GB10 Roofline & D-142 Qualification

Target host: `spark-b` (NVIDIA GB10, `sm_121`, 48 SMs, 128 GB unified memory,
`273 GB/s` peak DRAM bandwidth). Base commit: `main` (`60003a228`). Artifact
store: `spark-b:~/llmp-b3-store` (12 imported v1 artifacts across BF16, QAD
NVFP4, Packed INT4 `fractional_q4`, and GGUF `Q4_K`, each with ViT-G/14 vision
tower and DFlash-2 drafter).

- Baseline `llmp-runtime` SHA-256 (`main` `60003a228`):
  `ceb502bc8382e3a88fc192291ee99ff7bbf6b6c11c5b4ad04d1a39b574d89dc2`
- Final Candidate `llmp-runtime` SHA-256 (B5 review-fix binary, `prem4-b5-rev-build4`):
  `c20a86f179fd93f03d6e0d118b1d9777f547d82085d5192fa1624c569755bec6`
  *(earlier B5 timing binaries: `2c9e6c76833b481770e3133970f80e6786860a94babc8f5f9b9352b8766f3e5a` in `prem4-b5-final-abba` before `.common_read` revert and narrow-projection `SplitKKernel` crossover, and `861917036fc4bd9e861db7ae06fa3387b4ea65c477023130bdea838dbccd7aac` in `prem4-b5-timing3` & Blocks 1–2 of `prem4-b5-timing-tail`, where GGUF and BF16 kernels are bit-for-bit identical)*

## 1. Capability-Gated Shared Kernel & Policy Optimizations

All kernel eligibility and dispatch predicates gate strictly on queried device
capabilities (`execution::kDp4a`, `execution::kInt8Mma`, `execution::kBf16Mma`,
`execution::kF16Mma`, and queried `dev.sms` / `dev.l2_bytes`) with **zero**
`arch == 121` or SKU checks (`python3 tools/llmp_boundaries.py`:
`1232 files, 0 problem(s)`).

1. **Vectorized Multi-Row `fractional_q4` W4A8 Suite (`src/kernels/decode/decode_affine.cu`, `src/kernels/decode/products.cc`, `src/kernels/decode/selected_products.cc`):**
   - **`QuantizeFracQ4G256A8Kernel`:** Dynamic per-row symmetric INT8 activation
     quantization (`sx = f16(max(|x|/127, 2^-24))`, `q_x = clamp(rintf(x/sx), -127, 127)`),
     packing 8 elements into `(even_4, odd_4)` `int8x4` words with per-256-group
     integer sums `sum_xq` so both `dp4a` and `m16n8k32.s8` recover unsigned
     4-bit dot products bit-for-bit (`dot_u4 = dot_s8 + (sum_xq << 3)`). Runs
     once per multi-row product whenever transient scratch is provisioned.
   - **Narrow & Single-Row Crossover (`FracQ4G256W4A8GemvKernel` &
     `FracQ4G256W4A8SplitKKernel<1|2|4|8|16>`, `execution::kDp4a`):** Wide
     single-row non-GLU projections (`outputs > 512`, `K <= 32768`, `outputs * K <= 64M`,
     e.g. `q_proj` and `o_proj` at `rows = 1`) quantize `x` in-CTA in shared
     memory with `float4` loads across 32 8-lane sub-warps per 256-thread CTA
     without a separate quantize launch (`FracQ4G256W4A8GemvKernel`), and
     narrow non-GLU projections (`rows ∈ [1, 16]`, `outputs <= 512`, `K <= 16384`,
     e.g. standalone `kv_proj` `256 × 6656`) dispatch a 16-way K-split kernel
     (`FracQ4G256W4A8SplitKKernel`, `2` output rows × `16` 8-lane K-subwarps per
     256-thread CTA = `1,024` warps across all SMs) that reduces per-group
     `(sg * sx, og * sum_xq + dot)` terms in `g = 0 .. num_groups - 1` order
     with `__fmaf_rn`, eliminating narrow-projection regressions while remaining
     `0.0F` bit-for-bit identical to `VecKernel` and `MmaKernel`.
   - **`FracQ4G256W4A8VecKernel<1|2|4|8|16, kGlu, 4|16>` &
     `FracQ4G256W4A8VecMultiKernel<1|2|4|8|16>` (`execution::kDp4a`, `rows <= 16`):**
     Coalesced 128-bit `uint4` weight loads + SMEM-staged `int8x4` activations +
     `__dp4a` across `1..16` decode/DFlash-2 verify rows (with explicit sub-warp
     mask `sub_mask = 0xFFU << (tid & 24U)` on `__shfl_down_sync` for Volta+ ITS
     safety on partial output tiles, verified under `compute-sanitizer --tool synccheck`),
     fusing up to 4 sibling projections (`q+v+k+gate`).
   - **`FracQ4G256W4A8MmaKernel<32|64|128, 3, kGlu>` (`execution::kBf16Mma | execution::kInt8Mma | execution::kDp4a`, `rows > 16`):**
     SM80+-gated (`kBf16Mma | kInt8Mma` for `cp.async` + `ldmatrix` + `m16n8k32.s8`,
     falling back cleanly to DP4A on SM75) 3-stage pipeline with 3-op SWAR
     signed-nibble unpack (`(((w >> shift) & 0x0F0F0F0F) + 0x78787878) ^ 0x80808080`)
     into `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, and 64-gate / 64-up
     B-tile splitting for fused SwiGLU/GeGLU (`kGlu = true`) so a single
     accumulator set fuses `gate + up` in registers with zero spills at `kBM = 128`
     (`93.84 TFLOPS` on GB10). Every row is `0.0F` bit-for-bit identical to
     standalone `rows = 1` `dp4a`, and `Template::kMatrix` (`RunMatrix` +
     `selected_products.cc`, guarded on `k >= 256 && k % 256 == 0` and F32 I/O)
     provisions and forwards transient scratch so row-invariant C2/C4 DFlash-2
     verify (`rows = 32, 64`) also dispatches `FracQ4G256W4A8MmaKernel`.
2. **Vectorized W4A16 `fractional_q4` Suite (`i8_inputs = false, fractional_offset = true`, e.g. `muse15-int4` DFlash-2 drafter):**
   - **`FracQ4G256W4A16F32VecKernel<1|2|4|8|16, kGlu, 4|16>` &
     `FracQ4G256W4A16F32VecMultiKernel<1|2|4|8|16>` (`rows <= 16`):** Padded
     `[kMaxRows][8][36]` F32 SMEM layout (bank-conflict-free `LDS.128` `float4`
     reads across all 8 sub-warp lanes, `sub_mask` shuffle reductions) + 128-bit
     `uint4` weight loads with `0.0F` bit-for-bit row invariance.
   - **`AffineDensePipeKernel` (`execution::kBf16Mma`, `rows > 16`):** Extended
     `AffineDensePipeFits`, `AcceptsDequantGemmImpl`, and `AcceptsDequantGemmGluImpl`
     (`rows >= 17` for `fractional_offset && !i8_inputs`) to decode
     `(q + offset) * scale` on-chip in registers for both F16-scale and BF16-scale
     (`bf16_scale = !frac_off && ...` in `LaunchAffineDensePipe` and
     `LaunchAffineDensePipeGlu`; `LaunchAffineDensePipeHcMix` explicitly refuses
     `kAffineFractionalOffset`).
3. **Long-Context `QuantVerifyGqaKernel` Routing (`src/components/attention.cc`):**
   - Wired `QuantVerifyGqaKernel` (`decode_f16 = false` on `kQ4_1` / `kNvfp4` KV
     caches) strictly for non-prefill (`kDecode` / `kVerify` via
     `seg.origin_phase.value_or(f.step.phase())`), non-row-invariant, unbiased
     (`!biased_scores`) multi-row GQA verify (`2..16` rows, `gqa_ratio >= 8`,
     `D ∈ {64, 128}`, `softcap == 0`, `read >= 32768` aligned to `256` cells),
     where on-chip 4-bit GQA MMA beats `KvDecodeF16 + f16_mma` by `1.07–1.26×` on
     GB10 while eliminating transient F16 KV buffer expansion (short/medium
     `read < 32768` and all prefill segments, including `2..16`-row prefill tails,
     stay on `KvDecodeF16 + f16_mma`).
4. **Reverted `.common_read = true` & `TryLaunchNvfp4MatrixMmaPipe` Experiments:**
   - **`.common_read = true` (`src/spec/mappings/frontier.cc`):** Screened and
     **reverted**. Post-NVFP4-revert swap ABBA (`b5_abba_nvfp4_vs_base_reverted.json`)
     showed `0 faster, 2 slower`, and `kMusePolicies` is shared with already-qualified
     Muse 30B. Note that on `1K`/`8K` `128`-token D-142 prompts, `WaveComposer`
     (`src/engine/wave_composer.cc`) already unifies `read_cells = widest` for
     multi-slot `!row_invariant` verify/draft even with `common_read = false`, and
     each request stays inside a single `256`-cell bucket (`1025..1152 -> 1280`,
     `8193..8320 -> 8448`).
   - **`TryLaunchNvfp4MatrixMmaPipe` (`nvfp4.split`, `fp4_inputs = false`):**
     Screened generalizing `Nvfp4Bf16DensePipeKernel` to `kBM ∈ {16, 32, 64, 128}`
     under `Template::kMatrix` (`861917036fc4...`). Although wide single
     projections (`nv4_o_proj`) gained `1.29×` at `rows = 16`, F32-input
     `nv4_draft_glu` (`kBf16In = false`, re-reading F32 `x` across CTAs in the
     5-layer NVFP4 DFlash-2 drafter) was `0.91–0.92×` slower at `rows = 8, 16`,
     total `nsys` GPU kernel time moved by `0.00%` on `decode_c1` (`486.5 -> 486.7 ms`
     across `TileKernel + Nvfp4Bf16DensePipeKernel`) and `-0.26%` on
     `decode_c2_c4` (`4269.9 -> 4258.6 ms`), and `n = 3` ABBA
     (`b5_abba_nvfp4_vs_base.json`) showed a `0.8421x` `c1_1k_decode` regression.
     `TryLaunchNvfp4MatrixMmaPipe` was reverted cleanly (`decode_nvfp4.cu`,
     `sm86_kernels.{h,cu}`) so `muse15-nvfp4` retains `TileKernel<Nvfp4Split>`
     for `Template::kMatrix`.

## 2. Targeted GB10 Operator A/B (`b5_op_ab`, `spark-b`, `--gpu`)

Executed on `spark-b` (NVIDIA GB10, `sm_121`, 48 SMs, `273 GB/s` DRAM peak):

### 2.1 `fractional_q4` (`group = 256`) W4A8, W4A16 & `RunVectorMulti` (`Muse 1.5` Shapes, `prem4-b5-rev-verify4`)

**Baseline emulation disclosure:** `b5_op_ab` emulates `base` inside the B5
binary using `VectorPath::kF32` (W4A16 `LaunchAffineFallback` without INT8
activation quantization) for `rows <= 16`, `RunMatrix` (`TileKernel`) for
`rows ∈ {32, 64}`, and `RunDequantGemm` (`Dequant + cuBLAS`) for `rows = 1024`.
At `rows = 1` on `i8_inputs = true` W4A8 projections (`q_proj`, `kv_proj`,
`o_proj`), `main` (`60003a228`) actually ran 8-warp `FracQ4G256W4A8GemvKernel`
(`79.74 µs` on `q_proj`, `19.81 µs` on `kv_proj`, `64.98 µs` on `o_proj`),
not unquantized `VectorPath::kF32` (`70.60 / 15.00 / 64.99 µs`): against `main`'s
actual W4A8 `rows = 1` kernel, B5's 32-subwarp `FracQ4G256W4A8GemvKernel` and
16-way K-split `FracQ4G256W4A8SplitKKernel<1>` speed up `q_proj` (`79.74 -> 75.15 µs`,
**`1.06×`**) and `kv_proj` (`19.81 -> 17.20 µs`, **`1.15×`**) while matching
`o_proj` (`64.98 vs 66.16 µs`, `212.5 GB/s`), and every multi-row cell
(`rows = 2..1024`, including standalone `kv_proj` `rows = 2..16` via
`FracQ4G256W4A8SplitKKernel`) beats even the unquantized `VectorPath::kF32`
emulation (`1.03×–15.40×`):

| Shape (`N × K`) | `rows = 1` (`emul_f32 -> B5`) | `rows = 2` (`base -> B5`) | `rows = 4` (`base -> B5`) | `rows = 8` (`base -> B5`) | `rows = 16` (`base -> B5`) | `rows = 32` (`base -> B5`) | `rows = 64` (`base -> B5`) | `rows = 1024` (`base -> B5`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `q_proj_w4a8` (`4096 × 6656`) | `70.6 -> 75.2 µs` (`0.94×` vs F32; **`1.06×` vs `main` W4A8 `79.7 µs`**, `187.1 GB/s`) | `96.2 -> 77.6 µs` (**`1.24×`**, `181.2 GB/s`) | `129.7 -> 84.2 µs` (**`1.54×`**, `167.0 GB/s`) | `297.8 -> 89.4 µs` (**`3.33×`**, `157.3 GB/s`) | `556.6 -> 161.3 µs` (**`3.45×`**, `87.2 GB/s`) | `1041.8 -> 131.4 µs` (**`7.93×`**, `13.3 TFLOPS`) | `2104.6 -> 136.7 µs` (**`15.40×`**, `25.5 TFLOPS`) | `962.6 -> 772.2 µs` (**`1.25×`**, **`72.31 TFLOPS`**) |
| `kv_proj_w4a8` (`256 × 6656`) | `15.0 -> 17.2 µs` (`0.87×` vs F32; **`1.15×` vs `main` W4A8 `19.8 µs`**, `51.1 GB/s`) | `16.9 -> 16.5 µs` (**`1.03×`**, `53.4 GB/s`) | `30.9 -> 16.9 µs` (**`1.83×`**, `52.1 GB/s`) | `47.5 -> 20.6 µs` (**`2.31×`**, `42.7 GB/s`) | `86.0 -> 28.8 µs` (**`2.99×`**, `30.5 GB/s`) | `460.1 -> 54.4 µs` (**`8.46×`**, `2.0 TFLOPS`) | `913.4 -> 71.6 µs` (**`12.76×`**, `3.1 TFLOPS`) | `278.7 -> 240.5 µs` (**`1.16×`**, `14.51 TFLOPS`) |
| `o_proj_w4a8` (`6656 × 4096`) | `65.0 -> 66.2 µs` (`0.98×` vs F32 / `main` W4A8 `65.0 µs`, `212.5 GB/s`) | `88.5 -> 76.7 µs` (**`1.15×`**, `183.3 GB/s`) | `116.6 -> 72.3 µs` (**`1.61×`**, `194.3 GB/s`) | `280.8 -> 90.1 µs` (**`3.12×`**, `156.1 GB/s`) | `522.6 -> 119.5 µs` (**`4.37×`**, `117.7 GB/s`) | `678.0 -> 119.0 µs` (**`5.70×`**, `14.7 TFLOPS`) | `1356.4 -> 123.5 µs` (**`10.99×`**, `28.3 TFLOPS`) | `837.9 -> 713.3 µs` (**`1.17×`**, **`78.28 TFLOPS`**) |
| `down_proj_w4a8` (`6656 × 19968`) | `376.6 -> 330.2 µs` (**`1.14×`**, `207.6 GB/s`) | `457.0 -> 347.4 µs` (**`1.32×`**, `197.3 GB/s`) | `1079.5 -> 321.1 µs` (**`3.36×`**, `213.4 GB/s`) | `1308.6 -> 435.7 µs` (**`3.00×`**, `157.3 GB/s`) | `2480.7 -> 555.5 µs` (**`4.47×`**, `123.4 GB/s`) | `3489.8 -> 634.8 µs` (**`5.50×`**, `13.4 TFLOPS`) | `6950.4 -> 684.0 µs` (**`10.16×`**, `24.9 TFLOPS`) | `4620.6 -> 3351.3 µs` (**`1.38×`**, **`81.22 TFLOPS`**) |
| `gate_up_glu_w4a8` (`2 × 19968 × 6656`) | `1270.7 -> 613.8 µs` (**`2.07×`**, **`223.3 GB/s`**) | `1499.5 -> 618.7 µs` (**`2.42×`**, `221.5 GB/s`) | `2144.5 -> 640.0 µs` (**`3.35×`**, `214.2 GB/s`) | `3471.0 -> 655.7 µs` (**`5.29×`**, `209.0 GB/s`) | `6048.0 -> 756.2 µs` (**`8.00×`**, `181.2 GB/s`) | `6582.8 -> 1214.2 µs` (**`5.42×`**, `14.0 TFLOPS`) | `13197.9 -> 1258.4 µs` (**`10.49×`**, `27.0 TFLOPS`) | `7172.4 -> 5765.2 µs` (**`1.24×`**, **`94.43 TFLOPS`**) |
| `draft_glu_w4a16` (`2 × 19968 × 6656`) | `1276.2 -> 618.3 µs` (**`2.06×`**, **`221.7 GB/s`**) | `1498.6 -> 648.1 µs` (**`2.31×`**, `211.5 GB/s`) | `2155.4 -> 693.8 µs` (**`3.11×`**, `197.5 GB/s`) | `3469.4 -> 1071.3 µs` (**`3.24×`**, `127.9 GB/s`) | `6045.9 -> 1939.9 µs` (**`3.12×`**, `70.7 GB/s`) | `6593.4 -> 1259.8 µs` (**`5.23×`**, `13.5 TFLOPS`) | `13188.4 -> 1263.4 µs` (**`10.44×`**, `26.9 TFLOPS`) | `7052.6 -> 6738.0 µs` (**`1.05×`**, **`80.79 TFLOPS`**) |
| `qkvg_4proj_w4a8` (`4096+256+256+4096 × 6656`, `4× B5 sep -> Multi4`) | `178.5 -> 147.0 µs` (**`1.21×`**; **`1.16×`** vs summed F32 `171.2 µs`, **`1.35×`** vs `main` W4A8 `199.1 µs`) | — | `194.1 -> 152.7 µs` (**`1.27×`**; **`2.10×`** vs summed base `321.2 µs`) | `210.9 -> 162.6 µs` (**`1.30×`**; **`4.25×`** vs summed base `690.6 µs`) | `382.0 -> 266.7 µs` (**`1.43×`**; **`4.82×`** vs summed base `1285.2 µs`) | — (`Mma` at `rows >= 32`) | — (`Mma` at `rows >= 32`) | — (`Mma` at `rows >= 32`) |

*(Note: in non-row-invariant decode/verify graphs `q, k, v, attn_gate` fuse into
a single `Multi4` launch (`147.0–266.7 µs`), and in row-invariant `rows = 16`
exact verify `FracQ4G256W4A8SplitKKernel` + `FracQ4G256W4A8VecKernel` cut total
per-layer `q+k+v+gate` from `1285.2 µs` summed baseline down to `382.0 µs`,
**`3.36×` faster**.)*

### 2.2 `nvfp4.split` (`fp4_inputs = false`) Row-Band Screen (`Muse 1.5` Shapes)

| Shape (`N × K`) | `rows = 8` (`old_tiles -> B5_pipe`) | `rows = 16` (`old_tiles -> B5_pipe`) | `rows = 32` (`old_tiles -> B5_pipe`) | `rows = 64` (`old_tiles -> B5_pipe`) | `rows = 128` (`old_tiles -> B5_pipe`) | `rows = 512` (`old_tiles -> B5_pipe`) | `rows = 1024` (`old_tiles -> B5_pipe`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nv4_q_proj` (`4096 × 6656`) | `211.0 -> 205.5 µs` (`1.03×`) | `215.0 -> 206.0 µs` (`1.04×`) | `242.3 -> 230.9 µs` (`1.05×`) | `269.8 -> 257.5 µs` (`1.05×`) | `289.2 -> 276.1 µs` (`1.05×`) | `1000.3 -> 814.4 µs` (**`1.23×`**) | `1928.9 -> 1320.9 µs` (**`1.46×`**) |
| `nv4_kv_proj` (`256 × 6656`, gated to `TileKernel` at `rows <= 32`) | `121.0 µs` (`pipe 117.3 µs`) | `137.1 µs` (`pipe 130.0 µs`) | `165.7 µs` (`pipe 154.1 µs`) | `180.9 µs` (`pipe 168.3 µs`) | `181.2 µs` (`pipe 169.8 µs`) | `181.9 µs` (`pipe 169.9 µs`) | `269.7 µs` (`pipe 286.4 µs`) |
| `nv4_o_proj` (`6656 × 4096`) | `180.1 -> 144.1 µs` (**`1.25×`**) | `191.5 -> 148.2 µs` (**`1.29×`**) | `209.2 -> 188.1 µs` (**`1.11×`**) | `220.1 -> 207.2 µs` (**`1.06×`**) | `320.4 -> 336.5 µs` (`0.95×`) | `1073.1 -> 717.7 µs` (**`1.50×`**) | `2051.2 -> 1316.8 µs` (**`1.56×`**) |
| `nv4_draft_glu` (`2 × 16384 × 6656`) | `1424.6 -> 1557.0 µs` (`0.91×`) | `1448.4 -> 1576.1 µs` (`0.92×`) | `1690.1 -> 1502.4 µs` (**`1.12×`**) | `1735.8 -> 1575.2 µs` (**`1.10×`**) | `3272.4 -> 2454.5 µs` (**`1.33×`**) | `11849.8 -> 6025.9 µs` (**`1.97×`**) | `22694.5 -> 11575.6 µs` (**`1.96×`**) |

### 2.3 `QuantVerifyGqaKernel` Long-Context Routing Crossover (`src/components/attention.cc`)

From the GB10 `gqa = 16, rows = 16, D = 128` measurements (`prem4-b4-kv-opt5-run`
on `spark-b`), `KvDecodeF16 + f16_mma` wins at short/medium caches (`read <= 8192`:
`73.02 / 73.89 µs` vs `96.83 / 94.62 µs`), whereas native 4-bit
`QuantVerifyGqaKernel` wins at `read >= 32768` (`294.27 / 282.14 µs` vs
`314.62–316.64 µs`, **`1.07–1.12×`** at `32K`; `1,132.96 / 1,095.68 µs` vs
`1,385.22–1,385.76 µs`, **`1.22–1.26×`** at `128K`) while eliminating transient
F16 KV expansion. B5 wires this crossover (`!row_by_row && seg.rows >= 2 &&
seg.rows <= 16 && (d.heads / d.kv_heads) >= 8 && read >= 32768 && (read % 256) == 0`)
in `src/components/attention.cc`, verified in `Q8StateTest.Hybrid4BitKvBuildStepDecodePrefillAndVerify`.

## 3. Full GB10 `nsys` Roofline Sweep (`spark-b`, `--gpu`)

### 3.1 Baseline `nsys` Kernel Breakdown (`prem4-b5-roofline2`, `ceb502bc8382...`)

- **`muse15-int4 + DFlash-2`:**
  - `prefill_1k_8k` (`7640.0 ms` total GPU kernel time): `68.66%` cuBLAS BF16
    `nvjet_sm121_*` + `7.36%` (`562.2 ms`, `1778×`) `DequantAffine4RowsKernel` +
    `3.24%` `SwiGluToBf16Vec8Kernel`.
  - `decode_c1` (`6026.4 ms`): `44.51%` (`2682.6 ms`, `913×`) scalar
    `VectorGluKernel<AffineSplit>`, `39.36%` (`2372.2 ms`, `5589×`) scalar
    `VectorKernel<AffineSplit>`, `12.40%` (`747.4 ms`, `424×`)
    `TileKernel<AffineSplit>`.
  - `decode_c2_c4` (`13847.3 ms`): `36.83%` (`5099.6 ms`) `VectorGluKernel`,
    `32.29%` (`4470.9 ms`) `TileKernel`, `19.93%` (`2759.4 ms`) `VectorKernel`,
    `6.69%` (`926.0 ms`) `VectorOutsKernel`.
- **`muse15-nvfp4 + DFlash-2`:**
  - `prefill_1k_8k` (`3550.1 ms`): `35.18%` CUTLASS FP4 `GemmUniversal`,
    `24.46%` cuBLAS BF16 `nvjet_sm121_*`, `6.99%` `rms_norm_f32`, `6.76%`
    `Forward` (FlashAttention), `5.17%` `QuantizeRowsOnePass`.
  - `decode_c1` (`1640.7 ms`): `32.28%` (`529.6 ms`, `1401×`) CUTLASS FP4 GEMM,
    **`29.65%` (`486.5 ms`, `1651×`) `TileKernel<Nvfp4Split>`**, `11.09%`
    `Nvfp4SplitOutsSafeKernel`, `8.52%` `Nvfp4StagedAtomsSafeKernel`.
  - `decode_c2_c4` (`4269.9 ms`): **`44.93%` (`1918.4 ms`, `6148×`)
    `TileKernel<Nvfp4Split>`**, `36.16%` (`1543.9 ms`, `4038×`) CUTLASS FP4 GEMM.
- **`muse15-gguf + DFlash-2`:**
  - `prefill_1k_8k`: `81.6%` `Q4KInt8MmaKernel`; `decode`: `89.3%`
    `mul_mat_q` / `Q4KInt8MmaKernel` / `VecQMmaKernel`.
- **`muse15-bf16 + DFlash-2`:**
  - `prefill_1k_8k`: `80.0%` cuBLAS `nvjet_sm121_*` TMA BF16 GEMM;
    `decode_c1`: `86.8%` `mul_mat_f` / `Float16Vec256WarpPdl*` at **`255 GB/s`
    (`93.4%` of GB10's `273 GB/s` DRAM roofline)**; `decode_c2_c4`
    (`12422.3 ms`): `84.02%` `Float16Vec256WarpPdl*` + `13.43%` cuBLAS TMA GEMM.

### 3.2 Before vs After GB10 Throughput & Post-Optimization `nsys` (`prem4-b5-timing-all` & `prem4-b5-timing3`)

All 8 configurations (`{int4, nvfp4, gguf, bf16}` × `{DFlash-2, plain}`, `64`
output tokens per request under `nsys profile --trace=cuda`) ran on `spark-b`
(`--gpu` exclusive) with **`cached_violations = 0`** across every cell:

#### `muse15 + DFlash-2` Before vs After (`nsys`-Instrumented Throughput)

| Config (+ DFlash-2) | `c1_1k` (`PF / DEC tok/s`) | `c2_1k` (`PF / DEC tok/s`) | `c4_1k` (`PF / DEC tok/s`) | `c1_8k` (`PF / DEC tok/s`) | `c2_8k` (`PF / DEC tok/s`) | `c4_8k` (`PF / DEC tok/s`) |
| --- | --- | --- | --- | --- | --- | --- |
| **`muse15-int4`** (`base -> B5`) | `984.8 -> 1315.7` (**`1.34×`**) / `7.27 -> 13.71` (**`1.89×`**) | `1003.7 -> 1358.0` (**`1.35×`**) / `15.23 -> 42.66` (**`2.80×`**) | `1006.8 -> 1375.6` (**`1.37×`**) / `18.81 -> 61.00` (**`3.24×`**) | `1236.7 -> 1433.8` (**`1.16×`**) / `7.16 -> 18.45` (**`2.58×`**) | `1231.5 -> 1428.7` (**`1.16×`**) / `13.51 -> 29.12` (**`2.16×`**) | `1229.5 -> 1431.0` (**`1.16×`**) / `18.40 -> 48.64` (**`2.64×`**) |
| **`muse15-nvfp4`** (`base -> B5`) | `2391.8 -> 2343.2` (`0.98×`) / `18.30 -> 20.21` (**`1.10×`**) | `2379.7 -> 2358.2` (`0.99×`) / `37.70 -> 37.78` (`1.00×`) | `2384.6 -> 2349.6` (`0.99×`) / `66.86 -> 67.40` (`1.01×`) | `2604.4 -> 2612.6` (`1.00×`) / `19.53 -> 19.96` (`1.02×`) | `2597.5 -> 2605.6` (`1.00×`) / `25.97 -> 25.01` (`0.96×`) | `2607.0 -> 2607.5` (`1.00×`) / `43.14 -> 44.90` (**`1.04×`**) |
| **`muse15-gguf`** (`base -> B5`) | `1355.8 -> 1354.3` (`1.00×`) / `37.80 -> 38.13` (`1.01×`) | `1352.7 -> 1346.6` (`1.00×`) / `48.15 -> 48.44` (`1.01×`) | `1352.4 -> 1348.9` (`1.00×`) / `86.65 -> 87.64` (`1.01×`) | `1373.3 -> 1384.9` (`1.01×`) / `25.32 -> 25.52` (`1.01×`) | `1374.6 -> 1380.7` (`1.00×`) / `34.62 -> 34.96` (`1.01×`) | `1372.2 -> 1381.7` (`1.01×`) / `58.66 -> 58.82` (`1.00×`) |
| **`muse15-bf16`** (`base -> B5`) | `1303.8 -> 1268.4` (`0.97×`) / `6.92 -> 7.10` (`1.03×`) | `1302.4 -> 1267.5` (`0.97×`) / `16.24 -> 16.64` (`1.02×`) | `1296.5 -> 1263.9` (`0.97×`) / `29.95 -> 30.52` (`1.02×`) | `1474.1 -> 1445.8` (`0.98×`) / `7.05 -> 7.44` (**`1.06×`**) | `1469.7 -> 1444.1` (`0.98×`) / `11.35 -> 11.65` (`1.03×`) | `1473.2 -> 1447.3` (`0.98×`) / `28.86 -> 28.03` (`0.97×`) |

#### `muse15` Target-Only (`plain`, No DFlash-2) Before vs After (`nsys`-Instrumented Throughput)

| Config (`plain`) | `c1_1k` (`PF / DEC tok/s`) | `c2_1k` (`PF / DEC tok/s`) | `c4_1k` (`PF / DEC tok/s`) | `c1_8k` (`PF / DEC tok/s`) |
| --- | --- | --- | --- | --- |
| **`muse15-int4`** (`base -> B5`) | `1002.0 -> 1389.0` (**`1.39×`**) / `8.92 -> 14.04` (**`1.57×`**) | `1018.5 -> 1400.3` (**`1.37×`**) / `14.30 -> 27.80` (**`1.94×`**) | `1030.4 -> 1383.1` (**`1.34×`**) / `17.97 -> 49.80` (**`2.77×`**) | `1326.7 -> 1444.7` (**`1.09×`**) / `9.46 -> 15.27` (**`1.61×`**) |
| **`muse15-nvfp4`** (`base -> B5`) | `2473.3 -> 2449.1` (`0.99×`) / `14.90 -> 14.93` (`1.00×`) | `2462.8 -> 2462.0` (`1.00×`) / `24.21 -> 24.26` (`1.00×`) | `2451.5 -> 2439.9` (`1.00×`) / `48.06 -> 48.73` (`1.01×`) | `2607.6 -> 2603.1` (`1.00×`) / `14.31 -> 14.50` (`1.01×`) |
| **`muse15-gguf`** (`base -> B5`) | `1394.3 -> 1400.0` (`1.00×`) / `14.95 -> 15.05` (`1.01×`) | `1389.0 -> 1392.3` (`1.00×`) / `28.59 -> 28.88` (`1.01×`) | `1383.1 -> 1388.4` (`1.00×`) / `53.25 -> 53.97` (`1.01×`) | `1386.6 -> 1385.1` (`1.00×`) / `14.43 -> 14.59` (`1.01×`) |
| **`muse15-bf16`** (`base -> B5`) | `1284.4 -> 1289.1` (`1.00×`) / `4.19 -> 4.23` (`1.01×`) | `1313.1 -> 1273.0` (`0.97×`) / `8.55 -> 8.70` (`1.02×`) | `1314.2 -> 1274.1` (`0.97×`) / `16.63 -> 16.91` (`1.02×`) | `1432.7 -> 1413.9` (`0.99×`) / `5.89 -> 5.97` (`1.01×`) |

#### Post-Optimization `nsys` GPU Kernel Breakdown

- **`muse15-int4 + DFlash-2` (`prem4-b5-timing3`):**
  - `prefill_1k_8k`: total GPU kernel time **`7640.0 -> 6450.6 ms` (`1.18×` reduction)** —
    `75.0%` (`4839.0 ms`, `724×`, med `950.3 µs`) `FracQ4G256W4A8MmaKernel`,
    `9.4%` (`608.6 ms`, `730×`) `QuantizeFracQ4G256A8Kernel`, `6.2%` (`402.1 ms`)
    `NormAddNormF32VecKernel`, `3.5%` (`227.3 ms`) `Forward` (FlashAttention);
    DRAM-spilling `DequantAffine4RowsKernel` + `SwiGluToBf16Vec8Kernel` (`809.6 ms`
    in baseline) **eliminated (`0 ms`)**.
  - `decode_c1`: total GPU kernel time **`6026.4 -> 1393.8 ms` (`4.32×` reduction)** —
    `60.5%` (`843.2 ms`, `3297×`, med `93.4 µs`) `FracQ4G256W4A8VecKernel`,
    `16.7%` (`232.9 ms`, `369×`) `FracQ4G256W4A16F32VecKernel` (DFlash-2 drafter),
    `12.0%` (`167.1 ms`, `362×`) `FracQ4G256W4A8MmaKernel`.
  - `decode_c2_c4`: total GPU kernel time **`13846.6 -> 4609.5 ms` (`3.00×` reduction)** —
    `51.8%` (`2387.1 ms`, `9534×`, med `107.8 µs`) `FracQ4G256W4A8VecKernel`,
    `21.3%` (`981.3 ms`, `2172×`, med `189.4 µs`) `FracQ4G256W4A8MmaKernel`,
    `14.6%` (`675.0 ms`, `1066×`, med `347.7 µs`) `FracQ4G256W4A16F32VecKernel`.
- **`muse15-nvfp4 + DFlash-2` (`prem4-b5-timing-all`, `TryLaunchNvfp4MatrixMmaPipe` screen -> reverted):**
  - `decode_c1` (`1640.7 -> 1610.8 ms`): `TileKernel<Nvfp4Split>` (`486.5 ms`, `1651×`)
    split into `TileKernel<Nvfp4Split>` (`204.1 ms`, `1046×`) +
    `Nvfp4Bf16DensePipeKernel` (`282.6 ms`, `605×`, combined `486.7 ms` — dead tie),
    and `decode_c2_c4` (`4269.9 -> 4258.6 ms`, `-0.26%`) split `1918.4 ms` into
    `725.5 + 1187.3 = 1912.8 ms`. Reverted after `b5_abba_nvfp4_vs_base.json`
    confirmed the `rows = 16` `nv4_draft_glu` (`0.92×`) regression hurt `c1_1k_decode`.
- **`muse15-gguf + DFlash-2` & `muse15-bf16 + DFlash-2`:** Already near GB10
  hardware roofline (`Q4KInt8MmaKernel` / `VecQMmaKernel` / `mul_mat_q` at `89%`
  of GPU time on GGUF; cuBLAS `nvjet_sm121_*` TMA GEMM + `Float16Vec256WarpPdl*`
  at `255 GB/s` = `93.4%` of GB10's `273 GB/s` DRAM peak on BF16).

## 4. Paired W4A8 vs W4A16 Numerics Observation & ATEM 1.5 Tool-Call Verification

### 4.1 `tools/quality_pair.py` Multi-Row `fractional_q4` W4A8 vs W4A16 Observation (`prem4-b5-qgate4` & `prem4-b5-smoke4`)

**Scope disclosure (not a formal D-151 qualification gate):** Formal D-151
model quality qualification requires pre-registered reference-spread intervals
against an independent reference engine, which remains open for `muse15-int4`
(see [B4 §3](../prem4-muse15-b4/README.md#3-text-quality-diagnostics-vs-hf-bf16--atem-15-tool-call-smoke)).
`FracQ4G256W4A16F32VecKernel` preserves baseline numerics bit-for-bit (`0.0F`
difference), while multi-row `fractional_q4` W4A8 (`muse15-int4`) switches
`rows >= 2` from W4A16 dequantization to the checkpoint's QAT-declared W4A8
arithmetic (`i8_inputs = true` in `qat_quantization_spec.json`, `0.0F`
bit-for-bit identical to `rows = 1` `dp4a`).

Paired teacher-forced target loss observation across `10,238` Muse 1.5 tokens
(`muse15_ids.i32`: Document 0 `short` `1,023` targets, Document 1 `depth`
`9,215` targets; candidate `llmp-runtime-b5` multi-row W4A8 vs reference
`llmp-runtime-base` W4A16 prefill):

- **Aggregate (`10,238` paired targets):**
  - Candidate (`W4A8`) mean NLL `2.492836447`, PPL `12.095536`
  - Reference (`W4A16`) mean NLL `2.485073721`, PPL `12.002005`
  - **ΔNLL = `+0.007762726` nats**, **ΔPPL = `+0.7793%`** (`4,662` targets lower,
    `5,576` higher; `mean |diff| = 0.143445`, `max |diff| = 2.246382` at
    doc 1 pos 4641, `58.771%` within `0.10` nats)
  - Document 0 (`1,023` targets): NLL `2.49417` vs `2.46569` (`+2.8889%` PPL)
  - Document 1 (`9,215` targets): NLL `2.49269` vs `2.48723` (**`+0.5478%` PPL**)
- **`tools/quality_pair.py` provenance disclosure (`prem4-b5-qgate4` -> `prem4-b5-smoke4`):**
  1. `prem4-b5-qgate4` (`b5_int4_w4a8_prereg.json` -> `muse15_int4_b5_quality_pair.json`)
     pre-registered tight W4A16 per-token identity bounds alongside aggregate PPL/NLL
     bounds and **exited `rc 1` (`FAIL`)**: it passed `expected_targets` (`10,238`),
     `max_ppl_increase_pct` (`+0.7793% <= 1.0%`), and `max_abs_nll_delta`
     (`0.00776 <= 0.01`), but failed `max_mean_abs_diff` (`0.143445 > 0.05`) and
     `min_agreement` (`0.587712 < 0.90`), reflecting per-token INT8 vs BF16
     activation quantization spread.
  2. `b5_int4_std_prereg.json` (`max_ppl_increase_pct: 1.0`, `expected_targets: 10238`,
     `min_targets: 10238` -> `muse15_int4_b5_std_pair.json`, `PASS rc 0`) was
     created **post-hoc** in `prem4-b5-smoke4` on the already-collected loss files
     and therefore does not constitute a pre-registered D-151 gate. `muse15-int4`
     is not approved or marked `kQualified` in `src/runtime/approvals.cc`.

### 4.2 ATEM 1.5 Chat, Reasoning, & Tool-Call Verification (`prem4-b5-smoke5`, `rc 0`)

All **16/16 (100%)** ATEM 1.5 cases (`basic`, `reasoning_low`, `tool_single`,
`tool_parallel`) passed across all four Muse 1.5 configurations with DFlash-2:

| Config (+ DFlash-2) | `basic` | `reasoning_low` | `tool_single` | `tool_parallel` | vs B4 Smoke (`reasoning_low` / `tool_parallel`) |
| --- | --- | --- | --- | --- | --- |
| `muse15-int4` | `ok` (`145 tok / 8.04s`) | **`ok` (`141 tok / 2.89s`, `48.83 tok/s`)** | `ok` (`92 tok / 2.60s`, `35.41 tok/s`) | **`ok` (`169 tok / 3.67s`, `46.05 tok/s`)** | **`3.21×` / `3.15×` faster** (was `15.2` / `14.6 tok/s`) |
| `muse15-nvfp4` | `ok` (`97 tok / 8.38s`) | **`ok` (`143 tok / 2.78s`, `51.46 tok/s`)** | `ok` (`93 tok / 2.28s`, `40.81 tok/s`) | **`ok` (`169 tok / 2.93s`, `57.61 tok/s`)** | **`0.93×` (cold) / `1.52×` faster** (was `55.4` / `38.0 tok/s`) |
| `muse15-gguf` | `ok` (`148 tok / 7.64s`) | **`ok` (`165 tok / 2.35s`, `70.15 tok/s`)** | `ok` (`93 tok / 1.91s`, `48.69 tok/s`) | **`ok` (`172 tok / 2.73s`, `63.05 tok/s`)** | **`1.15×` / `1.11×` faster** (was `61.1` / `56.9 tok/s`) |
| `muse15-bf16` | `ok` (`154 tok / 18.12s`) | **`ok` (`141 tok / 5.45s`, `25.86 tok/s`)** | `ok` (`93 tok / 4.09s`, `22.74 tok/s`) | **`ok` (`168 tok / 6.29s`, `26.70 tok/s`)** | all `4/4` pass |

*(Note: `basic` runs first after server startup and includes cold on-demand SSD
weight paging into VMM.)*

## 5. Reference Audit & D-142 Interleaved ABBA Qualification (`n = 3`, `--equiv-bound 0.01`)

### 5.1 External Reference Support Audit (`llmp-sglang-reference:20261207`, D-128)

Probed in `prem4-b5-roofline2` against `sglang 0.0.0.dev1+g11249fb58` on `spark-b`:

1. **`muse15-int4` (`Muse-Glimmer-1.5-30B-INT4@a40eef96`):** **Fails at config validation** — `sglang` has no loader or kernel for `fractional_q4`:
   ```text
   File "/sgl-workspace/sglang/python/sglang/srt/configs/model_config.py", line 2520, in _verify_quantization
     raise ValueError(
   ValueError: Unknown quantization method: fractional_q4. Must be one of ['inkling2', 'fp8', 'mxfp8', 'minimax_m3_nvfp4', 'blockwise_int8', 'modelopt', 'modelopt_fp8', 'modelopt_fp4', 'nvfp4_online', 'modelopt_mixed', 'w8a8_int8', 'w8a8_fp8', 'awq', 'awq_marlin', 'bitsandbytes', 'gguf', 'gptq_marlin', 'moe_wna16', 'compressed-tensors', 'w4afp8', 'petit_nvfp4', 'quark', 'quark_mxfp4', 'auto-round', 'auto-round-int8', 'modelslim', 'quark_int4fp8_moe', 'humming', 'mxfp_w4a8', 'mxfp4'].
   ```
2. **`muse15-nvfp4` (`Muse-Glimmer-1.5-30B-NVFP4@10be8b0a`):** **Fails loading shard 0/5** across default flags, `--quantization modelopt_fp4`, and target-only (`no-draft`) — `VocabParallelEmbedding` allocates width `6656` instead of packed 4-bit FP4 width `3328` (the same packed-FP4 embedding incompatibility seen in `llmp-vllm-reference:20261207` in B4):
   ```text
   File "/sgl-workspace/sglang/python/sglang/srt/models/muse_glimmer.py", line 941, in load_weights
     weight_loader(param, loaded_weight)
   File "/sgl-workspace/sglang/python/sglang/srt/layers/vocab_parallel_embedding.py", line 441, in weight_loader
     param[: loaded_weight.shape[0]].data.copy_(loaded_weight)
   RuntimeError: The size of tensor a (6656) must match the size of tensor b (3328) at non-singleton dimension 1
   ```

Because no external reference runtime (`sglang`, `vllm`, or `llama.cpp`) can load
`muse15-int4` (`fractional_q4`) or `muse15-nvfp4` (packed FP4 `embed_tokens`),
both configs are evaluated via `n = 3` interleaved before/after ABBA against
baseline `llmp-runtime` (`ceb502bc8382...`) on `spark-b` and are **not** marked
`PerformanceStatus::kQualified` in `src/runtime/approvals.cc` per D-128.

### 5.2 D-142 & Before/After Interleaved ABBA Results (`prem4-b5-timing3` & `prem4-b5-timing-tail`)

All interleaved ABBA evaluations use `tools/parity_gate.py --equiv-bound 0.01`
with deterministic fixed-body prompts from `muse15_ids.i32` (`1024` and `8192`
tokens, `128` generated tokens) and bijective 4-token prefix nonces (`tools/fast_abba.py`
protocol; `cache_n_violations = 0` verified across every run).

#### 5.2.1 `muse15-int4 + DFlash-2` (`fractional_q4`) vs Baseline `llmp-runtime` (`b5_abba_int4_vs_base.json`)

- **Job / Mode:** `prem4-b5-timing3` on `spark-b` (`--gpu` exclusive, dual-resident, `n = 3` paired ABBA blocks, `wall_s = 2170.08 s`).
- **Binaries:** Candidate B5 `llmp-runtime` (`861917036fc4...`) vs `main` baseline `llmp-runtime` (`ceb502bc8382...`).
- **Greedy & Cache Integrity:** `greedy_ok = true` (`matched_prefix = 7/64`, `near_tie` at divergence with `min_margin = 0.09667 <= 0.5`), `cache_n_violations = 0`.
- **`tools/parity_gate.py --equiv-bound 0.01` Verdict:** **`QUALIFIED`** vs baseline (`17/18 faster`, `1/18 parity`, `0 slower`, `0 unresolved`; **not** registered as `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` per D-128 because no external reference runtime can load `fractional_q4`).

| Cell | N | B5 Range | Baseline Range | Ratio | 95% CI | 1-Sided 95% LB | Spread | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c1_1k_prefill` | 3 | `1359.54–1369.95 tok/s` | `984.53–1003.78 tok/s` | **`1.3673x`** | `[1.3435, 1.3915]` | `1.3511x` | `0.0191` | **`faster`** |
| `c1_1k_decode` | 3 | `23.13–25.94 tok/s` | `8.40–14.02 tok/s` | **`2.4158x`** | `[1.6342, 3.5712]` | `1.8529x` | `0.7362` | **`faster`** |
| `c1_1k_wall` | 3 | `5.68–6.29 s` | `10.15–16.27 s` | **`2.2871x`** | `[1.5974, 3.2748]` | `1.7927x` | `0.6418` | **`faster`** |
| `c1_8k_prefill` | 3 | `1429.77–1432.78 tok/s` | `1177.68–1205.52 tok/s` | **`1.1933x`** | `[1.1724, 1.2146]` | `1.1791x` | `0.0148` | **`faster`** |
| `c1_8k_decode` | 3 | `20.64–22.10 tok/s` | `8.24–17.08 tok/s` | **`1.7180x`** | `[0.9251, 3.1905]` | `1.1287x` | `0.8124` | **`parity`** |
| `c1_8k_wall` | 3 | `11.51–11.93 s` | `14.29–22.49 s` | **`1.4756x`** | `[1.0086, 2.1589]` | `1.1398x` | `0.4342` | **`faster`** |
| `c2_1k_prefill` | 3 | `1338.04–1370.24 tok/s` | `985.66–1000.73 tok/s` | **`1.3664x`** | `[1.3452, 1.3880]` | `1.3519x` | `0.0172` | **`faster`** |
| `c2_1k_decode` | 3 | `37.31–51.16 tok/s` | `14.47–14.75 tok/s` | **`2.8452x`** | `[2.2727, 3.5620]` | `2.4429x` | `0.5160` | **`faster`** |
| `c2_1k_wall` | 3 | `6.53–8.36 s` | `19.43–19.77 s` | **`2.5513x`** | `[2.1397, 3.0420]` | `2.2642x` | `0.3618` | **`faster`** |
| `c2_8k_prefill` | 3 | `1426.90–1431.58 tok/s` | `1185.57–1206.65 tok/s` | **`1.1893x`** | `[1.1781, 1.2006]` | `1.1817x` | `0.0081` | **`faster`** |
| `c2_8k_decode` | 3 | `31.99–38.02 tok/s` | `14.49–14.99 tok/s` | **`2.3110x`** | `[2.2169, 2.4091]` | `2.2467x` | `0.0706` | **`faster`** |
| `c2_8k_wall` | 3 | `18.20–19.47 s` | `30.67–31.48 s` | **`1.6313x`** | `[1.6131, 1.6496]` | `1.6189x` | `0.0147` | **`faster`** |
| `c4_1k_prefill` | 3 | `1354.46–1368.23 tok/s` | `997.22–1004.50 tok/s` | **`1.3626x`** | `[1.3593, 1.3659]` | `1.3604x` | `0.0025` | **`faster`** |
| `c4_1k_decode` | 3 | `56.09–61.34 tok/s` | `19.20–29.93 tok/s` | **`2.2307x`** | `[1.5945, 3.1206]` | `1.7762x` | `0.5513` | **`faster`** |
| `c4_1k_wall` | 3 | `11.35–12.14 s` | `21.21–30.77 s` | **`2.0082x`** | `[1.5113, 2.6685]` | `1.6559x` | `0.4171` | **`faster`** |
| `c4_8k_prefill` | 3 | `1428.94–1431.02 tok/s` | `1204.63–1206.72 tok/s` | **`1.1856x`** | `[1.1855, 1.1857]` | `1.1856x` | `0.0001` | **`faster`** |
| `c4_8k_decode` | 3 | `52.59–62.02 tok/s` | `17.98–18.52 tok/s` | **`3.1680x`** | `[3.0821, 3.2562]` | `3.1095x` | `0.0670` | **`faster`** |
| `c4_8k_wall` | 3 | `31.19–32.63 s` | `54.81–55.63 s` | **`1.7375x`** | `[1.7256, 1.7495]` | `1.7294x` | `0.0094` | **`faster`** |

#### 5.2.2 `muse15-gguf + DFlash-2` (`Q4_K`) vs `llmp-llamacpp-reference:20261207` (`b5_d142_gguf_n5.json`)

- **Jobs / Mode:** `prem4-b5-timing3` (`n = 3` paired ABBA blocks across C1/C2/C4 `1K` & `8K`, `b5_d142_gguf.json`) + `prem4-b5-timing-tail` (`+2` disjoint C2/C4 `1K` & `8K` paired ABBA blocks at `salt_base = 2000`, `b5_d142_gguf_c24_ext2.json` -> merged `b5_d142_gguf_n5.json`, `N = 3` on C1 and `N = 5` on C2/C4; dual-resident `-np 1` for C1 and `-np 4` for C2/C4, `total wall_s = 3201.61 s`).
- **Disclosures (`N = 3` `NOT_QUALIFIED`, `prem4-b5-timing-tail` stop provenance, and pre-revert binary):**
  1. **`N = 3` verdict (`b5_d142_gguf.json`):** `tools/parity_gate.py --equiv-bound 0.01` returned **`NOT_QUALIFIED`** (`15 faster`, `1 parity` on `c2_8k_decode`, and **`2 unresolved`** on `c2_1k_decode` `1.6553x [0.6356, 4.3108]` 1-sided 95% LB `0.8646x` and `c2_1k_wall` `1.6225x [0.7614, 3.4571]`; `c2_1k_decode` won all 3 blocks `1.084x`, `1.816x`, `2.304x` with non-overlapping ranges `42.34–55.67` vs `22.50–41.54 tok/s`, so wide positive `df = 2` spread drove the `t`-interval below `0.9900x`). Adding `+2` disjoint 4-cell C2/C4 blocks (`N = 5`, `df = 4`) tightened all C2/C4 CIs cleanly above `1.000x` (`18/18 faster`).
  2. **`prem4-b5-timing-tail` job provenance:** The GGUF `+2`-block C2/C4 extension and `merge_gguf_n5.py` ran as Step 1 of `prem4-b5-timing-tail` and completed cleanly on disk (`05:22`) before `prem4-b5-timing-tail` was manually stopped (`spark-job kill`) later during Step 3 (BF16 Block 3) to revert `TryLaunchNvfp4MatrixMmaPipe`.
  3. **Pre-revert binary note:** Both GGUF runs executed on pre-revert B5 binary `861917036fc4...`; GGUF `Q4_K` MMQ and FlashAttention kernels are completely untouched in B5, and the reverted `.common_read = true` flag was inactive on `1K`/`8K` `128`-token D-142 waves (`WaveComposer` already unifies `read_cells = widest` for multi-slot `!row_invariant` verify/draft, and `1025..1152` / `8193..8320` stay inside single `256`-cell buckets).
- **Greedy, Cache, & Strict Token-Count Integrity:** `greedy_ok = true` (`matched_prefix = 59/64`, `near_tie` at divergence with `min_margin = 0.01024 <= 0.5`), `cache_n_violations = 0` across both runs. (See §5.2.5 below for the executed `129/129` token-count audit across all 6 `c1_8k` arms, including the `144.33 tok/s` high-acceptance prompt.)
- **`tools/parity_gate.py --equiv-bound 0.01` Verdict:** **`QUALIFIED`** (**`18/18 faster`**, `0 parity`, `0 unresolved`, `0 slower`). Registered as `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` (`muse-glimmer-1.5-30b-q4_k` `f8df3b37…` + `dflash2-muse-glimmer-1.5-30b-q4_k` `247b4e49…`, envelope `max_context = 16384`, `max_slots = 4`).

| Cell | N | B5 Range | `llama.cpp` Range | Ratio | 95% CI | 1-Sided 95% LB | Spread | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c1_1k_prefill` | 3 | `1303.23–1364.40 tok/s` | `916.77–944.62 tok/s` | **`1.4531x`** | `[1.4334, 1.4730]` | `1.4397x` | `0.0150` | **`faster`** |
| `c1_1k_decode` | 3 | `28.84–39.64 tok/s` | `21.86–25.21 tok/s` | **`1.4160x`** | `[1.0975, 1.8270]` | `1.1912x` | `0.2888` | **`faster`** |
| `c1_1k_wall` | 3 | `3.99–5.20 s` | `6.19–6.94 s` | **`1.4209x`** | `[1.1477, 1.7590]` | `1.2292x` | `0.2422` | **`faster`** |
| `c1_8k_prefill` | 3 | `1381.65–1399.06 tok/s` | `1015.77–1019.58 tok/s` | **`1.3629x`** | `[1.3530, 1.3729]` | `1.3562x` | `0.0076` | **`faster`** |
| `c1_8k_decode` | 3 | `24.85–144.33 tok/s` | `19.41–21.10 tok/s` | **`3.0500x`** | `[2.3697, 3.9257]` | `2.5699x` | `0.6107` | **`faster`** |
| `c1_8k_wall` | 3 | `6.79–11.01 s` | `14.13–14.64 s` | **`1.7302x`** | `[1.4947, 2.0028]` | `1.5667x` | `0.1886` | **`faster`** |
| `c2_1k_prefill` | 5 | `1335.75–1362.91 tok/s` | `861.46–980.80 tok/s` | **`1.4854x`** | `[1.4337, 1.5388]` | `1.4456x` | `0.1028` | **`faster`** |
| `c2_1k_decode` | 5 | `42.34–56.41 tok/s` | `22.50–41.54 tok/s` | **`1.7433x`** | `[1.2210, 2.4890]` | `1.3262x` | `1.2199` | **`faster`** |
| `c2_1k_wall` | 5 | `6.06–7.55 s` | `8.48–13.64 s` | **`1.6887x`** | `[1.2733, 2.2395]` | `1.3596x` | `0.9452` | **`faster`** |
| `c2_8k_prefill` | 5 | `1372.07–1392.68 tok/s` | `1002.49–1008.42 tok/s` | **`1.3726x`** | `[1.3694, 1.3758]` | `1.3702x` | `0.0060` | **`faster`** |
| `c2_8k_decode` | 5 | `34.23–68.10 tok/s` | `21.93–31.63 tok/s` | **`1.8504x`** | `[1.3838, 2.4744]` | `1.4804x` | `1.1298` | **`faster`** |
| `c2_8k_wall` | 5 | `15.68–19.25 s` | `24.44–27.92 s` | **`1.5228x`** | `[1.3780, 1.6829]` | `1.4104x` | `0.3101` | **`faster`** |
| `c4_1k_prefill` | 5 | `1331.60–1351.86 tok/s` | `979.77–997.12 tok/s` | **`1.3590x`** | `[1.3514, 1.3667]` | `1.3532x` | `0.0163` | **`faster`** |
| `c4_1k_decode` | 5 | `80.64–91.79 tok/s` | `49.67–58.03 tok/s` | **`1.6201x`** | `[1.5677, 1.6743]` | `1.5797x` | `0.1129` | **`faster`** |
| `c4_1k_wall` | 5 | `8.65–9.40 s` | `12.96–14.46 s` | **`1.5311x`** | `[1.4970, 1.5660]` | `1.5049x` | `0.0706` | **`faster`** |
| `c4_8k_prefill` | 5 | `1379.36–1386.44 tok/s` | `998.17–1004.96 tok/s` | **`1.3800x`** | `[1.3768, 1.3833]` | `1.3775x` | `0.0067` | **`faster`** |
| `c4_8k_decode` | 5 | `65.84–87.53 tok/s` | `35.42–52.02 tok/s` | **`1.7980x`** | `[1.5700, 2.0591]` | `1.6202x` | `0.5552` | **`faster`** |
| `c4_8k_wall` | 5 | `29.57–31.41 s` | `42.58–47.19 s` | **`1.4723x`** | `[1.4247, 1.5216]` | `1.4356x` | `0.1081` | **`faster`** |

#### 5.2.3 `muse15-nvfp4 + DFlash-2` (`QAD NVFP4`) vs Baseline `llmp-runtime` (`b5_abba_nvfp4_vs_base_reverted.json`)

- **Job / Mode:** `prem4-b5-final-abba` on `spark-b` (`--gpu` exclusive, `--mode swap`, `n = 3` paired ABBA blocks, `wall_s = 1311.99 s`), comparing final post-revert B5 `llmp-runtime` (`2c9e6c76833b...`, zero NVFP4 kernel changes vs `main`, `.common_read = true` only) against `main` baseline `llmp-runtime` (`ceb502bc8382...`).
- **Pre-revert screen disclosure (`b5_abba_nvfp4_vs_base.json`, `prem4-b5-timing-tail`):** Before reverting `TryLaunchNvfp4MatrixMmaPipe` (`861917036fc4...`), dual-resident `n = 3` ABBA flagged `c1_1k_decode` `0.8421x` (`[0.7793, 0.9100]`, caused by `0.91–0.92×` slowdown on F32-input `nv4_draft_glu` at `rows = 8, 16`). Reverting `decode_nvfp4.cu` and `sm86_kernels.{h,cu}` restored `c1_1k_decode` to `0.9814x` (`21.03–31.17` vs `21.16–34.00 tok/s`) and centered all 18 cells around `~0.98–1.03x` identity noise (`c4_8k_decode` `0.9786x`, `[0.9583, 0.9994]`, reflects FP4 DFlash-2 acceptance tie-break noise across overlapping ranges `48.73–59.91` vs `52.79–57.46 tok/s` on identical NVFP4 kernels).
- **Greedy & Cache Integrity:** `greedy_ok = true` (`matched_prefix = 34/64`, `near_tie` at divergence with `min_margin = 0.02202 <= 0.5`), `cache_n_violations = 0`.
- **Disposition (D-128):** **Not** registered as `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` because `llmp-sglang-reference:20261207` and `llmp-vllm-reference:20261207` both fail loading packed FP4 `embed_tokens` (`6656 vs 3328`).

| Cell | N | B5 (Post-Revert) Range | Baseline Range | Ratio | 95% CI | 1-Sided 95% LB | Spread | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c1_1k_prefill` | 3 | `2344.60–2378.28 tok/s` | `2217.94–2389.33 tok/s` | **`1.0139x`** | `[0.9658, 1.0643]` | `0.9810x` | `0.0349` | **`unresolved`** |
| `c1_1k_decode` | 3 | `21.03–31.17 tok/s` | `21.16–34.00 tok/s` | **`0.9814x`** | `[0.6964, 1.3830]` | `0.7775x` | `0.2720` | **`unresolved`** |
| `c1_1k_wall` | 3 | `4.54–6.52 s` | `4.20–6.48 s` | **`0.9842x`** | `[0.7162, 1.3524]` | `0.7932x` | `0.2522` | **`unresolved`** |
| `c1_8k_prefill` | 3 | `2593.57–2605.73 tok/s` | `2561.01–2604.09 tok/s` | **`1.0052x`** | `[0.9890, 1.0217]` | `0.9942x` | `0.0114` | **`parity`** |
| `c1_8k_decode` | 3 | `19.08–26.25 tok/s` | `19.78–34.77 tok/s` | **`0.9272x`** | `[0.7290, 1.1793]` | `0.7875x` | `0.1574` | **`unresolved`** |
| `c1_8k_wall` | 3 | `8.03–9.86 s` | `6.88–9.62 s` | **`0.9570x`** | `[0.8382, 1.0926]` | `0.8747x` | `0.0906` | **`unresolved`** |
| `c2_1k_prefill` | 3 | `2290.94–2313.76 tok/s` | `2281.49–2375.35 tok/s` | **`0.9874x`** | `[0.9505, 1.0257]` | `0.9622x` | `0.0301` | **`unresolved`** |
| `c2_1k_decode` | 3 | `34.81–41.29 tok/s` | `33.30–42.36 tok/s` | **`1.0320x`** | `[0.8616, 1.2361]` | `0.9130x` | `0.1502` | **`unresolved`** |
| `c2_1k_wall` | 3 | `7.09–8.25 s` | `6.91–8.55 s` | **`1.0269x`** | `[0.8732, 1.2075]` | `0.9199x` | `0.1341` | **`unresolved`** |
| `c2_8k_prefill` | 3 | `2587.10–2604.21 tok/s` | `2588.72–2597.71 tok/s` | **`1.0000x`** | `[0.9973, 1.0028]` | `0.9982x` | `0.0020` | **`parity`** |
| `c2_8k_decode` | 3 | `28.31–34.99 tok/s` | `27.98–34.05 tok/s` | **`0.9802x`** | `[0.8937, 1.0751]` | `0.9206x` | `0.0729` | **`unresolved`** |
| `c2_8k_wall` | 3 | `13.63–15.37 s` | `13.85–15.46 s` | **`0.9886x`** | `[0.9365, 1.0436]` | `0.9530x` | `0.0430` | **`unresolved`** |
| `c4_1k_prefill` | 3 | `2303.77–2386.54 tok/s` | `2348.63–2380.80 tok/s` | **`0.9970x`** | `[0.9739, 1.0207]` | `0.9813x` | `0.0177` | **`unresolved`** |
| `c4_1k_decode` | 3 | `56.25–66.27 tok/s` | `53.29–73.16 tok/s` | **`0.9836x`** | `[0.9094, 1.0640]` | `0.9326x` | `0.0571` | **`unresolved`** |
| `c4_1k_wall` | 3 | `9.44–10.83 s` | `8.73–11.35 s` | **`0.9865x`** | `[0.9272, 1.0495]` | `0.9458x` | `0.0463` | **`unresolved`** |
| `c4_8k_prefill` | 3 | `2549.30–2605.86 tok/s` | `2591.03–2603.68 tok/s` | **`0.9973x`** | `[0.9804, 1.0145]` | `0.9858x` | `0.0124` | **`unresolved`** |
| `c4_8k_decode` | 3 | `48.73–59.91 tok/s` | `52.79–57.46 tok/s` | **`0.9786x`** | `[0.9583, 0.9994]` | `0.9648x` | `0.0147` | **`slower`** |
| `c4_8k_wall` | 3 | `21.18–23.36 s` | `21.50–22.32 s` | **`0.9889x`** | `[0.9798, 0.9980]` | `0.9827x` | `0.0069` | **`slower`** |

#### 5.2.4 `muse15-bf16 + DFlash-2` (`BF16`) vs `llmp-sglang-reference:20261207` (`b5_d142_bf16.json`)

- **Jobs / Mode:** `prem4-b5-timing-tail` (Blocks 1 & 2 at `salt_base = 1000`, `861917036fc4...`) + `prem4-b5-final-abba` (Block 3 at `salt_base = 1400`, `2c9e6c76833b...`, where BF16 kernels are bit-for-bit identical) -> merged `n = 3` paired swap ABBA receipt `b5_d142_bf16.json` (`--mode swap` because 66 GB BF16 weights + DFlash-2 exceed dual-residency in 128 GB unified memory; `sglang --mem-fraction-static 0.72 --speculative-algorithm DFLASH --speculative-num-steps 15 --speculative-num-draft-tokens 16`).
- **Greedy & Cache Integrity:** `greedy_ok = true` (`matched_prefix = 7/64`, `near_tie` at divergence with `min_margin = 0.0 <= 0.5`), `cache_n_violations = 0`.
- **`tools/parity_gate.py --equiv-bound 0.01` Verdict:** **`NOT_QUALIFIED`** (`3 faster`, `1 parity`, `11 unresolved`, `3 slower`). **Not** registered as `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` per D-128 / D-142 (no offsetting).
  - **Root-cause diagnosis:** `llmp` wins `c1_1k_prefill` (`1.1243x`), `c1_8k_prefill` (`1.0325x`), and `c2_8k_prefill` (`1.0121x`), and reaches `parity` on `c4_8k_prefill` (`1.0051x`). However, `sglang` wins `c4_1k_prefill` (`0.9136x`, single unchunked `4096`-row cuBLAS GEMM vs `llmp`'s `1024`-row prefill chunking) and `c4_8k_decode` (`0.8881x`, CUDA-graphed `4 × 16 = 64`-row DFlash-2 verify across 66 GB BF16 weights, whereas single-slot BF16 decode is already at `255 GB/s` = `93.4%` of GB10's `273 GB/s` DRAM peak).

| Cell | N | B5 Range | `sglang` Range | Ratio | 95% CI | 1-Sided 95% LB | Spread | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c1_1k_prefill` | 3 | `1238.80–1285.10 tok/s` | `1061.60–1331.60 tok/s` | **`1.1243x`** | `[1.0026, 1.2608]` | `1.0402x` | `0.0942` | **`faster`** |
| `c1_1k_decode` | 3 | `12.76–18.25 tok/s` | `13.84–15.79 tok/s` | **`0.9660x`** | `[0.7698, 1.2121]` | `0.8280x` | `0.1761` | **`unresolved`** |
| `c1_1k_wall` | 3 | `7.81–10.84 s` | `8.93–10.19 s` | **`0.9789x`** | `[0.8026, 1.1939]` | `0.8555x` | `0.1556` | **`unresolved`** |
| `c1_8k_prefill` | 3 | `1449.10–1458.00 tok/s` | `1348.73–1470.77 tok/s` | **`1.0325x`** | `[1.0298, 1.0353]` | `1.0307x` | `0.0019` | **`faster`** |
| `c1_8k_decode` | 3 | `7.98–10.76 tok/s` | `7.89–9.79 tok/s` | **`1.0287x`** | `[0.8495, 1.2456]` | `0.9034x` | `0.1581` | **`unresolved`** |
| `c1_8k_wall` | 3 | `17.52–21.66 s` | `18.92–22.25 s` | **`1.0291x`** | `[0.8987, 1.1784]` | `0.9387x` | `0.1119` | **`unresolved`** |
| `c2_1k_prefill` | 3 | `1250.90–1274.70 tok/s` | `1190.90–1450.78 tok/s` | **`0.9755x`** | `[0.7942, 1.1982]` | `0.8485x` | `0.1504` | **`unresolved`** |
| `c2_1k_decode` | 3 | `15.57–24.45 tok/s` | `16.57–27.62 tok/s` | **`0.9693x`** | `[0.7568, 1.2414]` | `0.8194x` | `0.1780` | **`unresolved`** |
| `c2_1k_wall` | 3 | `12.08–18.07 s` | `10.90–16.92 s` | **`0.9706x`** | `[0.7678, 1.2270]` | `0.8279x` | `0.1739` | **`unresolved`** |
| `c2_8k_prefill` | 3 | `1451.38–1460.35 tok/s` | `1423.70–1453.20 tok/s` | **`1.0121x`** | `[1.0106, 1.0136]` | `1.0110x` | `0.0012` | **`faster`** |
| `c2_8k_decode` | 3 | `13.73–23.19 tok/s` | `15.34–18.69 tok/s` | **`0.9353x`** | `[0.7365, 1.1876]` | `0.7953x` | `0.1699` | **`unresolved`** |
| `c2_8k_wall` | 3 | `22.30–29.89 s` | `25.00–28.10 s` | **`0.9636x`** | `[0.8402, 1.1051]` | `0.8780x` | `0.0996` | **`unresolved`** |
| `c4_1k_prefill` | 3 | `1261.46–1282.10 tok/s` | `1373.60–1434.44 tok/s` | **`0.9136x`** | `[0.8659, 0.9639]` | `0.8810x` | `0.0355` | **`slower`** |
| `c4_1k_decode` | 3 | `32.42–36.50 tok/s` | `28.82–37.60 tok/s` | **`0.9847x`** | `[0.9186, 1.0554]` | `0.9394x` | `0.0520` | **`unresolved`** |
| `c4_1k_wall` | 3 | `17.22–19.01 s` | `16.47–20.75 s` | **`0.9725x`** | `[0.9098, 1.0395]` | `0.9295x` | `0.0506` | **`unresolved`** |
| `c4_8k_prefill` | 3 | `1445.26–1462.08 tok/s` | `1435.50–1458.51 tok/s` | **`1.0051x`** | `[0.9900, 1.0204]` | `0.9949x` | `0.0115` | **`parity`** |
| `c4_8k_decode` | 3 | `24.96–32.86 tok/s` | `29.75–34.96 tok/s` | **`0.8881x`** | `[0.8021, 0.9832]` | `0.8288x` | `0.0710` | **`slower`** |
| `c4_8k_wall` | 3 | `38.12–43.01 s` | `37.36–39.75 s` | **`0.9522x`** | `[0.9109, 0.9953]` | `0.9240x` | `0.0340` | **`slower`** |

#### 5.2.5 `muse15-gguf + DFlash-2` `c1_8k` Strict `129/129` Token-Count Audit (`b5_gguf_c1_8k_token_audit.json`)

To verify that `max(n_out - conc, conc * gen)` in `run_b5_abba.py` was never
inflated by early EOS termination (including the `144.33 tok/s` high-acceptance
`c1_8k` prompt), `prem4-b5-token-audit` (`spark-b`, `--gpu` exclusive) replayed
all 6 `c1_8k` prompts (`arm_salt = 1000..1500`, `prompt_len = 8192`,
`max_tokens = 129`, `ignore_eos = true`) against both `llmp-runtime`
(`/v1/completions`, asserting `usage.completion_tokens == 129` and
`len(token_ids) == 129`) and `llmp-llamacpp-reference:20261207` (`/completion`,
asserting `tokens_predicted == 129`):

- **Result (`b5_gguf_c1_8k_token_audit.json`):** **`all_counts_exact_129 = true`**,
  `cache_violations_llmp = 0`, `cache_violations_llama = 0` — **6/6 `llmp` arms
  generated `129/129` tokens** (`actual_completion_tokens == 129`,
  `returned_token_ids_len == 129`, `strict_dec_tok_s = 24.43–87.78 tok/s`,
  `t_dec_s = 1.4582–5.2389 s` across structured 8K `muse15_ids.i32` passages
  with 16-token parallel DFlash-2 speculation) and **6/6 `llama-server` arms
  generated `129/129` tokens** (`actual_tokens_predicted == 129`,
  `t_full_s = 14.1710–14.6759 s`).

## 6. Verification & Serving Approval Summary

1. **Serving Approvals (`src/runtime/approvals.cc`, D-128 & D-142):**
   - **`muse-glimmer-1.5-30b-q4_k`** (v1 artifact `f8df3b379d0a8530a9c5b2570f31144852550b215c721b823209448d10c1a2f4`, `meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6`, `max_context = 16384`, `max_slots = 4`) and **`dflash2-muse-glimmer-1.5-30b-q4_k`** (v1 artifact `247b4e4991f3fec8b2c329fffcadcc0404f7d1774af1a227872e3b857029b80b`): registered as **`PerformanceStatus::kQualified`** (`18/18 faster` vs `llmp-llamacpp-reference:20261207`, `greedy_ok = true`, `cache_n_violations = 0`).
   - **`muse15-int4` (`fractional_q4`), `muse15-nvfp4` (`QAD NVFP4`), and `muse15-bf16` (`BF16`):** **not** registered as `PerformanceStatus::kQualified` (`int4` and `nvfp4` cannot load in `sglang`/`vllm`/`llama.cpp`; `bf16` is `NOT_QUALIFIED` at `c4_1k_prefill` `0.9136x` and `c4_8k_decode` `0.8881x` vs `llmp-sglang-reference:20261207`).
2. **Static & Boundary Checks (Workstation):**
   - `clang-format-21 --dry-run --Werror`: **PASS (`0` warnings/errors)**
   - `python3 tools/llmp_boundaries.py`: **PASS (`1232 files, 0 problem(s)`)**
   - `python3 tools/llmp_headers.py`: **PASS (`rc 0`)**
3. **CPU Unit Tests (`build/cpu`, Workstation under `hostlock shared`):**
   - `approvals_test`: **`7/7` passed**
   - `q8_state_test`: **`24/24` passed**
   - `components_test`: **`139/139` passed**
   - `spec_test`: **`77/77` passed**
   - `planner_test`: **`236/236` passed**
   - **Total CPU unit tests:** **`483/483` passed (`0` failed, `0` skipped)**
4. **GB10 GPU Unit Tests & `compute-sanitizer --tool synccheck` (`prem4-b5-rev-verify4`, `spark-b`, `--gpu`):**
   - `approvals_test`: **`7/7` passed**
   - `q8_state_test`: **`24/24` passed**
   - `decode_selected_products_test`: **`39/40` passed, `1` capability-skipped** (`Nvfp4SelectedDequantGemmScratchMatchesFusedPipe`: requires `kBf16Mma && !kHwFp4`)
   - `kv_quant_gpu_test`: **`22/22` passed**
   - `decode_gpu_test`: **`154/156` passed, `2` capability-skipped** (`Nvfp4DequantGemmAndGluMatchReference`: requires `kBf16Mma` without `kHwFp4`; `Fp8W8A8AdaCrossoverMatchesAcrossInputStorage`: requires `sm_89` `kHwFp8` without `kTma`)
   - **Total GB10 GPU unit tests:** **`246` passed, `0` failed, `3` expected capability skips**
   - **`compute-sanitizer --tool synccheck --error-exitcode 1 decode_gpu_test --gtest_filter="*FractionalQ4*:*FractionalOffsetBf16*"`:** **`3/3` passed, `ERROR SUMMARY: 0 errors`**
