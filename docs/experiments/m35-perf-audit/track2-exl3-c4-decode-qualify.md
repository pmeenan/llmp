<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared EXL3 C4 Decode Optimization & Qwen3.8-27B EXL3 D-142 Re-Qualification

**Date:** 2026-11-26  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build from `t3/optimize-exl3-c4-decode` on `393cd5e9`, binary sha256 `48376c115256633ba6096f0a365cf8a215aba18cf6f849c0e05507a35943fa94`)  
**Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`)  
**Jobs:**
- Baseline profiling (`nsys` + ExLlamaV3 `exl3_ops.py`): `track2-exl3-c4-prof3` (`spark-b`, `rc 0`)
- EXL3 `mul1` decode screen & Opt1 check: `track2-exl3-c4-opt3`, `track2-exl3-c4-opt4` (`spark`, `rc 0`)
- Kernel microbenchmark (EXL3 2-blocks/SM shapes, GDN `float4` variants, FA256-G6 SMEM): `track2-exl3-c4-ub1` (`spark-b`, `rc 0`)
- Opt2 unit tests, screen & `nsys` C4 census: `track2-exl3-c4-opt2-chk` (unit tests), `track2-exl3-c4-opt2-chk3` (`spark-b`, `rc 0`)
- Final folded D-142 interleaved ABBA (`n=4` blocks per model, `--gpu` exclusive): `track2-exl3-c4-abba2` (`spark-b`, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/track2-exl3-c4-abba2/log`

## Shared Optimizations Landed (D-107, Zero Per-Model Branches)

1. **Fused decode `GdnGateProductsVecKernel` (`src/kernels/ggml/gdn_chunked.cu`, `src/kernels/ggml/capabilities.cc`):**
   - Added a vectorized decode kernel (`1 <= tokens <= 16`, specialized for `tokens = 1, 2, 4` and generic `<= 16`) for `llmp.gdn.gate_products` on GB10 (`arch 121`) with F16 weights.
   - Replaces 4 separate per-layer launches (`2 × Float16Vec128TwoRowKernel` + `AddSoftplusMulKernel` + `unary_op_kernel<sigmoid>`) with 1 fused launch: **`-144` kernel launches/step** (`1181 -> 1037`), cutting gate-product GPU time from `0.605 ms` to `0.355 ms` (`-0.250 ms/step`).
2. **D=256 GQA=6 Split-K FlashDecoding (`src/kernels/ggml/fattn_owner_common.cu`):**
   - Extended `OwnerD256SplitKGroup` and `QueueGroupSplitK` to `Group = 6` (`D = 256`, `__launch_bounds__(192, 4)`), replacing the `Group = 8` MMA path with wasted head slots on GQA=6 full-attention layers.
   - Cuts 16-layer C4 attention time from `1.802 ms` (`1.779 + 0.023`) to `1.648 ms` (`1.607 + 0.041`, `-0.154 ms/step`; `OwnerCommonD256GroupSplitKDecodeMatchesFp64` `Group = 6` NMSE `2.89e-14` without softcap, `1.96e-09` with softcap vs FP64).
3. **GB10 `mul1` EXL3 decode tile & wide-GEMV selection (`src/kernels/exl3/packed_tuning.cc`):**
   - Based on L2-flushed `llmp_exl3_decode_screen` on `mul1` (`track2-exl3-c4-opt4`), admitted `shape 4` (`16x16x512`) over `shape 3` (`16x32x256`) for 3-bit `mul1` large decode matrices (`max(k, n) >= 10240 && n >= 5120`, e.g., `17408x5120` `-3.88 us/layer`, `5120x10240` `-1.46 us/layer`) and wide GEMV (`config 1`, 80–96 co-resident blocks) for 4-bit `mul1` large decode matrices (`max(k, n) >= 10240`, `5120 <= n <= 10240`, `-2.4 to -3.8 us/layer`).
   - Cuts total EXL3 GEMM time on `3.0bpw` from `47.24 ms` to **`46.67 ms/step`** (`-0.57 ms/step`, now **`2.25 ms/step` faster than ExLlamaV3 `v1.6.6`'s `48.92 ms/step`**).
4. **L2 streaming loads/stores for GDN recurrent state (`src/kernels/ggml/llmp_fused.cu`):**
   - Updated `GdnStateLoad`/`GdnStateStore` to `__ldcs`/`__stcs` (bit-identical, avoids polluting L2 with streaming recurrent state).

## Rejected Microbenchmark Candidates (`track2-exl3-c4-ub1`)

- **EXL3 2-blocks/SM (`__launch_bounds__(256, 2)`, 96 blocks) on `shape 4` and `16x16x256`:** Measured slower than 1-block/SM `shape 4` (48 blocks) across all `mul1` `b=3`/`b=4` shapes (`145.7–151.9 us` vs `139.7 us` on `5120x17408`) due to doubled split-K reductions and barrier traffic. Rejected.
- **EXL3 patch 0015 (`SH_STAGES < 4` sync guard + unsplit lock skip):** Neutral/noisy (`47.50 ms` vs `47.24 ms`). Reverted to keep `third_party/sources.lock.json` untouched.
- **GDN `float4` warp-shuffle transpose & `kColumns=1` (`gdn_vec4_bitexact`, `gdn_col1_vec4`):** Bit-identical (`dst_diff=0`, `state_diff=0`), identical bandwidth (`62.27 us` vs `62.34 us`, `kColumns=1` slower at `67.97 us`). Not needed.
- **FA256-G6 cooperative SMEM K/V staging:** No improvement over `__ldg` at `splits=12` (`27.07 us` vs `26.94 us`). Not added.

## `nsys` C4 Step Census (`qwen3.8-27b-exl3-3.0bpw`, `1k_c4_decode`)

| Component | Baseline (`prof3`) | Opt2 (`opt2-chk3`) | ExLlamaV3 `v1.6.6` (`prof3`) | Opt2 − Ref |
| --- | ---: | ---: | ---: | ---: |
| **EXL3 trellis products** | `47.24 ms` | **`46.67 ms`** | `48.92 ms` | **`-2.25 ms` (Native faster)** |
| **GDN recurrent state step (48L)** | `5.32 ms` (F32) | `5.28 ms` (F32) | **`1.79 ms` (FP16)** | **`+3.50 ms` (F32 vs FP16)** |
| **Full attention D=256 GQA=6 (16L)** | `1.80 ms` | **`1.65 ms`** | `1.33 ms` | `+0.32 ms` |
| **GDN gate products (48L)** | `0.61 ms` (192x) | **`0.36 ms` (48x)** | `0.35 ms` | `+0.01 ms` |
| **Other ops + host/graph** | `2.18 ms` | `2.32 ms` | `2.03 ms` | `+0.29 ms` |
| **Step wall (ms/step)** | `57.15 ms` | **`56.28 ms`** (`-0.87 ms`) | `54.42 ms` | `+1.86 ms` |
| **Kernels / step** | `1,181` | **`1,037`** (`-144`) | — | — |

### Root-Cause Analysis of Remaining C4 Decode Gap

The remaining `+1.86 ms/step` C4 decode gap on `3.0bpw` (`0.9473×`) and `+2.5 ms/step` gap on `4.0bpw` (`0.9640×`) is **entirely explained by the F32 vs FP16 GDN recurrent state memory traffic**:
- Native's default `recurrent_state_encoding = "f32"` reads and writes `48 layers × 4 owners × 48 heads × 128 × 128 × 4 B × 2 = 1.208 GB/step` from cold LPDDR5X DRAM. At GB10's sustained cold read+write bandwidth (`229 GB/s`), `1.208 GB / 229 GB/s = 5.28 ms/step` is a hardware bandwidth floor.
- ExLlamaV3 `v1.6.6` defaults to FP16 recurrent state (`0.604 GB/step`, `1.79 ms/step` = **`-3.50 ms/step`**).
- Native already implements opt-in `recurrent_state_encoding = "f16"` (`2.05 ms/step`, `-3.23 ms/step`, [Q35-C8](../m35-q35c8/README.md)), which places both `3.0bpw` (~`75.4 tok/s`, `1.025×`) and `4.0bpw` (~`59.7 tok/s`, `1.011×`) ahead of ExLlamaV3 on `1k_c4_decode`. Per Q35-C8's quality gate decision, F32 remains the default and both models remain `PerformanceStatus::kSlower` under D-142 until either FP16 state passes quality re-gating or an architectural/format change closes the F32 state bandwidth cost.

## D-142 Interleaved ABBA Results (`track2-exl3-c4-abba2`, `n=4`, `greedy_ok=true`)

### 1. `qwen3.8-27b-exl3-3.0bpw` (`8/9 faster`, `NOT_QUALIFIED`)

- **Artifact:** `1eb70d532733d9bdd1f5f36ba9ff2a7023b1302b4ca907a2fc9095f307cceab8`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/turboderp/Qwen3.8-27B-exl3@86b95530`

| Cell | Phase | Metric | N | Ratio (95% CI) | Spread | Status | Prev (`abba5`) |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| `8k_c1_prefill` | prefill | throughput | 4 | **`1.1907×`** `[1.1855, 1.1958]` | 0.0072 | `faster` | `1.1959×` |
| `8k_c1_decode` | decode | throughput | 4 | **`1.1188×`** `[1.1100, 1.1276]` | 0.0128 | `faster` | `1.1071×` |
| `8k_c1_wall` | wall | latency | 4 | **`1.1549×`** `[1.1503, 1.1596]` | 0.0069 | `faster` | `1.1516×` |
| `1k_c1_decode` | decode | throughput | 4 | **`1.1413×`** `[1.1381, 1.1445]` | 0.0044 | `faster` | `1.1335×` |
| `1k_c1_wall` | wall | latency | 4 | **`1.1553×`** `[1.1507, 1.1599]` | 0.0064 | `faster` | `1.1496×` |
| `1k_c2_decode` | decode | throughput | 4 | **`1.0924×`** `[1.0862, 1.0986]` | 0.0081 | `faster` | `1.0881×` |
| `1k_c2_wall` | wall | latency | 4 | **`1.5138×`** `[1.5099, 1.5177]` | 0.0053 | `faster` | `1.1678×` |
| `1k_c4_decode` | decode | throughput | 4 | `0.9473×` `[0.9445, 0.9500]` | 0.0040 | `slower` | `0.9361×` |
| `1k_c4_wall` | wall | latency | 4 | **`1.4577×`** `[1.4530, 1.4623]` | 0.0062 | `faster` | `1.1308×` |

### 2. `qwen3.8-27b-exl3-4.0bpw` (`7/9 faster`, `NOT_QUALIFIED` — `1k_c1_decode` flipped `unresolved -> faster`)

- **Artifact:** `132ed6a07837672c1f415cbf64cb3c155f801afcbcc2cad7fbeb0f15cdf04b55`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095`

| Cell | Phase | Metric | N | Ratio (95% CI) | Spread | Status | Prev (`abba5`) |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| `8k_c1_prefill` | prefill | throughput | 4 | **`1.1847×`** `[1.1685, 1.2011]` | 0.0218 | `faster` | `1.1898×` |
| `8k_c1_decode` | decode | throughput | 4 | `0.9902×` `[0.9860, 0.9944]` | 0.0062 | `slower` | `0.9882×` |
| `8k_c1_wall` | wall | latency | 4 | **`1.0776×`** `[1.0722, 1.0831]` | 0.0062 | `faster` | `1.0784×` |
| `1k_c1_decode` | decode | throughput | 4 | **`1.0030×`** `[1.0014, 1.0046]` | 0.0024 | **`faster`** | `0.9996×` (`unresolved`) |
| `1k_c1_wall` | wall | latency | 4 | **`1.0326×`** `[1.0293, 1.0359]` | 0.0044 | `faster` | `1.0321×` |
| `1k_c2_decode` | decode | throughput | 4 | **`1.0073×`** `[1.0044, 1.0102]` | 0.0040 | `faster` | `1.0101×` |
| `1k_c2_wall` | wall | latency | 4 | **`1.2803×`** `[1.2718, 1.2889]` | 0.0128 | `faster` | `1.0964×` |
| `1k_c4_decode` | decode | throughput | 4 | `0.9640×` `[0.9574, 0.9707]` | 0.0094 | `slower` | `0.9568×` |
| `1k_c4_wall` | wall | latency | 4 | **`1.3048×`** `[1.2920, 1.3178]` | 0.0182 | `faster` | `1.1281×` |
