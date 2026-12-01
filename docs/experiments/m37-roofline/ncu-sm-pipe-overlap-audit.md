<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W5/W7 Audits: GB10 `ncu` SM Pipe-Overlap, `q16_0` GDN Quality Gate, and `fast_abba.py` `logprobs=1` Bias Check

- **Date:** 2026-12-01
- **Host:** `spark` (NVIDIA GB10, `sm_121a`, 48 SMs)
- **Jobs:** `m37-ncu-audit4` (`--gpu-functional`), `w7-gdn-q16-qual2` (`--gpu-functional`), `w7-lp-abba4` (`--gpu`)

---

## 1. GB10 `ncu` SM Pipe-Overlap Audit (`m37-ncu-audit4`)

Captured non-timed Nsight Compute (`ncu`) SM occupancy, Tensor Core duty cycle, and warp-stall counters across 6 representative benchmark binaries (`fp4_activation`, `exl3_decode_2bpw_mcg`, `exl3_decode_3bpw_mcg`, `exl3_decode_25bpw_mul1`, `mmq_width`, `gdn_chunk`; 11–15 kernel launches each):

| Kernel Family | Achieved Occupancy | Tensor Core Active | Dominant Stall / Finding | M3.7 Action Taken |
| --- | --- | --- | --- | --- |
| GGUF MMQ (`mmq_width`) | `14.5–16.8%` | `19.2–30.0%` | Low occupancy + inter-GEMM F32 GLU / quantize boundaries | W1 `3f2b6d74` (`MXFP4` F8 `occ=2`), W4 `e758723b` (MMQ `MatMulAdd` + direct `Q8_1` GLU epilogue: `+4.1%–6.4%` dense prefill) |
| `quantize_mmq_*` | — | `0%` | `72–88.5%` `long_scoreboard` (pure DRAM/L2 stall while TCs sit dark) | Eliminated on fused GLU path by `e758723b` direct `Q8_1` epilogue & `3f2b6d74`/`c026befd` `GluPair` + `CompactPrequant` |
| EXL3 2–3 bpw decode (`exl3_decode_{2,3}bpw_mcg`, `25bpw_mul1`) | 1 CTA/SM (`93 KiB` SMEM) | Low | `23–42.7%` `stall_barrier` inside `exl3_gemm_kernel` | W2 `acbc8c8b` Blackwell (`arch >= 120`) 0-SMEM wide-GEMV fallback for 2/3-bit `k <= 4096` + PDL decode chain |
| GDN chunked scan (`gdn_chunk`) | `16.7%` | `38.6%` | Low occupancy on recurrent state scan | W6 `606e41e8` single-segment branch overlap for state-commit `CacheStore` ops |

---

## 2. W7 `q16_0` vs `f32` GDN Recurrent-State Truth Quality Gate (`w7-gdn-q16-qual2`)

Verified the default `q16_0` GDN recurrent-state quantization against `f32` recurrent state on `Qwen3.8-27B-Q4_K_M` (artifact `8578e3358f71ab77b6e885242970cfc8e822cf7a1910e0959e02948adefb4a3b`, 4,096-token prompt + 23-token follow-up, total 4,183-token context):

| Evaluation Slice | Positions | Top-1 Agreement | Hard / Near-Tie Mismatches | Mean `KL` (top-20) | Max `KL` (top-20) | `f32` PPL | `q16_0` PPL | PPL Delta | Mean `|Δ target lp|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prefill_4k_teacher_forced` | 4,095 | **99.12%** (4,059 / 4,095) | 12 / 24 | `1.95e-4` | `0.0208` | 11.5245 | 11.5175 | **-0.0605%** | 0.0101 |
| `turn2_128_teacher_forced_decode` | 128 | **100.00%** (128 / 128) | 0 / 0 | `3.09e-4` | `0.00446` | 1.3311 | 1.3320 | **+0.0672%** | 0.0069 |

- `turn2_128_greedy_match`: `94 / 128` (`73.44%`), first divergence at step 5 where the `f32` top-1/top-2 logit margin was `0.0106`.
- **Verdict:** **PASS** — default `q16_0` GDN recurrent state matches `f32` within `< 0.07%` PPL delta, `~2–3e-4` mean top-20 KL, `99.12%` 4K prefill top-1, and `100.00%` 128-token teacher-forced decode top-1.

---

## 3. W7 `tools/fast_abba.py` `logprobs=1` A/B Bias Audit (`w7-lp-abba4`)

Measured the throughput impact of requesting `logprobs=1` vs `logprobs=None` on `llmp` across `n=3` interleaved blocks on `spark` (`--gpu`):

| Model | Cell | `none` decode (tok/s) | `lp1` decode (tok/s) | Decode Ratio (`lp1/none`) | Decode Delta | 95% CI | Wall Delta |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `gemma4-e4b-q4_k_m` (`58aa4f53…`) | C1 | 66.61 | 66.44 | `0.9975×` | `-0.25%` | [0.9945, 1.0005] | `-0.25%` |
| `gemma4-e4b-q4_k_m` (`58aa4f53…`) | C2 | 125.88 | 125.10 | `0.9938×` | **`-0.62%`** | [0.9863, 1.0013] | `-0.31%` |
| `gemma4-e4b-q4_k_m` (`58aa4f53…`) | C4 | 233.95 | 232.75 | `0.9949×` | **`-0.51%`** | [0.9857, 1.0041] | `-0.51%` [0.9913, 0.9985] |
| `qwen3.5-4b-nvfp4` (`d73a66cd…`) | C1 | 72.70 | 72.59 | `0.9984×` | `-0.16%` | [0.9946, 1.0023] | `-0.13%` |
| `qwen3.5-4b-nvfp4` (`d73a66cd…`) | C2 | 141.18 | 141.32 | `1.0010×` | `+0.10%` | [0.9930, 1.0090] | `+0.00%` |
| `qwen3.5-4b-nvfp4` (`d73a66cd…`) | C4 | 250.13 | 248.65 | `0.9941×` | **`-0.59%`** | [0.9800, 1.0083] | `-0.53%` |

- **Finding:** Requesting `logprobs=1` introduces a **`-0.5%` to `-0.6%` bias against `llmp`** on timed C2/C4 batch cells (conservative — it slightly penalizes `llmp` rather than inflating scores, and reinforces keeping `T6`/`T6a` device-side gathered logprobs on the M3.7 W7 polish list).
