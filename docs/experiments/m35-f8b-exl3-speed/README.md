<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F8b: Mistral Small 4 EXL3 against ExLlamaV3 v1.6.6 (M3.5, 2026-11-18)

F8 (`4e57f688`) left Mistral Small 4 119B EXL3 unserved: at depth 7,680 on spark-b, prefill was
0.37x (2.03 bpw) and 0.40x (4.03) of ExLlamaV3 v1.6.6 and decode 0.86x and 0.89x
([F8 section 4](../m35-f8-mistral-small-4/README.md#4-speed-spark-b---gpu-job-f8-spd4-2026-11-18-spark-native-build-of-main-3e1ce1a3-mla320-plus-this-slice)).
Pre-registration: [prereg.json](prereg.json) (written before any run of the new arm). Scripts:
[run.sh](run.sh) (modes in its header), [exl3_prefill.py](exl3_prefill.py) (ExLlamaV3's
torch.profiler census, the method of [D2f-1e](../m35-d2f1e/README.md)). Raw outputs stay
outside Git (`~/.local/share/llmp/m35-f8b` on each Spark).

## 1. What ExLlamaV3 runs at prefill (spark, `f8b-prof1`, 2.03 bpw, 7,680 tokens in 2,048-token chunks)

Kernel time under torch.profiler, one 7,680-token prefill (3.33 s of kernels; the unprofiled
prefill is 2,280 tok/s, 3.37 s):

| Kernel | Launches | ms | What |
| --- | --- | --- | --- |
| `exl3_moe_kernel<2, 128, 2, 64>` | 140 | 1,266 | fused routed MoE, experts above 32 rows, 64-row tile |
| `exl3_moe_kernel<2, 128, 2, 32>` | 140 | 248 | same, 17 to 32 rows |
| `exl3_moe_kernel<2, 256, 2, 16>` | 137 | 163 | same, up to 16 rows |
| `exl3_moe_gather_kernel` | 140 | 116 | the slots summed in k order |
| `_mla_prefill_mha_kernel` (Triton) | 216 | 413 | MLA attention |
| cuBLAS/CUTLASS F16 GEMMs (nvjet, cutlass 256x128) | ~1,800 | ~520 | the dense linears after reconstruction |
| `reconstruct_had_kernel`, `reconstruct_had_batch_kernel` | 1,779 | 179 | dense and shared-expert weights to F16 |
| norms, RoPE, adds, copies | | ~250 | |

The routed experts never leave their trellis: upstream's fused MoE kernel (expert groups of 8
blocks; each group draws an expert, gathers and rotates its rows, runs gate/up, the GLU, down
and the output rotation over all of them, and stores each assignment's weighted row to a slot).

Ours (main): every expert reconstructed to F16 once a chunk and multiplied by CUTLASS's grouped
GEMM (D2f-2b's `exl3.device.moe.matmul_id.grouped`): 128 experts x 3 x 4,096 x 2,048 F16
weights, 6.4 GB written and read a layer a chunk. (Census of ours: below.)

## 2. Change: ExLlamaV3's fused prefill MoE (`exl3.device.moe.fused`)

Patch [0011](../../../third_party/patches/exllamav3/0011-llmp-moe-fused.patch) compiles upstream's
`exl3_moe_kernel` instance units (MCG and mul1, every integer rate, the three half rates, the
runtime-rate `k0` kernel for mixed gate/up/down rates, the mul1 32- and 64-row tiles) and ports
the launch and the deterministic gather (`llmp/llmp_exl3_moe_fused.cu`). One upstream change: an
expert with more rows than the temp buffers hold (256) runs in 256-row windows, a group barrier
between them, where upstream hands it to its reconstruct tiers. Llmpalooza's side
(`src/kernels/exl3/`): a prepare launch builds the routing on the device (counts, first slots, the
rows sorted by expert in assignment order by one warp, so slots never depend on scheduling), the
pointer tables and the F16 input; the fused launches run the tiers upstream's caller runs (mul1:
experts above 32 rows at the 64-row tile, 17-32 at 32, the rest at 16; MCG: the 16-row tile); the
gather sums each token's slots in k order. The expert counts never leave the device, so the step
captures. It is a new implementation of `ir::FusedKind::kRoutedExperts` from 9 tokens (the decode
MoE keeps 1-8), on the GB10 only (where it was measured), not row-invariant (D-092 verify plans
keep the per-pair products).

Unit (`ComponentRunnerExl3Gpu.Exl3FusedMoeCoopMatchesReference`, GB10, job `f8b-ut1`): six new
cases (16/32/64-row tiers, mixed rates, a half rate, MCG, 264 rows an expert = a 256 + 8 window)
against the FP64 forward of the independent CPU decoder: relative RMS 7.9e-4 to 9.1e-4 (bound
1.5e-3, the routed products'), and a second run repeats each output bit for bit. On the RTX 3080
Ti (sm_86) the same cases measured 2.0-2.5e-3: upstream's GEMM inner accumulates in F16 there
(`EXL3_GEMM_H_ACC`, sm_860 only); one more reason the declaration is GB10-only.

## 3. Ours after the change (spark, `f8b-s1`, nsys, one 7,680-token prefill, 2.03 bpw)

4.83 s (1,589 tok/s; main 847 at the same depth in F8). Per op against ExLlamaV3's census
(section 1, 3.33 s):

| Part | Ours (ms) | ExLlamaV3 (ms) | Note |
| --- | --- | --- | --- |
| routed MoE (fused tiers + gather + prepare) | 1,995 | 1,793 | 1.11x; our prepare 50 ms (one-warp placement) |
| MLA attention | 1,371 (`flash_attn_ext_f16<320, 256>`, 71 launches) | 413 (`_mla_prefill_mha_kernel`) | **3.3x**: ours attends in the absorbed latent form (K 320, V 256 a head); ExLlamaV3 expands kv_b at prefill and runs MHA (K 192, V 128) |
| copies, converts, concats, broadcast adds | ~660 | ~250 | F32/F16 glue around the MLA and the shared expert |
| dense linears (reconstruction + GEMM) | ~620 | ~700 | |

## 4. Crossover (spark, `--gpu` job `f8b-xo`, C1 prefill of 2,048 tokens at fixed chunks, 3 repeats an arm, main = refbuild of 4e57f688)

Prefill tok/s, median [min-max]; decode (128 tokens) unchanged in every cell (the decode MoE keeps 1-8 rows).

| Model, chunk (pairs an expert) | main | new | new/main |
| --- | --- | --- | --- |
| Mistral 4 2.03, 32 (1) | 113.7 [113.6-113.8] | 290.5 [289.6-295.8] | 2.56 |
| Mistral 4 2.03, 128 (4) | 64.4 [64.2-64.5] | 583.5 [575.8-585.2] | 9.06 |
| Mistral 4 2.03, 512 (16) | 218.2 [217.9-218.5] | 1,228.8 [1,224.0-1,232.2] | 5.63 |
| Mistral 4 2.03, 2,048 (64) | 634.5 [634.0-635.2] | 1,733.8 [1,728.2-1,734.7] | 2.73 |
| Gemma 4 26B-A4B g41, 16 (1) | 103.0 [103.0-103.2] | 451.0 [444.3-451.3] | 4.38 |
| g41, 64 (4) | 154.2 [153.6-154.6] | 1,081.8 [1,077.1-1,083.3] | 7.01 |
| g41, 512 (32) | 849.2 [845.7-849.9] | 2,009.2 [2,004.8-2,011.4] | 2.37 |
| g41, 2,048 (128) | 1,923.1 [1,920.1-1,929.9] | 2,416.1 [2,407.8-2,423.0] | 1.26 |
| g254, 64 (4) | 161.3 [161.2-161.8] | 1,203.1 [1,202.0-1,212.3] | 7.46 |
| g254, 512 (32) | 877.8 [876.5-881.3] | 2,017.1 [2,016.1-2,027.8] | 2.30 |
| g254, 2,048 (128) | 1,957.7 [1,952.3-1,964.1] | 2,350.3 [2,348.8-2,365.3] | 1.20 |

The fused product wins every cell with ranges apart (1.20x to 9.06x), against the per-pair product
below 4 pairs an expert and the grouped reconstruction above, so prereg.json's speed-feature rule
keeps it from 9 tokens with no further threshold. (Main's Mistral row at 128 is below its 32: the
per-pair product at 32 tokens, the grouped one from 128.)

## 4b. Serving cell (spark, `--gpu` job `f8b-s2`, 2026-11-18)

Mistral 4 2.03 at depth 7,680, the model's default chunk, C1 prefill then 128 decoded tokens, 3
repeats an arm, arms alternated new/main/new/main (main = refbuild of 4e57f688, new = this slice
on 4e57f688), the artifact's page cache dropped before each start. Median [min-max]:

| Arm | Prefill tok/s | Decode tok/s |
| --- | --- | --- |
| main | 842.4 [840.0-843.4] | 47.2 [47.1-47.6] |
| new | 1,566.4 [1,563.5-1,569.2] | 47.4 [47.3-47.5] |

Prefill 1.86x main with ranges apart; decode unchanged. Against ExLlamaV3 v1.6.6's 2,280 tok/s
at the same depth (section 1) prefill is 0.69x (was 0.37x); the line is 2,073 tok/s.

## 5. Decode against ExLlamaV3 (spark, nsys `nsys-decode-2-1024-new` and torch.profiler `exl3-prof-2-1024-g64-c2048`, 2.03 bpw, 1,024-token prompt)

Decode is unchanged by this slice (the decode MoE keeps 1-8 rows); this is the per-op diff behind
F8's 0.86x. Busy kernel ms per generated token: ours over the 32 steps between argmaxes,
ExLlamaV3 over the kernels launched once a layer a token (64 tokens; 16.76 ms profiled against
17.29 from its unprofiled 57.8 tok/s).

| Op group | ExLlamaV3 | Ours | Kernels |
| --- | --- | --- | --- |
| routed experts (K2) | 6.11 | 6.22 | both upstream's `exl3_moe_coop_a/b<2,2>`: parity |
| shared expert (K4) | 2.75 | 3.12 | upstream: fused `coop<4,2>`; ours: gate and up as `exl3_gemm_kernel<4>` at 1 row (1.94), down a GEMV |
| attention linears q_a, kv_a, q_b, o (K4) | 3.12 | 3.52 | upstream: `exl3_gemv_int8_sq<4,1>` (q_a, q_b, o), F16 GEMV (kv_a); ours: F16 GEMV, o as a GEMM at 1 row (1.55) |
| MLA core, RoPE, K/V write | 2.33 | 2.82 | upstream's Triton/CUDA MLA decode; ours GGML flash attention plus F16 copies and matvecs |
| norms and glue | 0.36 | 1.04 | ours 655 launches a token against 109 (copies, converts, broadcast adds) |
| lm_head (K6) and sampling | 1.75 | 1.81 | upstream `exl3_gemv_int8_sq<6,1>`; ours `exl3_gemm_kernel<6>` at 1 row: parity |
| total | 16.76 | 18.66 | |

- **Int8 GEMV.** ExLlamaV3 1.6.6 decodes mul1 tensors (K at most 6 on Blackwell, n a multiple of
  256, 1-2 rows) with `exl3_gemv_int8`: mode 1 quantizes the activations to int8 and adds an
  error-feedback residual pass (about 15-16 effective bits), mode 2 (the default,
  `EXL3_INT8_GEMV` unset; what ran here, `residual=false`) is plain int8 activations, about 0.9%
  output RMS deviation. Ours keeps F16 activations everywhere, closer to the truth. By rule 11 a
  mode-2 path is a quality-for-speed trade and can only be a per-alias opt-in, off by default;
  mode 1 could be a default only if a quality gate shows it keeps quality.
- **K4/K6 at 1 row.** Our upstream GEMV covers K2-4 only, and its shape rule (`n/32` blocks
  against the co-resident narrow count) sends o (4,096 x 4,096) and the shared gate/up (4,096 x
  2,048) to the multi-row GEMM at 1 row: 3.49 ms a token. lm_head K6 as a GEMM is at parity
  with upstream's int8 GEMV (+0.03 ms), so the K6 question is moot here; the K4 levers are a GEMV
  for those shapes (o about +0.09 ms against upstream's int8 kernel) and a fused shared expert
  (+0.36 ms). The rest of the 1.9 ms gap is MLA decode and glue (about 1.1 ms).

## 6. Quality, reproducibility and dense plans (final tree: main ae769881 plus this slice)

Script: [quality.sh](quality.sh). Every native dump below runs the fused MoE (512-row chunks, or
the stated chunk); bounds are the committed F8 and D2f-2 files, unchanged.

**Mistral Small 4 EXL3 against ExLlamaV3 v1.6.6** (spark-b, jobs `f8b-mref`, `f8b-mnat2`,
`f8b-mdiag`). F8's prompts were regenerated from the same corpus under the EXL3 checkpoint's own
tokenizer (no BOS, first 1,024 / 8,192 IDs); ExLlamaV3's four geometries re-dumped. PPL change %,
mean |dNLL|, hard mismatches; bounds short/depth 2.03 1.0/0.095/7 and 1.0/0.069/14, 4.03
1.0/0.093/8 and 1.0/0.077/13:

| Cell | c0 | c512 | c64 | c8 |
| --- | --- | --- | --- | --- |
| 2.03 short | -0.23, 0.064, 3 | +0.00, 0.058, 4 | -0.23, 0.072, 6 | -0.21, 0.060, 2 |
| 2.03 depth | -0.08, 0.050, 7 | +0.10, 0.051, 7 | -0.11, 0.054, **17 (fail)** | +0.11, 0.052, 8 |
| 2.03 depth, main ae769881 | +0.00, 0.046, 3 | +0.18, 0.051, 4 | -0.03, 0.054, 11 | +0.19, 0.049, 3 |
| 4.03 short | +0.43, 0.069, 4 | +0.01, 0.064, 3 | +0.10, 0.067, 1 | +0.06, 0.065, 3 |
| 4.03 depth | -0.03, 0.059, 5 | +0.13, 0.060, 13 | +0.11, 0.061, 7 | +0.15, 0.059, 9 |

One cell fails on hard mismatches only (17 > 14; ExLlamaV3's own pairs reach 11 on these
prompts, c64 against c0). Hard mismatches count top-1 disagreements with one engine's arithmetic,
so by rule 11 the cell was re-gated on quality against the text before any refusal
([prereg-quality.json](prereg-quality.json), written before the numbers): text mean NLL at most
ExLlamaV3's worst geometry plus a quarter of its range, text top-1 accuracy at least its worst
minus a quarter.

| Cell | ExLlamaV3 NLL range | bound | new | main | ExLlamaV3 top-1 range | bound | new | main |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2.03 short | 2.5968-2.5992 | 2.5998 | 2.5968 | | 0.4849-0.4907 | 0.4834 | 0.4907 | |
| 2.03 depth | 2.7337-2.7359 | 2.7364 | 2.7348 | 2.7356 | 0.4565-0.4572 | 0.4563 | 0.4589 | 0.4588 |
| 4.03 short | 2.5432-2.5474 | 2.5484 | 2.5475 | | 0.4839-0.4868 | 0.4831 | 0.4917 | |
| 4.03 depth | 2.6902-2.6920 | 2.6924 | 2.6917 | | 0.4642-0.4649 | 0.4640 | 0.4649 | |

Every cell passes: the fused prefill sits inside ExLlamaV3's own NLL spread and at or above its
best top-1 accuracy, and on 2.03 depth it is closer to the text than main. The failed agreement
cell stays recorded as failed.

**Gemma 4 26B-A4B EXL3, D2f-2's turn-format truth-spread gate** (spark, jobs `f8b-gt`, `f8b-gn`;
transformers BF16 sdpa truth regenerated by D2f-2's recipe, 5,115 text rows). Mean |dNLL| / hard /
PPL change %:

| Model (bound) | 64 rows | 512 rows | default chunk |
| --- | --- | --- | --- |
| g41 (0.194 / 90 / 0.912) | 0.1875 / 83 / -0.74 | 0.1868 / 82 / -0.72 | 0.1849 / 77 / -0.90 |
| g254 (0.485 / 515 / 2.169) | 0.4797 / 515 / 1.33 | 0.4804 / 504 / 1.29 | 0.4806 / 505 / 1.62 |

All six pass, inside D2f-2b's measured range (g41 0.1855-0.1877, g254 0.4785-0.4806).

**Reproducible at a fixed composition.** A second dump of the same prompts gave identical rows
(headers aside) for Mistral 2.03 short and depth, 4.03 short and depth, and Gemma g41 and g254 at
512 rows.

**Dense EXL3 plans** (`--debug-plans`, one 6K-token turn, kernel census): Gemma 4 31B EXL3
(`08e9bc6d…`, spark, job `f8b-gn`) and both Qwen2.5 0.5B EXL3 artifacts (`37ecc9d8…`,
`cc8cd682…`, spark-b, job `f8b-plb`) plan identically to main, so there is nothing to time.
