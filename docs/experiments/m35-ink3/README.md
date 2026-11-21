<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-3: Inkling 2 attention extras, short convolutions, MoE parameters (in progress)

Slice INK-3 of the INK plan item (docs/plan.md). State on 2026-11-21: the goldens, the IR
pieces and INK-3a's components (`conv.short`, `embedding.token`'s weighted norm, `ffn.moe`'s
softcapped SwiGLU; the unpadded head needed no change) are built and gated; the attention
options are INK-3b.

## Goldens (independent reference, real weights)

[golden.py](golden.py) (run by [run.sh](run.sh), spark-b job `ink3-golden`, rc 0) runs the
module classes of transformers PR #51050 at `6173a2f679ff4ed393afc499aefc569da7e68bc1`
(generated `models/inkling2_loop/modeling_inkling2_loop.py`, eager attention and experts) on
`thinkingmachines/Inkling-2-Mini@ed40e7da` weights, FP32 with TF32 off (truth) and BF16 (the
reference's own precision spread; the PR's `_keep_in_fp32_modules_strict` parts stay F32).
Inputs: real tokens of `m35-ink/prompts-depth.json` through embed and embed_norm, then each
layer's own pre-norm; layer 5's true input needs the full model, so it reads the same stream.
Output: `spark-b:~/.local/share/llmp/references/m35-ink3/golden/<case>/` (manifest.json,
row-major `.f32`/`.i32`), every weight read as F32 under its checkpoint name in `golden/weights/`,
distances in `summary.json`; the PR tree is kept beside it (`transformers-6173a2f6/src`).

Cases (T rows from position 0; P rows given as prior state): `attn0` (layer 0, sliding, T 1104,
P 1100), `attn5` (layer 5, full: dynamic K/V convolution, log scaling; T 1104, P 1100),
`attn5far` (layer 5, T 9004, P 9000: log scaling active, relative bias zero past 1024), `sconv0`
(layer 0 `attn_sconv`, T 64, P 60), `moe0` (layer 0 MoE, T 64), `embed` (64 ids), `head`
(4 rows; logits over the unpadded 200,058 rows: the PR drops the padded unembed rows on load,
`Inkling2UnpadVocab`, core_model_loading.py:856, and they are not zero in the checkpoint).

BF16 against FP32 (max |a-b| / max |a|, RMS(a-b) / RMS(a)): attn0 out 0.0109 / 0.0070; attn5
out 0.0259 / 0.0105; attn5far out_tail 0.0078 / 0.0084; sconv0 y 0.0045 / 0.0022; moe0 y
0.0040 / 0.0039 (same experts selected on all 64 rows); embed y 0.0027 / 0.0016; head logits
0.0026 / 0.0022 (argmax equal on 4 rows). Gate for our CPU reference and GPU lowering (written
before any run): each output's distance to the FP32 truth within the BF16 run's distance on
both metrics.

Op order in the PR (`modeling_inkling2_loop.py` lines): embed_norm is Olmo2-style
`weight * (x * rsqrt(mean(x^2) + eps))` (1245-1246, 744); q: linear, times `q_l2_clip.scale`, L2
clip `x * min(1, 22.627 / (|x| + 1e-6))` (200), then on full layers times `1 + 0.1 log(max((pos +
1) / 8192, 1))` (235, 217); k: linear, short convolution, L2 clip without scale; v: linear, short
convolution, unweighted RMS norm (eps 1e-6, 75); sliding layers' convolution `(conv(x) + x) /
sqrt(5)` (392), full layers' `(sum_lag (static_w[lag] + weight_proj(k input)[head, lag]) x[t -
lag] + x) / 3` (454); relative bias: `wr_du`, scale, L2 clip 8 (log scale on full layers), `@
proj [16, 1024]`, gathered by distance, zero outside [0, 1024) (270; extent 1024 on sliding
layers too, 557); logits `q k^T / sqrt(128) + bias + mask` with the per-row sink logit
`sink_proj(x)` as an extra column, F32 softmax, sink column dropped (134, 619); output
`wo_ud(attn * sigmoid(gate_attn(x)))` (541); a sliding query sees 1024 positions, itself
included (masking_utils.py:97). Router: sigmoid scores, top-8 of score + bias, weights the
unbiased scores normalized (+1e-20), times 8 (1169-1171); experts `softcap4(g) sigmoid(g)
softcap25(u)` in F32, F32 accumulation. NVFP4 experts (core_model_loading.py:772-816):
`E2M1[nibble] * F8E4M3 block scale (16 values) * amax[e] / outer_scale_denominator` (2688),
even element in the low nibble; w13 rows interleave gate and up (vLLM agrees:
`vllm/models/inkling2/nvidia/moe.py:209-213`, `ops/nvfp4.py:133-135`, `ops/activation.py:222`).

## IR pieces (worktree, workstation-tested)

`ir::UnaryFn::kLog` and the primitive `relative_bias` (table F32 [E, H, R], q_pos I32 [R],
cell_pos I32 [C] -> F32 [C, R, H], the table's value at distance q_pos - cell_pos in [0, E),
+0 elsewhere and at empty cells), with the reference executor, the GGML custom op
`llmp.relative_bias` and its CUDA kernel. Tests `IrTest.RelativeBiasHasAStrictTypedContract`,
`ExecTest.RelativeBiasCopiesTheTableAtInRangeDistancesOnly`, `ExecTest.LogIsTheNaturalLog`,
`GgmlOpsRelativeBiasGpu` (bit-exact at E 1024, H 24, R 37, C 2100) pass on the workstation
(native, RTX 3080 Ti); the spark-b build and GPU run are queued (`ink3-ir-build4`).

## Components and their gate (INK-3a)

`conv.short` (components/short_conv.cc), `embedding.token` `norm_weight`, `ffn.moe`
`silu_softcap` (`gate_softcap`, `up_softcap`), each with synthetic catalog cases
(`ComponentsCatalogGpuTest`: every encoding, a decode and joined owners for `conv.short`), and
`inkling_golden_gpu_test` on the dumps (the catalog's GPU harness, `catalog_token_gpu.h`, with a
`TokenFixture`). Distances to the FP32 truth (max-rel / RMS-rel), the bound the BF16 run's on
the same rows:

| Case | GPU | CPU reference | BF16 bound |
| --- | --- | --- | --- |
| sconv0, rows 60..63 over the dumped history | 0 / 0 | 1.05e-7 / 4.9e-8 | 4.54e-3 / 2.13e-3 |
| sconv0, rows 0..63 from an empty history | 0 / 0 | 8.7e-8 / 4.4e-8 | 4.47e-3 / 2.20e-3 |
| embed (64 ids, embed_norm weighted) | 1.01e-7 / 4.4e-8 | 1.12e-7 / 7.3e-8 | 2.70e-3 / 1.63e-3 |
| head (4 rows, 200,058 unpadded rows, softcap 30) | 7.1e-6 / 3.2e-6 | 2.3e-7 / 1.4e-7 | 2.64e-3 / 2.19e-3 |
| moe0 (64 rows, F32 router + bias, route scale 8; F32 experts) | not run | 1.74e-7 / 1.81e-7 | 3.99e-3 / 3.91e-3 |
| moe0 over the checkpoint's NVFP4 experts (INK-3b) | 1.44e-3 / 1.82e-3 | 1.74e-7 / 1.81e-7 | 3.99e-3 / 3.91e-3 |

All pass (workstation RTX 3080 Ti, native build; spark-b: see the hand-back). The head is
`head.linear` with `rows` 200,058 over the padded table and the stage softcap 30: no new code.
The MoE's GPU arm waits for the checkpoint's NVFP4 experts: GGML's routed products take
quantized experts only (capabilities.cc `kQuantExperts`), and the dump's experts are the PR's
F32 dequantization. Found on the way: an F32-accumulated (`router_f32`) router product over a
quantized router weight refuses to lower ("a Q8_1 product input that is no preparation",
kernels/ggml/lower.cc); INK-3a ran the catalog case without the flag, INK-3b fixes it (below).

## INK-3b: the MoE's NVFP4 experts on the GPU (2026-11-21)

The checkpoint's routed experts (`w13_weight` U8 [128, 2304, 1152], `w13_weight_scale` F8_E4M3
[128, 2304, 144], `w13_weight_amax` F32 [128], `w13_weight_outer_scale_denominator` F32 [1]; `w2`
alike) are output-major rows of K / 2 code bytes and K / 16 block scales. Our split NVFP4
(`Layout::kSplit`, codes, UE4M3 block scales, an F32 tensor scale a stack and matrix) holds them as
stored, with w13's interleaved rows de-interleaved (gate rows, then up rows: the component's
stacked convention, an import row relayout as `AffinePackKind::kDeinterleaveRows`) and the tensor
scale `amax[e] / 2688` (one F32 division, as the PR's). No decoder change: the reference decoder
(`kernels/reference/decode.cc`, low nibble first) gives **0 of 679,477,248 (w13) and 0 of
339,738,624 (w2) values different** from the PR's own dequantization (the dump's F32 experts,
`Inkling2LoopDequantizeExperts` + `Interleave`). The reader binding of these names (`w13_weight`,
`_amax`, `_outer_scale_denominator`) is the Inkling mapping's (INK-4): today's stacked ModelOpt
reader takes `gate_up_proj`/`down_proj` with `_weight_scale_2`.

`inkling_golden_gpu_test` reads them from the staged checkpoint ($LLMP_INK_CHECKPOINT, else
`<models>/models/thinkingmachines/Inkling-2-Mini@ed40e7da`) and runs moe0 through the catalog
harness lowered with the build's resident decoder sources (`TokenFixture::decoders`: GGML's
implementations plus `DecodeResidentSelectedSource`, as a serving backend lends them; multi-part
weights through `TokenFixture::parts`). **Gated (spark-b, 2026-11-21): passes**, 1.44e-3 / 1.82e-3 against the BF16
run's 3.99e-3 / 3.91e-3 (`SoftcappedMoeOverNvfp4ExpertsMatchesTheFp32Truth`; both products
`llmp.decode.grouped.nvfp4.split`). The CPU reference over the same experts is 1.7e-7: the GPU's
distance is the grouped kernel's own arithmetic (its tile kernel's narrowed MMA operands,
templates.cuh `TileKernel` over the decoder's non-F32 `Mma`), within the reference's precision
spread. Two harness gaps closed on the way: a
routed-expert role (rank 3) is now an expert array in `components::BuildComponent`, as a serving
binding marks it (`spec::WeightBinding::experts`), so the grouped selection sees its expert
weight; and the harness binds each expert part as serving's `Addresses::expert_part` does (its
experts packed at one pitch). The resident grouped call carries no route, so `BoundGraph::Run`
suffices: no routed funder or segmented run. The decoder's bit-exact check is its own test
(`Nvfp4ExpertsDecodeToThePrsDequantizationBitForBit`).

Also: `components::BuildComponent` binds every part a role's format stores (it bound one data
part); a Q8_1-prepared product lowers under an F32 accumulation (`router_f32`; kernels/ggml/lower.cc,
whose prepared MMVQ sums in F32: GGML's own MMVQ/MMQ over a quantized weight quantizes the input
to Q8_1 whatever the requested accumulation, so the router's arithmetic is unchanged), and a
product with a hint stays out of the prepared group (planner/fusions.cc `VecQInputsMatch`); so the
catalog's Inkling MoE case now runs `router_f32` over every router encoding (Q8_0, Q4_0 included)
on the GPU; `ShortConvCommitTest.AVerifysCommitLeavesTheHistoryItsKeptRowsWould`
(components_qwen38_test.cc): a two-owner verify writes no history, and its commit of the kept rows
leaves the history a plain step of those rows does, bit for bit.

Step cost of the softcapped SwiGLU from primitives (one layer-0 MoE step, NVFP4 experts, R
one-row owners; `SoftcappedMoeStepCostAgainstPlainSwiGlu`, LLMP_INK3_TIMING=1, spark-b `--gpu` job
`ink3c-cost`, 2026-11-21; best of 5 x 200 eager replays, not captured): softcapped against plain
SwiGLU 342.6 / 322.7 us at R 1 (1.061x), 324.5 / 335.3 (0.968x) at R 2, 353.6 / 347.1 (1.019x) at
R 4, 379.1 / 372.4 (1.018x) at R 8. Both arms run the same two `llmp.decode.grouped.nvfp4.split`
products; the softcapped arm replaces `ggml.swiglu` with 11 elementwise launches. At most 6% of
the block, within the run-to-run spread at R 2 (where the order flips): no plan item now; a fused
softcapped GLU (the GLU kind carrying both caps) is the paper cut to take when Inkling's serving
decode is measured end to end (INK-4).

## Open (the rest of INK-3)

The `attention.dense` options, gated on attn0, attn5 and attn5far by the same runner. Present
already: the sigmoid output gate from the normed input (`separate_output_gate`), V's unweighted
RMS norm (`v_norm`), explicit scores. To add, generic and behind spec parameters: a per-head
learned q scale with the L2 clip `x · min(1, c / (|x| + 1e-6))` (c = 22.627 for q, 8 for the
relative states), the K clip without scale, log scaling `1 + 0.1 log(max((pos + 1) / 8192, 1))` of
q and of the relative states on full layers (F32 positions), separate k/v input convolutions
(static `(conv(x) + x) / sqrt(5)` on sliding layers; dynamic `(sum_lag (static_w[lag] +
weight_proj(x_in)[head, lag]) x[t - lag] + x) / 3` on full layers) with a per-visit history
committed after a verify (as `conv.short`), the relative bias in the explicit-scores path
(`wr_du`, scale, clip, `@ proj [16, 1024]`, `relative_bias` with the table permuted to [distance,
head, row]; a padded mask's first R rows viewed before broadcasting), and per-row sinks
(`sink_proj(x)`) as an extra score column.
