<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G5: TF32 products where they are quality-neutral

**Status (2026-11-13).** A float product may now be sealed as
`ir::ProductArithmetic::kTf32F32` (cuBLAS `CUBLAS_COMPUTE_32F_FAST_TF32`:
both multiplicands rounded to TF32, F32 accumulation and output). It is
granted per component, role, weight shape and device by D-126's evidence
join, never per model, and only where measured neutral against the exact-F32
forward ([D-135](../../decisions.md)). Qualified on GB10: the Qwen3.8 Flash
Next GGUF's three F32 product roles (GDN `alpha`/`beta`, HC `inject`, the
MoE `router`). DeepSeek V4 Flash's F32 products failed the same measure and
stay exact F32. Speed: [below](#speed).

## What the cost was

G1 (2026-11-06) made every F32 x F32 product compute in exact F32 (cuBLAS
default math, and F32 weights off MMF's TF32 tiles). That cost DeepSeek V4
2.0–2.5% and the Qwen3.8 GGUF 3.5–4.2% of prefill
([G1c](../m35-gpt-oss-120b/README.md#4b-g1-the-production-chunk-of-4096-and-cublass-tf32-2026-11-05)).

**Which products** (job `g5-plans2`, spark-b: one ~8K-token prefill per
family with `--debug-plans` on main `f2339d8a`'s refbuild; launches of
`ggml.mul_mat.cublas` per step):

| Family | Weight (K x N, encoding) | Role | A 4,096-row step | A 5-row step |
| --- | --- | --- | ---: | ---: |
| Qwen3.8 GGUF | 10,240 x 4, F32 | `hc.combine` inject (`hc_attn_inject`, `hc_ffn_inject`) | 94 | 96 |
| Qwen3.8 GGUF | 2,560 x 48, F32 | `attention.gdn` alpha, beta | 72 | 72 |
| Qwen3.8 GGUF | 2,560 x 512, F32 | `ffn.moe` router | 47 | 48 |
| DeepSeek V4 | 16,384 x 24, F32 | `hc.mix` fn (Sinkhorn) | 85 | — |
| DeepSeek V4 | 4,096 x 256, BF16 under `router_f32` | `ffn.moe` router | 42 | — |
| DeepSeek V4 | 4,096 x 64, F32 | `attention.mqa` idx_proj | 20 | — |

Rows 1–3 take MMVF (exact F32 FMA) and no cuBLAS product.

**What TF32 would save** (job `g5-profile2`, spark-b: a standalone cuBLAS
13.10 microbench at those shapes, best of five timed batches, F32 =
`cublasSgemm` on default math, TF32 = `cublasGemmEx` with
`CUBLAS_COMPUTE_32F_FAST_TF32`; µs a product, and ms a step for all
products of that shape):

| Shape (N x K) | Columns | F32 µs | TF32 µs | Saved a step |
| --- | ---: | ---: | ---: | ---: |
| Qwen inject 4 x 10,240 | 4,096 | 1,503 | 672 | 79.8 ms |
| Qwen inject 4 x 10,240 | 4 | 36.9 | 7.3 | 2.8 ms |
| Qwen alpha/beta 48 x 2,560 | 4,096 | 270 | 139 | 9.5 ms |
| Qwen router 512 x 2,560 | 4,096 | 841 | 297 | 26.1 ms |
| DeepSeek router 256 x 4,096 | 4,096 | 629 | 294 | 14.4 ms |
| DeepSeek idx_proj 64 x 4,096 | 4,096 | 514 | 241 | 5.7 ms |

The skinny F32 products run far from the SIMT peak in cuBLAS's F32 kernels;
the HC inject products alone are about 80 ms of a ~3.6 s 4,096-row Qwen3.8
GGUF step, most of G1's cost.

## Quality measure

Pre-registered in [prereg.json](prereg.json) before any arm ran
(`ec5e746b…`), with the DeepSeek addendum its own rule calls for
([prereg-ds-addendum.json](prereg-ds-addendum.json), `4edb99c0…`, written
after DeepSeek's first verdict and before its arms). Harness:
[g5_quality.py](g5_quality.py) (one fresh runtime an arm, K1's configuration
and long passage, ~15.8K teacher-forced targets). Truth: the exact-F32
forward at the production chunk of 4,096; its own variance: the same forward
at chunks 2,048, 1,024 and 16. A TF32 arm passes when its mean |ΔNLL| a
target, its NLL change and its last-2,048-target NLL change from the exact
forward (at the same chunk) are each within the largest the exact forward
shows between its own draws. Every arm ran on spark-b (GB10, driver
580.178.04, CUDA 13.5 / cuBLAS 13.10) from one runtime, main `d055fa90` plus
a scratch-only diagnostic (`LLMP_DIAGNOSTIC_G5_TF32`, never committed) that
switched the named shapes' cuBLAS F32 products to TF32. Aggregates and arm
records: [tf32-quality-evidence.json](tf32-quality-evidence.json) (the
evidence record's digest, `72391a94…`).

**Qwen3.8 Flash Next GGUF UD-IQ3_XXS** (15,834 targets; exact NLL 2.29345;
jobs `g5-q-qwen2`, `g5-q-qwen3`):

| Arm | Mean \|ΔNLL\| (bound 0.2239) | NLL change (≤ 0.00586) | Late NLL change (≤ 0.01798) | Verdict |
| --- | ---: | ---: | ---: | --- |
| exact, chunk 2,048 (draw) | 0.1799 | +0.00163 | −0.00705 | |
| exact, chunk 1,024 (draw) | 0.1775 | +0.00303 | +0.00370 | |
| exact, chunk 16 (draw) | 0.2239 | −0.00586 | −0.01798 | |
| all three roles TF32, 4,096 | 0.1782 | +0.00152 | −0.00698 | PASS |
| all three roles TF32, 16 (vs exact at 16) | 0.1602 | −0.00066 | +0.00607 | PASS |
| inject | 0.1796 | +0.00120 | −0.00536 | PASS |
| alpha/beta | 0.1747 | −0.00506 | −0.00932 | PASS |
| router | 0.1756 | −0.00017 | −0.01906 | PASS |

**DeepSeek V4 Flash 0731 UD-Q2_K_XL** (15,758 targets; exact NLL 2.49829;
jobs `g5-q-ds2`, `g5-q-ds3`, `g5-q-dspass`):

| Arm | Mean \|ΔNLL\| (bound 0.0814) | NLL change (≤ 0.00068) | Late NLL change (≤ 0.00485) | Verdict |
| --- | ---: | ---: | ---: | --- |
| exact, chunk 2,048 (draw) | 0.0616 | −0.00051 | −0.00485 | |
| exact, chunk 1,024 (draw) | 0.0778 | −0.00068 | −0.00042 | |
| exact, chunk 16 (draw) | 0.0814 | −0.00051 | +0.00093 | |
| all three roles TF32, 4,096 | 0.0752 | −0.00016 | −0.00210 | PASS |
| all three roles TF32, 16 (vs exact at 16) | 0.0844 | +0.00007 | −0.00800 | **FAIL** |
| hc fn | 0.0756 | +0.00009 | −0.00178 | PASS |
| router | 0.0759 | +0.00010 | +0.00017 | PASS |
| idx_proj | 0.0619 | +0.00080 | +0.00002 | **FAIL** |
| router + hc fn, 4,096 (addendum) | 0.0765 | +0.00074 | +0.00343 | **FAIL** |
| router + hc fn, 16 (addendum) | 0.0829 | −0.00038 | +0.00014 | **FAIL** |

By the rule, every Qwen3.8 GGUF role is adopted and no DeepSeek V4 role is.
DeepSeek's failures are narrow (within 10% of the bound) and the exact
forward's own draws are tight on that model (NLL within 0.0007), so TF32's
effect there is not shown neutral; it stays exact.

**A defect in the reference arms, and the rerun**
([prereg-reference-addendum.json](prereg-reference-addendum.json),
`6b518b59…`). Each family's reference arm (`f32-c4096`) was its first arm,
and the harness fitted the passage inside that arm's process, so its scored
prefill followed earlier prefills in the same runtime; every other arm
scored in a fresh process. On DeepSeek V4 that matters: the exact forward in
a fresh process (main's refbuild runtime, `main-c4096`, and this slice's
runtime twice, `impl-c4096`/`impl2-c4096`) scores 2.498897 identically,
against the first arm's 2.498294. The addendum reruns the reference as the
protocol states (fresh process, rule unchanged) and keeps both verdicts:

- *Qwen3.8 GGUF:* the fresh reference (`main-c4096`, job `g5-qref`) equals
  the original bit for bit, so every verdict above stands.
- *DeepSeek V4:* against the fresh reference (bounds 0.0816 / 0.00129 /
  0.00638) every chunk-4,096 arm passes, idx_proj and router + hc fn
  included; the chunk-16 arms are judged against `f32-c16` (fresh) in both
  and still fail (0.0844 and 0.0829 against 0.0816). No DeepSeek role is
  adopted either way.

The harness now fits the passage in a runtime of its own.

**The landed tree's arithmetic.** This slice's runtime scores the Qwen3.8
GGUF passage bit for bit as the qualified `all-c4096` arm (jobs `g5-models`,
and `g5-check2` after the owner-row guard below), and DeepSeek V4 bit for
bit as main.

**Review measures on the tested axis** (review S1;
[prereg-axis-addendum.json](prereg-axis-addendum.json), `4d688ff0…`, written
before the runs; job `g5-review2` on spark-b). The chunk-spread bound above
is another axis than multiplicand rounding, so two measures on the axis
itself had to pass for the Qwen3.8 GGUF grant to stand. Both pass.

- *(a) Operator level, real activations.* The three products' real weights
  and 64 evenly spaced activation columns, dumped from eager prefill
  launches of the passage (a scratch-only diagnostic; the first 64 launches
  of each shape, not the addendum's "4 a step"), each computed in float64,
  in F32 (`cublasSgemm`) and in TF32 (the landed `cublasGemmEx` call):

  | Product | Elements | F32 rel. error median / max | TF32 median / max | Median ratio | Outside TF32's bound |
  | --- | ---: | --- | --- | ---: | ---: |
  | inject 4 x 10,240 | 16,384 | 1.1e-8 / 2.5e-7 | 3.2e-6 / 3.8e-5 | 289 | 0 |
  | alpha/beta 48 x 2,560 | 196,608 | 8.2e-9 / 2.0e-7 | 6.6e-6 / 1.4e-4 | 812 | 0 |
  | router 512 x 2,560 | 2,097,152 | 2.3e-8 / 4.2e-7 | 5.3e-6 / 1.7e-4 | 230 | 0 |

  Relative error is |y − y64| / Σ|w·x|; the bound is 2 · 2⁻¹¹ · Σ|w·x| plus
  1e-5 of it. Router top-10 selections that differ from float64's: 0 of
  40,960 in F32, 6 (0.015%, bound 0.1%) in TF32. **PASS.**
- *(b) Model level against llama.cpp at exact F32* (v0.6.0's
  `llamacpp_logits`, `NVIDIA_TF32_OVERRIDE=0`, the same 15,835 token IDs,
  n_ubatch 4,096 and 2,048):

  | | Mean \|ΔNLL\| vs llama.cpp 4,096 | \|NLL − llama.cpp's\| |
  | --- | ---: | ---: |
  | llama.cpp 2,048 (its own spread) | 0.1804 | 0.0055 |
  | llmpalooza exact F32, chunk 4,096 | 0.1822 | 0.0047 |
  | llmpalooza TF32, chunk 4,096 | 0.1782 | 0.0031 |

  TF32 sits no further from the independent truth than F32 (closer on both
  statistics). **PASS.** llama.cpp's own 4,096-to-2,048 spread (0.180 a
  target) is as large as llmpalooza's chunk spread, so that spread is the
  model's, not an llmpalooza defect (plan.md G5-x).
- *N7.* The landed planner path at chunk 16 scores 2.2869318407642356, the
  qualified diagnostic `all-c16` arm's value exactly.

**What changes a DeepSeek V4 score in one process** (review S2; same job,
main's exact runtime, the K1 passage): a fresh process, a process that first
prefilled an unrelated text, and a process that scores the passage twice all
give NLL 2.498897, bit for bit. A process that first prefilled prefixes of
the passage itself (as the old harness's passage fitting did) gives
2.498015, while every request reports 0 cached prompt tokens. So it is not
the harness, nor reuse that the runtime reports. It is unexplained here and
was reported to the orchestrator under rule 11's no-cross-request-leak
invariant; G5's verdicts all use fresh processes.

**Limitations.** One passage and one draw an arm. The bound is the exact
engine's chunk-to-chunk spread, which on the IQ3_XXS Qwen3.8 GGUF is large
(0.18–0.22 nats a target), so this measures TF32 against reduction-order
changes the engine already accepts, not against a tighter truth. The grant
is scoped to the measured weight shapes: another checkpoint with the same
component and role but another shape (gpt-oss's 2,880 x 128 F32 router,
where G1 found TF32 harmful) gets nothing until it is measured.

## Design

- **IR** (`ir/op.h`): `ProductArithmetic::kTf32F32`, a sealed product
  contract; `ir/numerics.h`: `NumericalChange::kTf32ProductInput`
  (`tf32_product_input`).
- **Data, not model code** (D-126): `product.tf32` sites on the components
  whose F32 products were measured (`attention.gdn` alpha/beta, `hc.combine`
  inject, `ffn.moe` router; F32/F16/BF16 weights) establish applicability;
  the evidence record (`runtime/numerical_evidence.cc`) grants GB10 only,
  scoped to those roles and to the three measured weight shapes, F32 weights,
  4,096 rows an owner over four owners. DeepSeek's router shares the
  component and role but not the shape or encoding, so it takes nothing.
- **Planner** (`planner/pattern.cc` `tf32_product`, round 1): a qualified
  product the graph computes in F32 (F32 weights, or F16/BF16 weights under
  `Accumulate::kF32`) with F32 input and output is resealed as `kTf32F32`
  when an implementation claims that arithmetic. Only qualified sites (or an
  explicit `candidate_numerics` policy) are offered, so other models' F32
  products add no missing-qualification reports (review N1).
- **Capability** (`kernels/ggml/capabilities.cc`): the float product group
  claims `kTf32F32` only on the cuBLAS route in the F32 compute type with
  F32 weights, architecture 80 or later; MMVF (1–3 columns) claims nothing,
  so those rows keep exact F32. F16/BF16 weights under F32 accumulation are
  not claimed until `float_route.cc`'s MMVF mirror is refreshed for b12318
  (review N2); the launcher would honour them.
- **Steps that keep their solo arithmetic**: an exact (row-invariant) step,
  and a step of several one-row owners under `owner_row_invariant` (the
  Qwen3.8 joined decode waves, whose owners each keep MMVF's exact F32 row),
  are not resealed. The first build resealed them: the joined C4 wave lost
  its owner products and ran as four separate steps, 52 ms a step on main
  against 163–181 ms (job `g5-speed-qwen3`'s first block, C4 decode 76.1
  against 22.0 tok/s; reproduced by `g5-c4`, one graph replayed 188 times
  against four). The guard lands with a planner test.
- **Lowering and launch**: the node takes `GGML_PREC_F32` and llmpalooza's
  operand flag (`op_params[15]`, `kTf32OpParam`); the cuBLAS launcher runs
  the F32 compute type with `CUBLAS_COMPUTE_32F_FAST_TF32` per call (the
  handle stays default math, G1); every other launcher's operand check, and
  any non-F32 compute type, refuses the flag.

## Speed

D-085's coarse check plus G1c's two-block confirmation (`tools/speed_gate.py`,
job `g5-speed-qwen4` on spark-b: two ABBA blocks and a priming run; old =
main `d055fa90`'s refbuild runtime `91e085d3…`, new = this tree after the
owner-row guard `9a73abdd…`, whose only later change is the evidence
record's digest; [record](speed-qwen38-gguf.json)). Slowdown of new
against old, mean of two blocks (negative is faster):

| Cell | Prefill | Decode | Wall tok/s |
| ---: | ---: | ---: | ---: |
| C1 | −3.12% | −0.10% | −2.02% |
| C2 | −2.97% | +0.63% | −2.04% |
| C4 | −3.23% | −0.15% | −2.59% |

Peak memory +0.02 GiB. Prefill recovers G1c's 3.5–4.2% to within about
1%; decode is unchanged (its one-row and joined one-row steps keep exact
F32). The 1% gate's statistic is INCOMPLETE at two blocks (minimum three);
the coarse check passes (nothing slower than 10%). The first build, without
the owner-row guard, failed it at C4 decode (76.1 against 22.0 tok/s, above) and was stopped
after one block. DeepSeek V4 was not timed: no product changes there (its
scores equal main's bit for bit and none of its sites is granted).
