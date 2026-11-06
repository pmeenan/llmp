<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# G2: FP4 weights' activation precision (AGENTS.md rule 11)

**Status (2026-11-06): adopted by the owner's decision.** With Q8_1
activations, gpt-oss-120b GGUF passes its own-weights exact-forward truth
gate, which it fails with FP4 activations. Prefill is 18–20% slower. That
was past the pre-registered 10% stop ([prereg.json](prereg.json)), so the
trade went to the owner, who decided (2026-11-06): "On 8-bit activations,
I agree. Turn it on and follow up to regain speed." Q8_1 is the default
for FP4 weights' MMQ products ([D-130](../../decisions.md), accepted), FP4
is the per-alias opt-in `fp4_activation_encoding = "fp4"`, and recovering
the prefill speed is follow-up [G6](#follow-up-g6). DeepSeek V4 Flash 0731
changes too (two MXFP4 expert-down layers): it was re-gated on quality in
G2c, and its moved pins re-recorded
([section](#deepseek-v4-and-dspark-g2c)). Drafter stages keep FP4 while the
key is unset; that clause is the orchestrator's call, pending owner
review. Other archived FP4 GGUFs change behaviour without a re-gate
([list](#other-fp4-checkpoints)). The numbers that
govern are those of the final tree (main `f7e3f5d4`, with G1's F32
products, plus this slice; [section](#final-tree-g2b-main-f7e3f5d4)). The
sections after it are G2's first measurement on `a97baea8`.

## Final tree (G2b, main `f7e3f5d4`)

The slice was rebased onto main `f7e3f5d4`, past S3g, K1 (GGML patch
0014), P3a-3, P2b and G1 (cuBLAS default math for F32 products), and
relocked (patch 0001 `670778ca…`, 0004 `2cf03279…`, GGML tree
`c470ee85…`; every locked patch replays exactly on the pinned archive, and
the tree differs from main's only in `mmq.cu`'s
`ggml_cuda_mmq_get_prec_src1`). One runtime, `5a087b9e…`, ran every
measurement below; both modes come from it. Jobs on spark: `g2b-build`
(prepare and full build), `g2b-quality`, `g2b-speed`, `g2b-batch3`,
`g2b-tests`. Inputs and bounds are as in [Inputs](#inputs); each job
prints their hashes first.

**Quality at chunk 4,096 (depth, 9,215 targets):**

| Activations | Truth: mean \|ΔNLL\| (≤ 0.250) | Hard (≤ 1,068) | PPL | Verdict | Forward's q8 variant | llama.cpp depth (≤ 0.563) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Q8_1 (default) | 0.207 | 380 | +6.53% | **pass** | 0.201 | 0.522, pass |
| FP4 (opt-in) | 0.388 | 1,079 | +11.78% | FAIL | 0.387 | 0.538, pass |

- Q8_1 against llama.cpp's own Q8_1 dump (`GGML_CUDA_MMQ_PREC=q8`):
  0.384. The llama.cpp short gate at 4,096 rows (≤ 0.450): Q8_1 0.314,
  pass.
- With G1's F32 products the FP4 score falls from 0.465 to 0.388 and still
  fails; Q8_1 moves from 0.197 to 0.207, within the score's chunk-to-chunk
  noise. So activations, not the router's TF32, carry the truth-gate
  failure.

**Speed (gpt-oss GGUF, prefill chunk 4,096):** prefill and decode are
medians of the valid repeats of `g2b-speed`: three at 32K, two at 8K. The
first 8K repeat of each mode is invalid (a cold prefill of 921 and
1,004 tok/s, and an impossible decode of −52.8 tok/s) and is dropped, so the 8K figures are the mean of repeats 1
and 2. C1/C4 are medians of four runs: one in
`g2b-speed` and three interleaved in `g2b-batch3`, because the first C1
cell read −8.6%.

| Measure | Q8_1 | FP4 | Q8_1 vs FP4 |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 2,027.4 | 2,513.3 | **−19.3%** |
| Decode at 8K (tok/s) | 51.09 | 50.99 | +0.2% |
| Prefill 32K (tok/s) | 1,834.1 | 2,235.5 | **−18.0%** |
| Decode at 32K (tok/s) | 41.76 | 42.12 | −0.9% |
| C1 decode (tok/s) | 48.42 | 50.07 | −3.3% |
| C4 decode (tok/s) | 76.69 | 75.86 | +1.1% |

- C1's runs spread 44.2–51.7 (Q8_1) and 49.5–52.2 (FP4), over 127
  tokens a cell. C1 decode runs the vector kernel, which packs Q8_1 in
  both modes, so the −3.3% is read as noise, not measured further.
- The C4 greedy rule passed in all eight runs (every divergence a near
  tie).
- Q8_1 prefill stays 43–44% faster than llama.cpp's FP4-default
  1,411 / 1,272 tok/s at 8K/32K (F4's `f4-ref-speed1`).
- Peak memory: 114.27 GiB (Q8_1), 114.47 GiB (FP4).

**K1's column groups.** K1's rule sizes a dense product's activation
sweep by `mmq_llmp_src1_bytes_per_128(type, prec_src1, cc)`, and
`prec_src1` is the launch's template precision, which mmq.cu takes from the
patched `ggml_cuda_mmq_get_prec_src1`. So under the default an MXFP4 or
NVFP4 dense product counts 144 bytes per 128 values (Q8_1), and groups
at the same width as the other types; only the opt-in keeps 72 bytes and
groups at twice the width. Not measured on its own: gpt-oss's dense
products are small (K1 measured it neutral). K1's report records the
caveat.

**Tests changed.** `Qwen38MoeTest.ThePrefillPathMatchesMmqAndTheReference`
failed in the shared GPU set: it compares the W4A4 grouped GEMM (the
ModelOpt checkpoint's own arithmetic) with GGML's MMQ on the same NVFP4
weights. Under the new default its MMQ took Q8_1 and sat at NMSE 1e-4
against FP64, where the grouped GEMM sits at 0.020. The test's MMQ products
now carry the explicit Q4 request (the opt-in's arithmetic), its
same-format comparator again; its bounds are unchanged. It passes:
NMSE against MMQ 5.1–5.7e-4 (≤ 1e-3), against FP64 0.0201–0.0204 with
MMQ's at 0.0202–0.0204 at 9, 37 and 300 tokens (printed by the test
under `ctest -V`: job `g2c-final2` on the G2c tree; `g2b-batch3`, which
ran without `-V`, only records the pass).

### Follow-up G6

**Recover Q8_1-activation prefill speed for FP4-weight MMQ** (plan.md,
M3.5). The default costs gpt-oss 18–20% of prefill: Q8_1 packing reads
twice the activation bytes and runs the Q8 MMA path instead of
Blackwell's native FP4 MMA. Candidates: an MXFP4×Q8_1 tile path that
dequantizes the weights to FP8 or INT8 on-chip for an 8-bit MMA, the
expert products' tile and column-group geometry under Q8_1 (K1's rule
was measured only for Q4_K/Q6_K/Q8_0), and fusing the activation
quantization into the preceding norm. Done when gpt-oss prefill under
Q8_1 is within 10% of the FP4-activation rate at 8K and 32K, with the
truth gate still passing.

## DeepSeek V4 and DSpark (G2c)

DeepSeek V4 Flash 0731 UD-Q2_K_XL, a served M3 model, holds two MXFP4
tensors, `blk.26` and `blk.42` `ffn_down_exps` (the GGUF header; the repo's
`validate_ext.h` and `ggml_ext_ops_test.cc` say so too). Their expert
products run on MMQ at every prefill chunk and on DSpark verify steps of 9
rows or more, so G2's default moves them from FP4 to Q8_1 activations. G2b
ran no DeepSeek test. G2c did, on the G2 tree: `PublishedGgufMatches…` and
`PublishedDsparkMatches…` failed on every frozen key, while
`PublishedIq2xxs…` (no FP4 tensors) and the other 20 DeepSeek/DSpark
`models` tests passed, FixedPrompt included (`g2c-dsv4`).

**Pre-registration.** [prereg-g2c-dsv4.json](prereg-g2c-dsv4.json)
(`1fa179b9…`) was written before any quality or speed run of the G2c tree,
and every measuring job prints its hash first. There are three arms: D, the
default (target Q8_1, DSpark FP4); F, `"fp4"` (every stage FP4, the pre-G2
arithmetic); Q, `"q8_1"` (every stage Q8_1). Re-pin rule: NLL(D) ≤ NLL(F),
and FixedPrompt passes on the final tree.

**A bug the first run caught.** In the first measurement, `g2c-measure`
(its outputs deleted), arm F scored bit-equal to D. The per-stage choice read the
device's FP4 tensor-core fact from `StepBackend::device`, but a declared
backend carries its table in `owner`, so the fact read false. Every stage,
the drafter included, therefore fell to Q8_1, and the opt-in did nothing.
Fixed in `component_build.cc` (it reads `owner->backend().device`). The run
was killed and re-run from scratch as `g2c-measure2`, with the same
pre-registration, on runtime `1b07e5a9…`.

**Quality** (`g2c-measure2`; `speed_gate.py quality`, the fixed scored
passage, 966 targets, mean NLL in nats, lower is better):

| Arm | NLL | Greedy replies |
| --- | ---: | --- |
| D (default) | 2.78754 | `94b6c6c9…`, `1888ef32…` |
| F (`"fp4"`) | 2.78936 | `660e8fbb…`, `ca9f2c15…` |
| Q (`"q8_1"`) | 2.78754 | bit-equal to D |

F reproduces G1c's main score (2.78936) exactly. Q8_1 scores the real text
better. With the FixedPrompt test passing against llama.cpp under its
registered bounds (`g2c-dsv4`, and `g2c-final` on the final tree), the
re-pin rule holds. `dsv4_target` and `dsv4_dspark` were re-recorded in
`g2c-repin` (DSpark: drafted/accepted 21/0 and 15/2 over the two turns).
llama.cpp's teacher-forced rows were recorded with its FP4 activations, so
that test checks closeness within the reference's spread, not the
direction of the change. The passage is the truth measure.

**Speed** (`g2c-measure2` block 1, `g2c-measure3` block 2: block 2 of
`g2c-measure2` failed to start on a script bug, and nothing else changed).
Settings: `speed_gate.py run`, family `deepseek` with
`wave_form = "speculative"` (every wave draft-verify), chunk 4,096. One
process per arm and cell, in the order D F Q Q F D per cell, so each cell
is the mean of four runs. Acceptance is accepted/drafted from the runtime's
`serving final` report, covering the warm-up and the measured pass of each
run.

| Arm | C1 prefill, 7,655 tok (s) | C1 decode (tok/s) | C1 acceptance | C4 prefill, 27,094 tok (s) | C4 decode (tok/s) | C4 acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D (default) | 9.602 | 39.71 | 0.651 | 34.099 | 66.80 | 0.622 |
| F (`"fp4"`) | 9.581 | 40.09 | 0.651 | 34.041 | 63.53 | 0.622 |
| Q (`"q8_1"`) | 9.592 | 40.06 | 0.651 | 34.135 | 65.58 | 0.617 |

- **The default against the FP4 opt-in (B1's cost).**
  - Prefill is 0.2% slower at both widths: two layers of 43.
  - C1 decode is 0.9% slower. The runs spread 39.05–40.14, and C1's
    verify of four rows runs the vector kernels, which pack Q8_1 in every
    arm.
  - C4 decode is 5.1% faster.
- **What the drafter's FP4 buys (D against Q, S1).**
  - At C1, the same acceptance and decode within noise (−0.9%).
  - At C4, acceptance 0.622 against 0.617 and decode +1.9%.
- **Run-to-run spread.** Within an arm the four C4 decode runs spread at
  most 1.0 tok/s (F: 62.97–63.97, Q: 65.42–65.69, D: 66.63–66.93). So the
  ordering F < Q < D at C4 is larger than run noise, but not explained. Nothing here passes D-085's 10%, so no owner
  call follows.

## Other FP4 checkpoints

A header census of the archive's GGUFs (G2 review) finds MXFP4 tensors in
three more checkpoints. None is approved, so none was re-gated, and each
changes behaviour under the default:
- gemma-4-26B-A4B-it MXFP4_MOE (29 tensors);
- gpt-oss-20b MXFP4 (72);
- the pre-0731 DeepSeek V4 Flash UD-Q2_K_XL (2).

model-support.md lists them under "FP4 weights' activations". No archived
GGUF holds GGML NVFP4.

## The trade

GGML's tile kernel (MMQ) packs the activations of MXFP4 and NVFP4 weights
to FP4 on Blackwell by default (W4A4; `ggml_cuda_mmq_get_prec_src1`,
`mmq.cu:193-207` at the v0.6.0 pin). Llmpalooza copied that default
(`src/kernels/ggml/mul_mat_q.cu` `PackingPrecision`) and refused a Q8
request (`validate_ext.cc`). For weight-only MXFP4, as in gpt-oss, the
reference activations are BF16, so FP4 packing is a lossy
quality-for-speed trade, and it was on by default (G1 review, finding S1).

## Inputs

G2's first measurement, on main `a97baea8`:


- **Truth:** the GGUF-weights exact forward
  (`tools/reference/gpt_oss_forward.py --gguf`), depth phase, fp32 variant
  (`depth-ggufw-fp32.jsonl`, `7f2595ab…`). Bounds are G1's
  `bounds-forward-ggufw-depth.json` (`e4ff683b…`: mean ≤ 0.250, hard
  ≤ 1,068, |PPL| ≤ 14.08%), set from the forward's own bf16 and q8
  variants. The q8 variant (`dff08823…`) rounds only the expert inputs to
  Q8_1.
- **llama.cpp gate:** F4's `bounds-short.json` (`d101dcb8…`) and
  `bounds-depth.json` (`39d88bce…`) against F4's 512-row llama.cpp dumps,
  which use FP4 activations.
- **Binary:** one runtime, `7c086346…` (main `a97baea8` plus this slice;
  cuBLAS TF32 as on main, without G1b's change). Both modes came from
  this binary. Mode fp4 is `F1_EXTRA_TOML='fp4_activation_encoding = "fp4"'`.
- **Jobs:** `g2-llama-q8` (llama.cpp) and `g2-all` (build, quality,
  speed, tests), both on spark. The `g2-all` log prints every hash above
  first.

## Quality against the truth (first measurement, depth, 9,215 targets)

| Engine | Activations | Chunk | Mean \|ΔNLL\| (≤ 0.250) | Hard (≤ 1,068) | PPL | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| llmpalooza | Q8_1 (new default) | 512 | 0.204 | 369 | +6.39% | **pass** |
| llmpalooza | Q8_1 | 2,048 | 0.224 | 446 | +9.58% | **pass** |
| llmpalooza | Q8_1 | 4,096 | 0.197 | 361 | +6.98% | **pass** |
| llmpalooza | FP4 (opt-in) | 512 | 0.365 | 990 | +2.55% | FAIL |
| llmpalooza | FP4 | 2,048 | 0.378 | 993 | +8.73% | FAIL |
| llmpalooza | FP4 | 4,096 | 0.465 | 1,338 | +30.55% | FAIL |
| llama.cpp v0.6.0, 512 rows | Q8_1 (`GGML_CUDA_MMQ_PREC=q8`) | 512 | 0.350 | 922 | −11.65% | FAIL |
| llama.cpp v0.6.0, 512 rows | FP4 (its default) | 512 | 0.483 | 1,421 | −17.80% | FAIL |

- **The pre-registered rule (a) holds:** Q8_1 is better than FP4 by
  0.16–0.27 at every chunk, not worse.
- **FP4 matches G1's earlier draws.** The FP4 rows equal G1's TF32-tree
  scores at 512 and 2,048 rows, as expected, since that is the same
  arithmetic.
- **The width trend goes away under Q8_1, with TF32 still on.** At 4,096
  rows FP4 scores 0.465 and Q8_1 scores 0.197. G1 attributed the growth
  with width to the router's TF32 product. That product is unchanged in
  this binary, so the growth needs FP4 activations as well.
- **Against the forward's q8 variant**, which rounds the expert inputs
  exactly as Q8_1 does, native Q8_1 scores 0.203/0.223/0.196, about the
  same as against fp32. So once the expert activations are Q8_1, the
  remaining distance (about 0.2) is not the experts' activation precision.
  It sits within the truth's own precision-class spread, where its bf16
  variant scores 0.199. The W8A8 share of the Q8_0 products is inside
  that remainder and is not separated further.
- **llama.cpp with Q8_1 still fails** at 0.350. The variance it shows is
  wider than native's, and not explained here. llama.cpp's q8 dump
  against its own FP4 dump differs by 0.364: the same chaotic spread of
  this model's raw-text scores that G1 recorded.

**The llama.cpp gate** (F4 bounds against llama.cpp's FP4-activation
dumps, which is an agreement-type gate):

| Mode | Short at 4,096 (≤ 0.450) | Depth at 512 (≤ 0.563) | Depth at 4,096 (≤ 0.563) |
| --- | ---: | ---: | ---: |
| Q8_1 | 0.297, **pass** | 0.514, **pass** | 0.520, **pass** |
| FP4 | | 0.507, pass | 0.652, FAIL |

Against llama.cpp's own Q8_1 dump, native Q8_1 scores 0.372 at 512 rows
and 0.380 at 4,096 rows, both passing.

## Speed (first measurement, gpt-oss GGUF, prefill chunk 4,096, medians of 3)

| Measure | Q8_1 | FP4 | Q8_1 vs FP4 |
| --- | ---: | ---: | ---: |
| Prefill 8K (tok/s) | 2,024.0 | 2,546.3 | **−20.5%** |
| Decode at 8K (tok/s) | 50.11 | 50.53 | −0.8% |
| Prefill 32K (tok/s) | 1,835.6 | 2,253.5 | **−18.5%** |
| Decode at 32K (tok/s) | 41.93 | 42.37 | −1.0% |
| C1 decode (tok/s, one run) | 51.34 | 50.92 | +0.8% |
| C4 decode (tok/s, one run) | 72.85 | 77.55 | −6.1% |

- **Prefill is past the pre-registered 10% stop.** The prefill loss is
  the tile kernel: Q8_1 packing reads twice the activation bytes and uses
  the Q8 MMA path in place of native FP4 MMA.
- **Decode is unaffected.** Up to 8 rows run the vector kernel, which
  always packs Q8_1. The C4 cell is one run, and F4 measured C4's spread
  at 71.7–78.8 for a single binary.
- **Against llama.cpp**, Q8_1 prefill is still +43% / +44% faster than
  llama.cpp's FP4-default 1,411 / 1,272 tok/s (F4's `f4-ref-speed1`).
- **The C4 greedy rule (agreement, not quality) failed once under Q8_1.**
  Request 0 parted from its solo run at token 3, where solo's margin was
  0.599, above the near-tie bound. FP4's run parted at the same token
  within a near tie (0.0057). This is one run, recorded and not
  investigated.

## NVFP4

No served checkpoint runs NVFP4 through GGML's MMQ (model-support.md: GGML
NVFP4, none). Qwen3.8 Flash Next's NVFP4 experts run on the W4A4 grouped
GEMM, the checkpoint's own arithmetic by its `input_scale` tensors, or on
the W4A16 grouped decode. Neither reads this setting. The plan check
(`--debug-plans` over a 724-token prompt and four decode tokens, job
`g2-fix`) shows `llmp.moe.gemm.cutlass`,
`llmp.moe.gemv` and no `mmq` kernel at all, so no NVFP4 gate is owed.
`Qwen38MoeTest` still compares the grouped GEMM with GGML's MMQ on NVFP4
weights, under the explicit Q4 request ([final tree](#final-tree-g2b-main-f7e3f5d4)).

## What changed

- **GGML patch 0001.** Under `GGML_LLMP`, `ggml_cuda_mmq_get_prec_src1`
  takes FP4 only on an explicit `GGML_PREC_Q4` request. Patch 0004's
  `mmq.cu` hunk offsets moved by 8 lines. The lock records both patch
  hashes and the new prepared tree.
- **Kernels.** `src/kernels/ggml/mul_mat_q.cu` `PackingPrecision(node, cc)`
  plans scratch from the node's request. `validate_ext.cc` admits Q8 for
  FP4 weights.
- **Planner policy and lowering.** `ProductPolicy::fp4_activations` is a
  default-off choice. `src/kernels/ggml/lower.cc` `RequestFp4Activations`
  puts the request on products of MXFP4/NVFP4 weights. Mappings may not
  set it (`spec/mapping.cc`, `spec/image_family.cc`).
- **Settings.** `[models.NAME] fp4_activation_encoding` takes `"q8_1"`
  or `"fp4"`. Each stage's choice is `runtime::Fp4Activations`
  (`model_settings.cc`), which `SealComponentSources` calls per stage
  (`component_build.cc`). An explicit `"fp4"` sets every stage, an
  explicit `"q8_1"` none (the drafter included), and when unset only
  drafter stages keep FP4. It is never set on a stage without FP4 weights
  (`HoldsFp4Weights`, the artifact's stored encodings) or on a device
  without FP4 tensor cores, so there it is a no-op that keeps plan identity.
  The settings report's reason names what the target and the drafter each
  take, and says "no effect" where nothing changes (G2c).
- **Harness.** `../m35-qwen38-27b/qgate.sh` `LLMP_QG_REF_ENV` passes
  upstream environment settings into the reference container.
- **Tests (G2b).** `tests/unit/qwen38_moe_test.cc`: the MMQ comparator of
  the W4A4 grouped GEMM requests FP4 activations explicitly.
- **Tests (G2c).**
  - `ModelSettings.Fp4ActivationsFollowTheAliasAndOnlyTheDrafterKeepsFp4ByDefault`
    covers each stage's choice for unset, `"fp4"` and `"q8_1"`, the
    no-weights and no-device no-ops, and the report. It fails if a target
    stage defaults to W4A4 or the opt-in inverts.
  - `MappingTest.InvalidMappingsAreRefused` and
    `ImageFamily.AMappingRefusesWhatItCannotSay` cover the mapping refusal.
  - `GgmlLowerTest.Fp4ActivationsAreRequestedOnlyByTheOptIn` now covers
    NVFP4 expert products (`ggml.mul_mat_id.nvfp4`; GGML-layout NVFP4 has
    no dense product) beside MXFP4.
  - Not covered by a test: the device-fact lookup through the backend
    owner (the bug above). The unit test takes the device fact as an
    argument. The re-recorded `dsv4_dspark` pin was recorded with the
    drafter on FP4, but nobody checked whether it moves when the drafter
    falls to Q8_1. At C1 the speed runs show the same acceptance either
    way.
- **Docs (G2b).** K1's report notes that FP4-weight dense products are now
  sized as Q8_1 by default.
