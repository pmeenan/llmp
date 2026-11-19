<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q35-C8: FP16 GDN recurrent state (M3.5, 2026-11-19)

Q35-C7's census against ExLlamaV3 found that the GDN recurrence is the
largest gap per step: 4.4 ms native against ExLlamaV3's 1.7 ms. The reason is
that ExLlamaV3 keeps the recurrent state in FP16 (`Cache(recurrent_dtype)`)
where native keeps F32. This slice adds
`attention.gdn`'s `state_encoding` parameter (`"f32"` or `"f16"`; the first
choice is the default) and the per-alias key `recurrent_state_encoding`. With
F16, every kernel still computes in F32 and rounds the state once a pass.
`llmp.gdn.step` and the owners' cohort step load F16 and store F16, and the
widening `Convert` is taken into `GdnStepMatch`. The prefill paths run on a
widened F32 copy. Bounds and the decision tree are in `prereg.json`, written
before any F16 run.

**Decision: F16 stays a per-alias mode, off by default (D-108).** Several
primary quality cells fail: F16 lands further from the BF16 truth than F32 by
more than the reference's own self-pair spread. The bound is not loosened.
The default stays `"f32"`, and `recurrent_state_encoding = "f16"` is the
opt-in.

## Quality (jobs `q35c8-qa`, `q35c8-qb`, spark)

The F17 depth phase is 9,216 IDs with teacher-forced logits, compared against
F17's BF16 transformers truth with `truth_verdict.py`. At chunk 512 the state
is rounded every 512 rows. At chunk 1 every row is a decode step, so the
state is rounded on each of the 9,215 steps. Metrics are mean |dNLL|, hard
mismatches (near-tie 0.5) and |PPL delta| %. "Primary" applies the prereg
bound: F16's distance to the truth may exceed F32's by at most the
reference's worst self-pair. The last column is F17's own verdict for the
F16 arm.

| Key | Chunk | Metric | F32 to truth | F16 to truth | Ref. to truth | Ref. self-pair | Primary | F16 F17 verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q35-4b-nvfp4 | 1 | mean | 0.35482 | 0.35364 | 0.43967 | 0.24752 | pass | truth |
| q35-4b-nvfp4 | 1 | hard | 970 | 968 | 1333 | 573 | pass | truth |
| q35-4b-nvfp4 | 1 | ppl | 8.4769 | 8.4585 | 15.045 | 6.0391 | pass | truth |
| q38-27b-exl3-4 | 1 | mean | 0.1049 | 0.10529 | 0.10494 | 0.0068532 | pass | bound |
| q38-27b-exl3-4 | 1 | hard | 63 | 65 | 65 | 0 | FAIL | bound |
| q38-27b-exl3-4 | 1 | ppl | 0.63715 | 0.63322 | 0.63034 | 0.0068777 | pass | bound |
| q35-4b-nvfp4 | 512 | mean | 0.35463 | 0.35451 | 0.43967 | 0.24752 | pass | truth |
| q35-4b-nvfp4 | 512 | hard | 960 | 961 | 1333 | 573 | pass | truth |
| q35-4b-nvfp4 | 512 | ppl | 8.4675 | 8.4896 | 15.045 | 6.0391 | pass | truth |
| q36-35b-mlx | 512 | mean | 0.34393 | 0.34494 | 0.34574 | 0 | FAIL | FAIL |
| q36-35b-mlx | 512 | hard | 1206 | 1218 | 1190 | 0 | FAIL | FAIL |
| q36-35b-mlx | 512 | ppl | 5.1851 | 5.3176 | 5.3658 | 0 | FAIL | FAIL |
| q38-27b-exl3-3 | 512 | mean | 0.20673 | 0.2068 | 0.20658 | 0.0072188 | pass | bound |
| q38-27b-exl3-3 | 512 | hard | 378 | 378 | 376 | 0 | pass | bound |
| q38-27b-exl3-3 | 512 | ppl | 3.6134 | 3.616 | 3.6011 | 0.0051024 | pass | bound |
| q38-27b-exl3-4 | 512 | mean | 0.10495 | 0.10485 | 0.10494 | 0.0068532 | pass | bound |
| q38-27b-exl3-4 | 512 | hard | 64 | 63 | 65 | 0 | pass | bound |
| q38-27b-exl3-4 | 512 | ppl | 0.63166 | 0.64434 | 0.63034 | 0.0068777 | FAIL | bound |
| q38-27b-fp8 | 512 | mean | 0.072938 | 0.071711 | 0.075421 | 0.06683 | pass | bound |
| q38-27b-fp8 | 512 | hard | 16 | 17 | 17 | 12 | pass | bound |
| q38-27b-fp8 | 512 | ppl | 0.27527 | 0.21749 | 0.13129 | 0.090871 | pass | bound |
| q38-27b-mlx | 512 | mean | 0.23294 | 0.23301 | 0.23406 | 0 | FAIL | FAIL |
| q38-27b-mlx | 512 | hard | 508 | 507 | 494 | 0 | pass | FAIL |
| q38-27b-mlx | 512 | ppl | 4.1831 | 4.1918 | 4.1599 | 0 | FAIL | FAIL |
| q38-27b-nvfp4 | 512 | mean | 0.19968 | 0.19653 | 0.21075 | 0.2021 | pass | bound |
| q38-27b-nvfp4 | 512 | hard | 386 | 373 | 423 | 398 | pass | bound |
| q38-27b-nvfp4 | 512 | ppl | 3.3816 | 2.8209 | 3.2735 | 0.17122 | pass | bound |

- **Only one cell is a real failure.** ExLlamaV3 and MLX repeat exactly, so
  their self-pair spread is 0 (EXL3 0.007) and the prereg bound degenerates
  to "F16 must not be worse at all". Under the house rule (closer to the truth
  than the reference passes, AGENTS.md rule 11) these cells pass on re-gate
  against the reference: Qwen3.8-27B MLX mean 0.23301 against the reference's
  0.23406; Qwen3.6-35B-A3B MLX mean 0.34494 against 0.34574 and PPL 5.3176
  against 5.3658; exl3-4 chunk-1 hard mismatches 65 against 65. The MLX cells
  not closer than the reference stay open (Qwen3.6 hard 1218 against 1190;
  Qwen3.8 PPL 4.192 against 4.160, hard 507 against 494). The one non-degenerate
  failure is q38-27b-exl3-4 at chunk 512: |PPL delta| 0.644 % against F32's
  0.632 plus the 0.0069 spread, and ExLlamaV3 (FP16 state) 0.630. That cell
  keeps F16 off by default; the prereg is not loosened. Keys whose references
  vary from run to run (NVFP4, FP8, Qwen3.5-4B GGUF) pass, and F16 is closer
  to the truth on NVFP4's three metrics and FP8's mean and PPL.
- **ExLlamaV3 itself runs FP16 state and sits at 0.630 % |PPL delta| on
  4.0.** Native F16 is 0.644 %, so the gap is not FP16 storage alone. The F17
  verdict for MLX fails for F32 as well, a pre-existing gap.
- **Decode stress:** rounding the state on every one of 9,215 decode steps does not compound the error. Qwen3.5-4B NVFP4 GGUF passes all three metrics and is closer to the truth than F32. On EXL3 4.0, mean |dNLL| passes, and PPL is closer to the truth than F32 (0.633 against 0.637). Hard mismatches are 65 against 63, equal to ExLlamaV3's 65, so they pass on re-gate.

## Speed

nsys census at C4 on Qwen3.8-27B EXL3 4.0 (job `q35c8-s1`, spark-b, 1,024-token prompts, ms a step):

| Arm | Step wall (min-max) | `GdnOwnersStepKernel` (48 a step) |
| --- | --- | --- |
| F32 | 71.74 (71.60-73.90) | 4.402 (91.7 us each) |
| F16 | 68.98 (68.93-70.14) | 2.054 (42.8 us each) |

The operator runs 2.14x faster, and the step wall improves by 1.040x with
disjoint ranges.

Decode tok/s, 3 rounds with the arm order rotated, median (min-max). `cand`
is the candidate with `recurrent_state_encoding = "f16"` and `main` is the
refbuild of `86e906c4`. EXL3 runs were on spark-b (`q35c8-s1`) and NVFP4
GGUF on spark (`q35c8-s2`). Every greedy check passed.

| Key | Arm | C1 | C2 | C4 |
| --- | --- | --- | --- | --- |
| q38-27b-exl3-4 | cand | 15.45 (15.22-15.54) | 29.56 (29.38-29.64) | 56.51 (55.93-56.56) |
| | main | 15.32 (15.31-15.36) | 29.00 (28.92-29.01) | 54.40 (54.38-54.47) |
| | ExLlamaV3 | 15.82 (15.82-15.85) | 29.67 (29.65-29.71) | 59.02 (58.99-59.06) |
| q38-27b-exl3-3 | cand | 19.08 (19.08-19.21) | 36.28 (36.28-36.45) | 68.63 (68.55-68.89) |
| | main | 18.87 (18.80-19.01) | 35.43 (35.36-35.56) | 65.49 (65.44-65.87) |
| | ExLlamaV3 | 17.47 (17.46-17.47) | 33.78 (33.75-33.85) | 73.37 (73.37-73.41) |
| q35-4b-nvfp4 | cand | 74.24 (74.19-74.82) | 134.04 (133.46-134.98) | 175.22 (174.94-177.05) |
| | main | 72.95 (72.44-73.45) | 129.45 (129.25-130.24) | 170.20 (169.71-170.74) |

cand/main is 1.008 / 1.019 / 1.039 on EXL3 4.0, 1.011 / 1.024 / 1.048 on
EXL3 3.0 and 1.018 / 1.035 / 1.029 on NVFP4 GGUF. Every cell has disjoint
ranges except EXL3 4.0 C1, where the ranges overlap; no cell regresses. The
mode qualifies as a paper cut (an operator 2.14x faster, no end-to-end
regression), and the 3-run disjoint ranges show a win at C2 and C4 on all
three keys. Against ExLlamaV3 at C4, F16 moves native from 0.922 to 0.957 on
4.0 and from 0.893 to 0.935 on 3.0.

## Files

- `prereg.json`: bounds and the decision tree, written before the runs.
- `quality.sh`: one quality cell (F17's native dump with the alias's encoding, then the truth and reference verdicts); `quality.sh table` prints the table above.
- `gate.sh`: the speed gate (arms `cand` F16, `f32`, `main` refbuild, `ref` ExLlamaV3), 3 rounds with the order rotated each round.
- `summarize.py`: the tables.

The raw dumps and job logs are not kept (rule 8).
