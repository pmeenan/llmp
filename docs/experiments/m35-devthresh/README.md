<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# DevThresh: per-device kernel thresholds

Slice DevThresh of M3.5. Three kernel-selection rules were measured on the
GB10 only and applied unchanged to every device: the affine tensor-core
form's size rule, the implicit conv1d GEMM's tile gate, and EXL3's
reconstruction crossover (upstream's 144/1,024 rows). This slice makes each a
per-device table, measures the RTX 3080 Ti (`sm_86`, 80 SMs) and re-measures
the GB10 (`sm_121`, 48 SMs). A device with no table keeps the established
path. Pre-registration: [prereg.json](prereg.json), written before the GB10
run and every confirmation run.

## Selection rule

These are speed-only paths, so they follow AGENTS.md rule 11 (owner,
2026-11-15). The orchestrator's ruling applies it per cell. A path other
than the established one runs in a cell only when it is at least 1.05 times
as fast as the established path there, or when a smaller gain holds in at
least 3 runs per arm with ranges that do not overlap. Ties and unproven cells
keep the established path. **This replaces the prereg's 0.96 bar**, which
let paths within noise of the baseline run. Every table entry below was
derived again under the new rule, on both devices.

The established paths are the F32 vector kernel (affine), the per-tap
decomposition, or `llmp.conv1d.direct` where that is admitted (conv1d), and
the packed GEMM (EXL3).

## Tables

### Affine tensor-core tiles (`affine_tiles.h` `kAffineTilesData`)

**Orchestrator ruling (ii), item 1.** F11-2b's rule that the kernel choice
ignore the row count was an orchestrator rule for that slice, not an owner
rule; rule 11 asks for reproducibility at a fixed composition, which a
rows-dependent choice keeps. So the tiles run in each (size, rows) cell
where they win, F32 elsewhere, and only D-092 verify plans (and waves that
must match their owners' lone steps), which require `row_invariant`, keep
one path per shape.

The table holds, per device, tile form (F16 or BF16 element, a chunk's
groups) and kind (plain or GLU), the threshold at each measured row count
(1, 2, 4, 8, 16) in codes (N·K/2 bytes, doubled for a GLU) per SM. Each
value is the smallest measured size above that row's largest failing size
under the selection rule, so no unmeasured size between them takes the
tiles. A row count between two measured ones takes the larger of their
thresholds. Two declarations read it:

- `llmp.decode.vector[_glu].affine.{split,permuted_split}.rows`
  (`VectorPath::kAutoRows`, not row-invariant, one priority above the
  plain declaration): the threshold at the product's row count.
- The plain declarations (`kAuto`, row-invariant): the largest threshold
  over all row counts, so the kernel never changes with the rows (F11-2b's
  strict rule). A one-row step takes the same path under either rule
  (`static_assert` in `affine_tiles.h`), so a verify plan computes each row
  as the one-row decode it checks. `DecodeGpuTest` checks that a verify
  query never ranks a `.rows` declaration, at every row count 1 to 16.

Measurements: `llmp_decode_templates --case affine_decode --reps 16
--batches 3`, 3 passes (on the 3080 Ti one format per pass, `--only`,
because its 12 GB cannot hold every format's copies), then
`affine_rule.py`. KiB of codes per SM at 1 / 2 / 4 / 8 / 16 rows;
"never" means no measured size passed:

| Form | Kind | sm_121 (GB10, 48 SMs) | sm_86 (3080 Ti, 80 SMs) |
| --- | --- | --- | --- |
| F16, groups of 128, zero points (AWQ/GPTQ computing in F16) | plain | 682 / 85 / 10 / 32 / 5 | 409 / 38 / 25 / 19 / 19 |
| BF16, groups of 128, zero points (GPTQ) | plain | 682 / 85 / 5 / 5 / 5 | 256 / 25 / 19 / 19 / 19 |
| BF16, groups of 64, MLX offset | plain | 682 / 426 / 85 / 5 / 5 | 409 / 409 / 25 / 19 / 19 |
| BF16, groups of 32, MLX offset | plain | 682 / 682 / 85 / 32 / 5 | 409 / 409 / 102 / 19 / 19 |
| F16, groups of 128 | GLU | never / 85 / 85 / 85 / 85 | 1,088 / 51 / 51 / 51 / 51 |
| BF16, groups of 128 | GLU | never / 85 / 85 / 85 / 85 | 51 / 51 / 51 / 51 / 51 |
| BF16, groups of 64, MLX offset | GLU | never / never / 85 / 85 / 85 | never / 51 / 51 / 51 / 51 |
| BF16, groups of 32, MLX offset | GLU | never / never / never / 85 / 85 | never / 76 / 51 / 51 / 51 |

The smallest measured sizes are 5 KiB an SM (plain, 256 KiB of codes) and
85 / 51 KiB (GLU, 4 MiB) on the two devices; smaller products keep F32. At
one row on the GB10 the plain products pay from Llama 3.3 70B's q_proj
(32 MiB: 1.27 to 4.2 times F32; Qwen3.8 27B's q_proj, 30 MiB, tied 1.01
to 1.04 except groups of 64, faster in all 3 passes), and the GLUs tie or
lose at every size (Llama 3.3 70B's gate/up, 224 MiB: 0.90 to 0.99), both
kernels bound by the same weight bytes. On the 3080 Ti at one row: Llama
3.3 70B's q_proj (409 KiB, 1.35 to 5.5; Qwen3.8 27B's, 384 KiB, 0.58 to
0.92), BF16 groups of 128 from Qwen3.8 Flash's in_proj_qkvz (256 KiB, 1.20
up; its q_proj, 192 KiB, 1.00); F16 GLUs from Qwen3.8 27B's gate/up (1,088
KiB, 1.22 up; a 77 KiB GLU 0.94), BF16 GLUs of groups 64 and 32 lose at
every size (0.99 and 0.81 at 2,867 KiB).

Forms not measured keep F32 (review 2): the table is keyed on the offset
form too, so GPTQ-style zero points at groups of 64 or 32 and MLX's offset
form at groups of 128 run F32, and so do act-order GLUs (two gathered
inputs). Devices without a table (every architecture but sm_86 and sm_121,
sm_120 included) keep F32; before this slice they took the tiles from 64
KiB an SM.

GB10 confirmation (`devthresh-c1`, the by-rows build, 3 passes,
`confirm_rows.py` in the scratch: the `.rows` arm against `.f32` in each of
580 cells, 386 with the tiles). Four tiles cells failed rule (a): MLX
groups of 64 at Qwen3.8 27B's q_proj (1 row, 0.985) and o_proj (2 rows,
0.996), groups of 32 at q_proj (2 rows, 1.036) and a 1.25 MiB product (8
rows, 1.014). Following the prereg, the GB10 values are now derived from
all 6 passes (table run and confirmation, a cell failing in either the
`.tiles` or the `.rows` arm counting as failing), which raised groups of 64
from 640 / 128 / 64 to 682 / 426 / 85 at 1 / 2 / 4 rows and groups of 32
from 640 / 10 to 682 / 32 at 2 / 8 rows; every other value held. Three
F32 cells read 0.86 to 0.92 (the same kernel in both arms: run noise, one
pass each). The rerun on the final build: GB10_AFFINE_RERUN.

Split-K on sm_86 (ruling b): at Qwen3.8 27B's N = 5,120 shapes (o_proj
K 6,144, down_proj K 17,408) the device chooses split 2. Forcing split 1
is 1.08 to 1.45 times faster at some row counts and 0.69 to 0.77 at others,
and split 4 loses at every row count. No fixed split meets the rule at every
row count, so the split rule stays as it is. A row-dependent split is
**recorded as a lead**.

### conv1d implicit GEMM (`measured_ranks.h` `kConvGemmGates`)

Measured with `media_ops_gpu_test --gtest_also_run_disabled_tests
--gtest_filter='*DISABLED_Timing*'`, 3 passes. `gemm/dec` is the GEMM's
time over the decomposition's.

| Device | Gate | Evidence |
| --- | --- | --- |
| sm_121 | any tile count, field (IC/g)·K ≤ 896 (and the 16 inputs a group every device needs) | every admitted shape runs at 0.17 to 0.54 of the decomposition's time (Kokoro conv_post IC 128 OC 22 K 7, field 896: 0.28 to 0.31). Kokoro's resblock C 256 K 7 (field 1,792) loses (1.06 to 1.07); past it the GEMM loses or ties at most shapes (Kokoro text C 512 K 5: 2.20 to 2.47) and the few larger-field wins (C 512 K 5 at T 4,800: 0.87; Whisper conv2: 0.88) are not separable from the losses by tiles, so they keep the decomposition. Codec depthwise C 1,024 K 7 stays on the direct kernel (5.6 times faster than the GEMM). The confirmation pass on the final build (`devthresh-c1`) reads the same within 0.03 |
| sm_86 | any tile count, field (IC/g)·K ≤ 896, ≤ 384 outputs and ≥ 32 inputs a group | from field 1,792 on, the decomposition wins whatever the tile count (gemm/dec 1.18 to 1.71). Whisper conv1 IC 128 OC 1,280 K 3 (field 384) ties (0.98 to 1.02 over 3 passes), so it is excluded by its 1,280 outputs a group. At C16 K7 (field 112) the direct kernel ties the GEMM (1.00). Every remaining shape with field ≤ 896 runs 0.11 to 0.60 |

conv_transpose_1d's polyphase GEMM stays ungated on both devices: the
largest gemm/gather ratio on the 3080 Ti is 0.27.

### EXL3 reconstruction crossover (`validate.cc` `DeviceCrossover`)

Measured with `exl3_linear_test --gtest_also_run_disabled_tests
--gtest_filter='*DISABLED_Timing*'`, 3 passes, and `exl3_rule.py`. Values
are packed time over fused-reconstruction time (> 1: fused is faster).

| Device | Crossover | Evidence |
| --- | --- | --- |
| sm_121 | by K·N class within the measured span (896×896 to 4,096×14,336 values): at 896×896 unfused from 64 rows and fused from 129, to 4,864×896 fused from 192, above fused from 768; outside the span upstream's 145/1,024 | 896×896: 1.66 at 64 rows, 3.2 at 144. 896×4,864: 0.58 at 64, 0.94 to 0.95 at 144, 1.08 at 192; 4,864×896 1.30 from 96. 2,048×6,144: 0.95 at 512, 1.08 to 1.13 from 768; 4,096×4,096 1.01 to 1.07 at 512, 1.44 at 768; 4,096×14,336 0.94 at 512, 1.31 at 768. At 896×896 and 64 to 128 rows the unfused reconstruction ran 20.0 us against the fused 26 in all 4 passes (review 3), so the GB10 keeps that one unfused range, to 128 rows (orchestrator ruling 1): at 144 rows the passes were bimodal (unfused faster in some, slower in others), 145 to 191 rows were not timed, and the fused path won at 192, so above 128 rows the fused path (3.2 times the packed GEMM's speed at 144) takes them; elsewhere the fused path beat the unfused one at every winning cell. The confirmation pass (`devthresh-c1`) selects only winning cells too |
| sm_86 | the same classes within the same span, fused only; outside the span upstream's 145/1,024 (the fused path beat the unfused one at every winning cell) | 896×896: 2.45 at 64 rows. 896×4,864: 0.86 at 64, 0.88 at 144, then 1.30 up from 192. 4,096×14,336: 0.98 at 512, 1.052 at 768, 1.11 up from 1,023. The fused path beats the unfused one at every winning cell, so sm_86 declares no unfused range |

Sizes outside the measured span keep main's choice (ruling 3): the
packed GEMM and its row tiles to 144 rows, upstream's unfused
reconstruction from 145 and fused from 1,024. That covers Qwen2.5 0.5B's
896×128 k/v projections (no cell timed them) and its 896×151,936 head.

The pinned sources' tuned unfused reconstruction (GB10, priority 5) ranks
above the generic paths only where `DevicePath` keeps the unfused path for
the weight's size (ruling 2, `PinnedUnfusedPriority`); elsewhere it ranks 0,
below the generic fused reconstruction and the row tiles. At 1,023 rows the
generic fused path ran 35.9 us against the pinned unfused 50.7 at 896×896,
221 against 400 at 896×4,864 and 169 against 301 at 4,864×896. A
pinned-only (frozen) profile has no generic paths and keeps its pinned
reconstruction. The pinned fused reconstruction keeps priority 5.

The generic source now requires the packed capacities (ruling c, review
#6). Without them, a source holding only the GEMV had no candidate between
the GEMV's 8 rows and a weight's crossover on sm_86. `SelectedSource` now
refuses such a source. `TheGenericSourceTakesTheDevicesMeasuredCrossover`
checks every row count from 1 to 2,048 on each size class, on both
devices: each has a candidate, and the fused reconstruction leads only from
the weight's own crossover.

Review 2 fixes: each size class now ends at its largest measured size
(896×896 and 4,864×896 values; the first cut at 4 Mi and 8 Mi let an
unmeasured 1,536×1,536 weight take the fused path from 64 rows, where the
next larger measured size lost). Where no weight size of a device has an
unfused range (none since ruling 3, which keeps upstream's for unmeasured
sizes; sm_86 before it) the generic source drops the unfused
reconstruction, so its tuning facts for it drop too: an empty
implementation name in them had made the planner refuse every model on the
GB10 ("owned device facts have an invalid tuning key"; the Qwen3.8 MLX
start found it, `TheGenericSourceTakesTheDevicesMeasuredCrossover` now
checks the facts). The pinned sources' reconstructions moved from priority
4 to 5, so the generic fused reconstruction (4 past its crossover) stays
below them on the shapes their caches tuned; ruling 2 (above) then limits
the unfused one's 5 to where the crossover keeps the unfused path. The generic packed GEMM's row tiles
now run to 767 rows (the largest crossover less one) on both devices, where
they ran to 144: DevThresh's packed arm is that path. The multi-GEMM's row
tiles stay at 144 (D2's measured range; it has no reconstruction
alternative, review 3).

### GGML MMVQ and the vecq GLU on sm_86 (`measured_ranks.h`)

From `llmp_vecq_bench --sweep` at 2,560×10,240 and 4,096×4,096. MMVQ takes
2 to 8 columns for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K and
IQ4_NL. Across both shapes and every column count, its weakest cell is
1.12 times llmp.vecq's speed (Q8_0) and its strongest 1.40 (IQ4_NL). The
fused vecq GLU keeps one column only: from 2 columns on, the decomposition
was more than 5% faster for every one of those encodings. Q4_K's single
column (MMVQ 1.25 to 1.62 there) stays with llmp.vecq, as on the GB10, where
that column measured slower end to end (ruling d). The other encodings the
sweep shows faster under MMVQ (IQ2/IQ3, Q2_K, Q3_K, MXFP4, IQ4_XS) are not
routed to MMVQ by the decomposition on either device: **a lead**.

End-to-end confirmation (ruling e): Llama 3.2 1B, decode at C1/C2/C4
(`speed_gate.py --family llama32 --cells 1,2,4`, ABBA blocks, the page cache
dropped for the artifact before each server start), main (`07473be5`
refbuild) against this tree, on the 3080 Ti under a shared hostlock hold.
The rule was set before the Q4_K_M run: a block is excluded when any of its
runs starts with a 1-minute load above 4. Another slice's compile can share
the hold, and one did during the Q8_0 run's third block, which dropped both
arms to 290 to 810 tok/s. Neither model shows a measurable end-to-end difference:

| Model | Blocks | C1 decode tok/s (new / old) | C2 | C4 |
| --- | --- | --- | --- | --- |
| Q4_K_M (Q4_K/Q6_K MMVQ rows) | block 4 (the only one under the load rule) | 788 / 792 | 956 / 967 | 1,214 / 1,212 |
| Q4_K_M | all 4 blocks, mean (range) | 787 (774-796) / 789 (779-795) | 944 (894-965) / 955 (929-979) | 1,211 (1,195-1,221) / 1,211 (1,150-1,236) |
| Q8_0 (prepared Q8_1 rows only; dense Q8_0 MMVQ stays retired) | blocks 1-2 | 771 / 774 | 779 / 787 | 1,341 / 1,349 |

The arms' ranges overlap in every cell, so this is neither a proven gain
nor a proven loss. On a 1B model, with hidden size 2,048, decode is bound by
launch overhead and the non-product work, not by the products the kernel
cells measured (1.12 to 1.40 times faster at 2,560 x 10,240 and 4,096 x
4,096). The rows stay, selected by the per-cell kernel rule. A larger GGUF
model's decode on the 3080 Ti is **the confirmation still owed** for a
measured end-to-end gain.

## GB10 confirmation on the final build (prereg `addendum_rows`)

All on the final tree's spark-native build (`devthresh-b7`, rebased onto
`8c31b5ad`), against main's `edbfc13a` refbuild; page cache dropped before
every server start, arm order alternated.

Kernel cells (`devthresh-c3`, `llmp_decode_templates --case affine_decode
--reps 16 --batches 3`, 3 passes, `confirm_rows.py 121 48`): all 373 cells
where `.rows` takes the tiles pass rule (a). Of the 207 cells where it keeps
F32 (the same kernel as the `.f32` arm), 7 read below 0.95 on the
unpaired medians (0.86 to 0.95: AWQ Llama v_proj at 1 row, GPTQ and MLX
sweeps at 2 to 4 rows). Paired with the `.f32` run just before it, the
F32-keeping cells' median ratio is 1.000, and the flagged ones swing both
ways across passes (MLX 32 4,096×2,048 at 1 row: 1.37, 0.95, 0.91), so it
is same-kernel noise, not a selection loss. No threshold moved.

End to end:

| Cell | main (`edbfc13a`) | DevThresh | Reading |
| --- | --- | --- | --- |
| Qwen3.8 Flash Next MLX 4-bit, literal completions, `ignore_eos`, 128 tokens, C1 decode tok/s (2 starts an arm) | 23.37, 23.32 | 24.23, 24.26 | +3.9%, ranges apart over 2 starts (no loss; too few runs to prove a gain) |
| same, C2 aggregate | 35.98, 35.71 | 36.70, 36.72 | +2.4%, ranges apart over 2 starts |
| same, C4 aggregate | 50.49, 50.44 | 50.43, 50.53 | tie |
| Qwen2.5 0.5B EXL3 4.5 bpw, `prefill_chunk` 512, `speed_gate.py` 2 ABBA blocks: C1 / C4 prefill s | 0.442 / 1.783 | 0.407 / 1.662 | -7.8% / -6.8%, not proven (upper bounds +3.0% / +9.9%) |
| same, C1 / C4 decode tok/s | 239.6 / 423.0 | 240.4 / 425.2 | tie |

The EXL3 verdict reads INVALID because the gate expects 128 tokens and C4
stopped at 92 in every run of both arms (the family's prompts end early;
the arms agree). The prefill and decode readings above are its per-cell
means. The C2/C4 MLX runs' `greedy_ok` (batched text equal to the solo
run) is false in both arms alike: an agreement check, not a quality one.
Conv: `Qwen3TtsCodecGpu` (the codec's convolutions through the gated
GEMM) passes on the final build. The prefill cell cannot time 145 to 191
rows at 896×896, so ruling 1's boundary (fused above 128) stands.

## Prereg conflicts

- The 0.96 bar (prereg `affine_tiles.threshold`, `conv1d_gemm.rule`,
  `exl3_reconstruct.rule`) is replaced by the 1.05 / proven rule above.
- The prereg's split clause ("within 1.05 of the best forced split") is
  replaced by ruling (b): a split rule only where one split wins at every
  row count.

## Scripts

`affine_rule.py`, `conv_table.py`, `exl3_rule.py`, `split_rule.py` and
`vecq_bands.py` are kept with the slice's scratch outputs. The raw samples
are not in Git (AGENTS.md rule 8).
