<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MLA-MHA: expanded multi-head MLA prefill, chosen by measured cost (M3.5; owner, 2026-11-18)

## 1. What changed

`attention.mla` (src/components/mla.cc) gains a second prompt form. The absorbed form, which
every step used before, projects each query into the latent (W_kb) and attends the latent cells
with one KV head (K kv_lora + rope, V kv_lora), then projects the result out by W_vb. The expanded
form multiplies the read cells' latents by kv_b into per-head K_nope and V, appends the cells'
shared rotary key to every head, and runs plain multi-head attention at K qk_nope + rope, V v_dim:
the prefill that vLLM, SGLang and ExLlamaV3 run. Both are the same product, rounded differently.

- **Choice per segment** (`ExpandedGroup`): only prompt segments (prefill or score, two rows or
  more, not row-invariant) on a step whose mode allows it. Decode, verify and row-invariant steps
  keep the absorbed form in every mode. By default (`MlaPrefill::kMeasured`) a segment is expanded
  only where a band of the measured table `kExpandedPrefill` holds its device architecture, MLA
  geometry, rows and read cells; nothing is extrapolated.
- **Memory bound**: the expanded form's bytes for a segment (one head group's kv_b columns, K and
  V in F32 and F16 and the rotary repeat; the read latents in F32; the segment's whole query
  `q_full`; its per-head outputs, twice while groups are joined; the step's decoded and transposed
  k_b/v_b copies) are held to the absorbed form's own query, latent attention and projected output
  (`AbsorbedBytes`). Those three are not live at once, so the bound allows up to 1.09x (Mistral
  Small 4) to 1.17x (GLM-4.7-Flash) of the absorbed form's peak: a coarse D-085 bound. The heads
  run in the largest group that fits; none fitting keeps the absorbed form. A step mixing both forms
  (`BoundMixedStep`) must also fit both queries over its rows, else its expanded segments drop to
  one head a group, else the whole step stays absorbed.
- **Kernel**: K 128 / V 128 (Mistral Small 4: nope 64 + rotary 64) runs GGML's MMA flash attention as is; K 256 / V 256
  (GLM-4.7-Flash) needed a new group-one D256/V256 MMA instance (`fattn_mma.cu`,
  `fattn_mma_common.cu`, `capabilities.cc`, `validate_ext.cc`, `lower.cc`, `recipe_entries.inc`).
- **Policy and diagnostic**: planner options `mla_expanded_prefill` (default; disabled: absorbed
  everywhere) and its opt-in child `mla_expanded_always` (every eligible segment). The service's
  `LLMP_DIAGNOSTIC_MLA_PREFILL=absorbed|measured|expanded` is validated with the other diagnostic
  switches (runtime/commands.cc; any other value refuses the service), carried as
  `ServingOptions::diagnostic_mla_prefill` and `ComponentBuildOptions::mla_prefill`, and applied as
  the target policy's options, so the plans' policy digest carries it. It does not reach a drafter
  stage on the admitted route (no MLA drafter is served today).

DeepSeek V4 is `attention.mqa`, so this does not apply to it.

## 2. Pre-registration

[prereg.json](prereg.json), written before any timed or quality run: a band enters the table only
where the expanded arm's prefill median is at least 1.05x the absorbed arm's with disjoint ranges
(AGENTS.md rule 11, speed features must win); decode keeps the absorbed form (plan diff, decode
within its range or D-085); quality by F8's Q-gates under their committed bounds.

## 3. Crossover (GB10, default 4,096-row chunk)

`speed.sh` (one fresh server an arm, page cache dropped; F1's bench.py speed, 3 repeats a run, two
runs an arm alternated A E E A, so n = 6), `summarize.py`. Prefill tok/s, min-max and median.

Mistral Small 4 MXFP4 GGUF (artifact 017caadc, spark-b, job mlamha-x3):

| depth | absorbed | expanded | median ratio | verdict |
| --- | --- | --- | --- | --- |
| 512 | 666.2-855.3 (853.7) | 879.9-891.9 (888.2) | 1.040 | below 1.05: absorbed |
| 1,024 | 1,268.2-1,280.6 (1,274.4) | 1,373.1-1,387.6 (1,380.2) | 1.083 | band |
| 2,048 | 1,650.6-1,664.6 (1,656.7) | 1,857.4-1,891.8 (1,882.6) | 1.136 | band |
| 4,096 | 1,736.9-1,750.9 (1,744.3) | 1,970.1-1,979.8 (1,974.4) | 1.132 | band |
| 7,680 | 1,612.5-1,625.3 (1,622.0) | 1,786.4-1,798.3 (1,792.1) | 1.105 | band |

Mistral Small 4 EXL3 2.03 (artifact c6936380, spark, job mlamha-x4):

| depth | absorbed | expanded | median ratio | verdict |
| --- | --- | --- | --- | --- |
| 512 | 1,199.9-1,237.4 (1,220.9) | 1,265.7-1,293.6 (1,275.8) | 1.045 | below 1.05: absorbed |
| 1,024 | 1,597.3-1,623.7 (1,602.2) | 1,741.2-1,758.4 (1,749.4) | 1.092 | band |
| 2,048 | 1,686.3-1,742.7 (1,722.5) | 1,923.9-1,944.1 (1,936.3) | 1.124 | band |
| 4,096 | 1,661.8-1,689.7 (1,687.6) | 1,918.1-1,923.6 (1,920.1) | 1.138 | band |
| 7,680 | 1,569.2-1,572.8 (1,571.0) | 1,727.8-1,735.2 (1,731.3) | 1.102 | band |
| 16,384 | 1,309.2-1,314.9 (1,311.7) | 1,339.0-1,342.4 (1,340.3) | 1.022 | below 1.05: absorbed |

(An earlier run under the looser pre-review memory bound, job mlamha-x2, lost 4% at 32,768.)

GLM-4.7-Flash GGUF (artifact 090a8926, spark, job mlamha-x4): the expanded form wins at 512
to 4,096 (1.084, 1.154, 1.174 and 1.092, disjoint ranges) and ties at 8,192 (1.001):

| depth | absorbed | expanded |
| --- | --- | --- |
| 512 | 1,588.0-1,653.5 (1,634.6) | 1,734.7-1,790.9 (1,771.2) |
| 1,024 | 1,987.9-2,000.8 (1,995.6) | 2,284.3-2,308.7 (2,303.0) |
| 2,048 | 2,067.0-2,088.0 (2,075.5) | 2,420.1-2,448.1 (2,436.5) |
| 4,096 | 1,872.9-1,877.0 (1,875.1) | 2,035.4-2,054.6 (2,048.2) |
| 8,192 | 1,622.8-1,626.3 (1,625.2) | 1,613.4-1,635.9 (1,627.5) |

GLM gets no band: its short Q-gate fails one cell under the expanded form (section 5).

Decode (decode_slope_tok_s) is the same in both arms of every run: decode keeps the absorbed form.

### The table (`kExpandedPrefill`, arch 121)

Mistral Small 4's geometry only (latent 256, rotary 64, nope 64, V 128, 32 heads), where both
formats won by at least 1.05x with disjoint ranges from 1,024 to 7,680 tokens:

| min rows | read cells | measured cells it covers |
| --- | --- | --- |
| 1,024 | 1,024-2,047 | 1,024 over 1,024 (1.083 GGUF, 1.092 EXL3) |
| 2,048 | 2,048-4,096 | 2,048 and 4,096 from the start (1.124-1.138) |
| 3,584 | 4,097-7,680 | the second chunk of 7,680 (3,584 rows; 1.102-1.105 over the prompt) |

Every band keeps rows at least half its largest read, as the measured cells did; fewer rows over
more cells (a short follow-up turn deep in a conversation) stays absorbed, since the expansion
costs the read cells while the attention saving scales with rows.

A first confirmation (job mlamha-c1) showed no change: the table had been keyed on nope 128 (the
previous builder's device test geometry), while the checkpoint's is 64 (a `--debug-plans` run
printed the segment shapes). The table, the device test and the unit test now use 64.

## 4. Confirmation against main (the final tree)

The final tree's default (`measured`) against main's refbuild (74c99acf), same speed.sh, M T T M.

Mistral Small 4 MXFP4 GGUF (spark-b, job mlamha-c2), prefill tok/s:

| depth | main | this tree | median ratio |
| --- | --- | --- | --- |
| 512 | 708.5-860.1 (840.3) | 849.3-860.4 (855.6) | 1.018 (absorbed; within main's range) |
| 1,024 | 1,235.1-1,283.1 (1,274.7) | 1,375.2-1,388.2 (1,381.9) | 1.084 |
| 2,048 | 1,625.2-1,667.0 (1,657.6) | 1,858.8-1,882.4 (1,873.3) | 1.130 |
| 4,096 | 1,740.6-1,753.6 (1,746.1) | 1,986.0-1,990.8 (1,988.1) | 1.139 |
| 7,680 | 1,619.8-1,626.3 (1,623.8) | 1,792.3-1,801.6 (1,798.6) | 1.108 |

Decode is unchanged: 39.8-43.7 tok/s in main's arm and 40.3-43.7 in this tree's across the
depths. `plans.sh` (a 3,144-token turn, `--debug-plans`) and `plan_diff.py`: the decode plans
select the same implementations as main's (identical: True).

Mistral Small 4 EXL3 2.03 (spark, job mlamha-c3), prefill tok/s:

| depth | main | this tree | median ratio |
| --- | --- | --- | --- |
| 512 | 1,203.7-1,244.9 (1,225.3) | 1,191.3-1,221.4 (1,216.5) | 0.993 (absorbed; ranges overlap) |
| 1,024 | 1,598.1-1,620.7 (1,612.4) | 1,725.3-1,753.4 (1,738.2) | 1.078 |
| 2,048 | 1,729.8-1,750.3 (1,741.2) | 1,911.2-1,934.5 (1,928.3) | 1.107 |
| 4,096 | 1,686.4-1,689.7 (1,687.0) | 1,910.7-1,914.6 (1,913.6) | 1.134 |
| 7,680 | 1,570.5-1,575.2 (1,573.9) | 1,724.4-1,728.1 (1,725.0) | 1.096 |
| 16,384 | 1,310.5-1,314.7 (1,312.2) | 1,318.7-1,342.3 (1,338.9) | 1.020 (outside the bands: absorbed past 7,680) |

Decode 44.7-52.3 tok/s against main's 45.4-52.3, within range.

**Finding:** in the expanded 3,144-row plan the K 128 / V 128 attention lowered to the decomposed
product, `ggml.soft_max` and product (140 soft_max selections, 35 layers x 4 head groups), not a
fused MMA kernel; the gain above is without it. Cause (MLA-MHA2): `CommonAttention` required the
mask's rows to cover whole 64-row tiles from 1,024 rows, and the framework pads masks to 32 rows,
so any chunk of rows 1..32 mod 64 fell to the decomposed form. MLA-MHA2 takes the 32-row tile
there: those prompts now run about 2x faster (3,144 rows: 1,834 against 921 tok/s EXL3, 1,828
against 875 MXFP4) and the bands were re-measured
([report](../m35-mla-mha2/README.md)).

## 5. Quality

All gates ran with `LLMP_DIAGNOSTIC_MLA_PREFILL=expanded`, which takes the expanded form on every
eligible prompt segment, a superset of what the table selects, at 512-row chunks. Bounds are the
committed ones, unchanged. Cells read PPL change %, mean |dNLL|, hard mismatches.

- **Mistral Small 4 MXFP4_MOE against llama.cpp** (F8's Q-gate, `gate.sh`; the `mistral` metadata
  arm at five geometries; bounds-{short,depth}-mistral.json; spark-b, job mlamhaq-a): every cell
  passes. Short (bound 3.99 / 0.246 / 126): worst ppl 1.306 (b64), mean 0.193 (faoff), hard 40.
  Depth (bound 2.0 / 0.204 / 621): worst ppl 0.726 (b2048), mean 0.163 (b2048), hard 178.
- **Mistral Small 4 EXL3 2.03 against ExLlamaV3 v1.6.6** (F8b's `quality.sh m-gate 2`; four
  geometries; spark, job mlamhaq-b): every cell passes. Short (bound 1.0 / 0.095 / 7): worst ppl
  0.282, mean 0.068, hard 5. Depth (bound 1.0 / 0.069 / 14): worst ppl 0.132, mean 0.055, hard 6.
  A second dump is identical row for row (reproducible at a fixed composition).
- **GLM-4.7-Flash, F5's gate against llama.cpp** (spark, job mlamhaq-c): depth passes every
  geometry (worst ppl 0.221, mean 0.073, hard 12 against 2.0 / 0.088 / 24). Short **fails one
  geometry**: faoff 4 hard mismatches against a bound of 3 (mean 0.081 against 0.086). The other
  four pass (hard 1-3, mean 0.079-0.084). The absorbed form on the same tree (job mlamhaq-c2)
  passes all five (hard 0-1, mean 0.063-0.067). The expanded form is measurably noisier on GLM's
  short prompts, so GLM gets no band (section 3) until a quality re-gate against an independent
  truth settles it (open item).

### Device test against FP64

`components_catalog_gpu_test` `MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads` runs both
forms at both production geometries (a chunk from the start, 512 rows over 512 cells, and one at
depth, 512 rows after 512 cells of random latents) against the component's FP64 reference. Largest
gap of the largest output:

| geometry, case | absorbed GB10 (sm_86) | expanded GB10 (sm_86) |
| --- | --- | --- |
| 320/256, start | 4.25e-4 (4.17e-4) | 5.35e-4 (5.33e-4) |
| 320/256, depth | 5.14e-4 (5.19e-4) | 5.55e-4 (5.58e-4) |
| 576/512, start | 1.3e-2 (1.3e-2) | 9.65e-4 (2.3e-3) |
| 576/512, depth | 1.17e-2 (1.18e-2) | 9.85e-4 (3.24e-3) |

(GB10: spark job mlamha-gb10 on the final tree; sm_86: the workstation's RTX 3080 Ti.)

The expanded form is held to the pre-registered 4e-3. **At 576/512 the existing absorbed kernel
itself misses that 4e-3** (1.2e-2 to 1.3e-2: it rounds Q, the 576-wide K and the probabilities to
F16 over a 512-wide V), so the absorbed form keeps the GPU catalog's 2e-2; the expanded form is
closer to FP64 there.

### Unit test bound (deviation from the pre-registration)

`components_test` `MlaExpandedPrefillMatchesReference` was pre-registered at 2^-11 of the largest
output. Counting `q_full` in the memory bound (review finding 3) admitted no head group at the
fixture's 32-wide latent, so the fixture's latent was widened to 192, where the expanded form
measured 5.1e-4 against 2^-11 = 4.9e-4. The test now holds 2^-10. This is a judgement bound chosen
after that run, not a derivation: the expanded form rounds K and V to F16 (2^-11 relative each)
where the CPU reference keeps them exact, and those errors pass through softmax and W_o, so no
clean multiple of the largest output follows. The independent truths above (FP64 on the device,
the Q-gates) carry the quality claim.

## 6. Checks

- `components_test` `*Mla*` (17, including `MlaMeasuredPrefillFollowsTheTable`) and `runtime_test`
  `ServiceDiagnostics.*` (11, including `MlaPrefillArmIsAFormName`): workstation.
- `components_catalog_gpu_test` `MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads`: GB10
  (spark) and sm_86 (workstation), above.
- The shared `-LE 'models|timing'` set on the final tree: 5,071 of 5,071 passed on spark-b (job
  mlamha-shared3); the one skip is `MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, which
  applies only to the core media profile.
- The MLA `models` tests (`-L models -R 'glm|mistral|mla'`, 5 tests): passed on spark-b (job
  mlamha-models).

## 7. Open

- GLM-4.7-Flash: closed by MLA-MHA2 (FP32 truth re-gate passes; bands landed).
- Past 7,680 cells (EXL3 at 32,768 lost 4% under the earlier bound) and below 1,024 rows the
  absorbed form stays. Closing ExLlamaV3's remaining prefill lead needs an FA2-class D128 prefill
  kernel: GGML's MMA at K 128 / V 128 reaches about 15 TFLOP/s on GB10
  (docs/optimization-inventory.md).
- Mistral's expanded attention at 3,144 rows ran decomposed: closed by MLA-MHA2 (section 4).
- Fixed chunks other than the default (256-2,048) were not measured; the bands key on rows, so a
  smaller configured chunk stays absorbed below 1,024 rows.
