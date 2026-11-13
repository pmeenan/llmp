<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D3b: GGML MMQ re-derivation on upstream's expert tile list (M3.5, 2026-11-12)

Plan item D3b moves GGML to a base holding 69ee2ecc0 ("CUDA: linearize MoE
data layout for MMQ/MMF") and re-derives llmpalooza's MMQ patches onto it.
No v0.x release held it on 2026-11-12 (the newest was v0.9.0, `cd959bae`), so
the owner approved pinning the newest published build, **b12318**
(`7021f7e09`, a build tag GitHub marks prerelease; "Yes, pin b12318",
2026-11-12); a later v0.x release is an ordinary refresh. The first pass
(screens on the tree at main `57c3bc88`, registered in
[prereg-d3b-screen.json](prereg-d3b-screen.json)) is kept below; the final
gates ran on the tree rebased onto main `7227082d`, both arms built on
`spark-b` with one SDK, registered in [prereg-d3b-gates.json](prereg-d3b-gates.json)
and, for the DeepSeek and Qwen3.8 GGUF long-prompt Q-gate, in
[qgate/prereg.json](qgate/prereg.json), each written before the runs it
governs.

## Final gates (pin b12318, tree rebased onto main `7227082d`, spark-b)

Both arms were built on `spark-b` from source with the SDK main selects:
old = main `7227082d`, new = the D3b tree rebased onto it. Targeted tests
(`d3b-b-targeted`, the GGML ops, MMQ, lowering, planner, DeepSeek stage,
top-k, numerical-evidence and admission suites) pass 493 of 493.

**Quality** against independent truths ([record](d3b-final-quality.json);
DeepSeek and Qwen3.8 GGUF prompts, references and bounds in [qgate/](qgate/),
registered in [qgate/prereg.json](qgate/prereg.json) before any native dump;
the rest in [prereg-d3b-gates.json](prereg-d3b-gates.json)). Every cell passes
for both arms, and old and new dumps are identical row for row:

| Family | Truth | Phase / chunk | PPL Δ% | mean \|dNLL\| | Hard / near-tie | Bounds (hard / mean / PPL) |
| --- | --- | --- | --- | --- | --- | --- |
| DeepSeek V4 Flash UD-Q2_K_XL | llama.cpp v0.6.0 | 2K / 2,048 and 4,096 | −0.02 | 0.0966 | 10 / 100 | 48 / 0.129 / 2.0 |
| | | 8K / 2,048 | +0.12 | 0.0947 | 38 / 400 | 126 / 0.123 / 2.0 |
| | | 8K / 4,096 | +0.12 | 0.0953 | 43 / 409 | 126 / 0.123 / 2.0 |
| Qwen3.8 Flash Next UD-IQ3_XXS | llama.cpp v0.6.0 | 2K / both | +0.26 | 0.1695 | 83 / 104 | 231 / 0.221 / 2.0 |
| | | 8K / 2,048 | −0.06 | 0.1784 | 330 / 485 | 1002 / 0.230 / 2.0 |
| | | 8K / 4,096 | +0.02 | 0.1798 | 306 / 505 | 1002 / 0.230 / 2.0 |
| gpt-oss-120b MXFP4 | exact FP32 forward (F4) | 9,215 targets / 2,048 | +5.65 | 0.2162 | 414 / 667 | 1068 / 0.25 / 14.08 |
| | | 9,215 / 4,096 | +6.53 | 0.2249 | 439 / 711 | 1068 / 0.25 / 14.08 |
| Muse Glimmer 30B Q4_K_M (dense) | llama.cpp v0.6.0 (F3) | 9,215 / 2,048 | −0.18 | 0.0517 | 2 / 234 | F3's depth bounds |
| | | 9,215 / 4,096 | −0.07 | 0.0516 | 0 / 212 | F3's depth bounds |

The DeepSeek and Qwen bounds come from the llama.cpp reference's own spread
over five geometries (F4's rule). Gemma 4 26B-A4B, Qwen3.8 NVFP4 and the
dense Llama/Qwen2 decoders are covered by their model tests against llama.cpp
and frozen references (below).

**Final checks** (spark-b, rebased tree): the shared `-LE 'models|timing'`
set (`d3b-b-shared`) passed 4,716 of 4,717; the one failure,
`sources.gemma_moe`, is the source pin of upstream's `topk-moe.cu`, which
b12318 changes by 10d4846a5's NaN guard (a NaN biased routing weight
becomes −FLT_MAX); the test is re-pinned to b12318's digest after Gemma 4
26B-A4B's routing passed its llama.cpp model tests, and `-L sources`
re-runs clean (`d3b-b-sources`). The models tests of the touched families
(`d3b-b-models`, `-L models -R "Dsv4|GptOss|Gemma26|Gemma4|Qwen38|DenseDecoder|Qwen2|Llama"`)
pass 151 of 155, none skipped. The four failures are
`DecisionServingGpu.Clef*AgainstLlamaCpp`, which the `Llama` pattern
caught. They fail on spark-b's store, which lacks the Clef decision
composition (`54339f8c…`; it is on spark), before any product runs. No
frozen pin needed re-recording.

**Speed** (coarse 10% rule, [record](d3b-final-speed.json), job
`d3b-b-speed`): PASS. Two-block mean slowdowns of new against old, positive
slower:

| Family | Prefill C1 / C2 / C4 | Decode C1 / C2 / C4 | Wall C1 / C2 / C4 |
| --- | --- | --- | --- |
| DeepSeek V4 Flash | +1.80 / +1.38 / +1.50 | −0.18 / −0.25 / −0.14 | +1.22 / +0.93 / +1.17 |
| gpt-oss-120b | **−5.86** / – / **−6.11** | −0.03 / – / −0.03 | −3.24 / – / −4.05 |
| Qwen3.8 GGUF | +0.26 / −0.12 / −0.53 | +0.02 / +0.11 / −1.09 | +0.17 / −0.10 / −0.63 |
| Qwen3.8 NVFP4 | +0.05 / −0.07 / −0.09 | −0.16 / +0.02 / +0.31 | −0.08 / −0.03 / −0.06 |
| Gemma 4 26B-A4B | +3.73 / – / +0.06 | +0.23 / – / −0.05 | +1.83 / – / −0.12 |
| Llama 3.2 1B Q8_0 | −0.30 / – / −0.70 | −0.80 / – / −1.27 | −0.61 / – / −1.02 |

- **DeepSeek's prefill cost is +1.4-1.8%**, the same as the first screen's
  +1.4-2.0%. Its UD-Q2_K_XL gate/up pair runs at a fixed J = 128 list and
  its down product on ds4's D2R kernel, so the tile-width choice does not
  explain it; it is not localized (no profile was taken). Recorded as a
  cost inside the 10% check, not fixed.
- **Gemma 4 26B-A4B's C1 prefill is +3.7%** in both passes (+3.6% in the
  screen); its C4 prefill is unchanged. Unexplained and not localized either; both costs are inside the coarse 10% bound and are listed under M9's optimization pass in plan.md.
- **G6 on the new base** (`d3b-b-quality`, one block, same binary):
  gpt-oss-120b with FP4 activations against its default Q8_1 is 8.8% (C1)
  and 8.9% (C4) faster in prefill, decode within 2.5%. The Q8_1-activation
  gap stays open.

## Patch disposition (v0.9.0 series → b12318)

| Patch | Disposition |
| --- | --- |
| 0001 adaptations | Rebased. Upstream moved `ggml_cuda_kernel_can_use_pdl` and the launch context's constructor into `ggml-cuda.cu`, which llmpalooza does not compile; both are defined in `src/kernels/ggml/ggml_support.cu` (PDL by PTX version, no environment switch) |
| 0004 compact expert tiles | **Dropped.** Upstream's `tile_spec` list (69ee2ecc0) is the same bounded list (`ceil(rows/J) + experts` entries), built by `mm_ids_helper` for every type, tiling and stream-k. Its NVFP4 scale-tail padding is kept as 0020 |
| 0005 IQ2 compact-pair occupancy two | Re-derived as **0021** on the list (the caller builds it for J = 64) |
| 0010 Q8 dispatch descriptors | quantize.cu/.cuh part dropped (no caller; upstream cd4ed902e changed the quantizer's signature); MMVQ part unchanged |
| 0014 MMQ column groups | Ported (`ntx` → `ntj`) |
| 0015 MXFP8 activations | Ported (textual conflicts only) |
| 0016 MMQ expert column groups | Re-derived: a group is the list's seam entries per expert, rounded up; screened below |
| 0002, 0003, 0006-0009, 0011-0013, 0017-0019 | Apply unchanged (0002's build commit updated) |
| 0020 NVFP4 scale tail | New number for 0004's remaining hunk |
| G6c loop pipeline (parked 0018 v6) | Not ported in this pass; see "G6c" |

Other upstream changes the base forces on llmpalooza's code: the YaRN
correction-dims helper moved to `ggml-impl.h` and takes `truncate` (D3c's
1fa7f1c48; every caller passes `true`, the old rounding, and no llmpalooza
rope sets upstream's flag word `op_params[3]`, so bits are unchanged; D3c's
move of `yarn_unrounded` onto that word is not done), `ggml_cuda_should_use_mmvf`
takes the weight tensor, `quantize_row_q8_1_cuda` lost `ids`/`type_src0`,
the radix top-k state is 128-byte aligned and the bitonic path's width
threshold is 512 (or 1,024 for up to one SM's worth of rows): `PlanTopK`
follows. Expert tile widths follow upstream's choice against an expert's
mean share of the routed rows on every device (69ee2ecc0), and DeepSeek's
D2R product reads its expert bounds from the list's per-expert entries.

## Review follow-up and the rebase onto main `f2ed4263` (2026-11-13)

The tree was rebased onto main `f2ed4263` (D5's CUDA 13.5 SDK, tools3a/3b,
fill1/2, F11b-1); every check below ran on SDK `deb566c1b3e8c436`.

- **The DeepSeek community IQ2_XXS artifact** (v1 `a4fb10cc…`) is the one
  served artifact on 0021's occupancy-two pair and the J = 64 GLU
  write-back, now launched over upstream's list in stream-k. Its coarse
  speed check against main `f2ed4263` (old arm a `tools/refbuild`, both
  arms on spark-b, registered in [prereg-d3b-iq2xxs.json](prereg-d3b-iq2xxs.json),
  [record](d3b-iq2xxs-speed.json), job `d3b-m-iq2speed`) passes: prefill
  +0.80 / +1.11 / +1.15% (C1/C2/C4), decode −0.15 / +0.07 / +0.58%. Its
  frozen-heads test (`Dsv4EngineTargetGpu`, PublishedIq2xxsMatchesFrozenHeadsStateAndSpill)
  and the IQ2 pair stage tests pass unchanged.
- **The split-launch test discriminates again:** a shape with 120 tiles splits
  on both the GB10 and the RTX 3080 Ti (asserted with the planner's stream-k
  fixup size, `MulMatQStreamKFixupBytes`), and under Q8_1 and MXFP8 the
  launcher's group must differ in bits from upstream's order and from groups
  of one. The whole-tile test asserts no split.
- **Discrete GPU** (workstation RTX 3080 Ti, `hostlock shared`,
  `ctest --preset native-gpu -R "GgmlExtOps|GgmlMmq|GgmlStepProgram|GgmlLowerDsv4|…|TopK|Argsort|Mmvf|Fattn"`):
  119 of 119 pass, the expert-group tests among them; 25 GB10-only cases
  (MXFP8 activations, owner attention and its Gemma cohorts) are skipped
  by their device gates.
- **Merged-tree checks:** spark-b `d3b-m-targeted3` (setup, fresh build,
  `-L sources` 5/5, then the targeted GGML/MMQ/lowering/planner/DeepSeek
  stage/top-k/evidence/admission tests 493/493, none skipped); spark
  `d3b-m-models4` (the `DecisionServingGpu` suite first, the Clef
  against-llama.cpp cases among it, then the touched families' model
  suites: 87 of 87 pass, none skipped). No frozen pin or register count
  changed after the rebase.
- The upstream fused NVFP4 gate/up comparison moved to D3c; the MMVF layout
  mirror in `validate.cc` follows b12318 (data-pointer alignment), and
  `float_route.cc` notes the BF16 branch it does not yet mirror.

## First pass: correctness (spark, tree at main `57c3bc88`)

All on `spark` (GB10, NVIDIA 580.178.04), `spark-native --locked`, with the
working lock pointing at b12318:

| Job | Class | Selection | Result |
| --- | --- | --- | --- |
| `d3b-targeted1` | shared | `-R "GgmlExtOps\|GgmlMmq\|GgmlLower\|Planner\|Dsv4Stages\|MulMatQ" -LE "models\|timing"` | 444 of 445 pass; `GgmlExtOpsTest.ArgsortAndTopKFindTheLargestValues` aborted on the scratch bound (upstream's new top-k, 57d04820d), fixed in `PlanTopK` |
| `d3b-targeted2` | shared | `-R "TopK\|Argsort\|GgmlExtOps" -LE "models\|timing"` (after the fix) | 100 of 100 pass |
| `d3b-models1` | gpu | `-L models -R "Dsv4\|GptOss\|Gemma26\|Qwen38\|DenseDecoder"` | 77 of 77 pass, none skipped (1,233 s) |

The model tests ran against their existing frozen references and goldens
(the DeepSeek FixedPrompt golden among them); none was re-recorded or
loosened. These are the touched areas' controls, not the release's final
quality gates. The expert-group tests were
re-derived for the tile list (`ExpertTileProductsInOneExpertGroups…`,
`SplitExpertTileProducts…`, `TheExpertRuleTakesOneExpertsTilesPerGroup`)
and pass against their FP64 references. The shared `-LE 'models|timing'`
set was not run (it waits for the release rebase).

## First pass: speed screen (spark, two blocks, coarse 10%)

`tools/speed_gate.py` with its protocol constants unchanged, two blocks per
family (below every family's `min_blocks`, so the tool says INCOMPLETE: this
is the coarse D-085 screen the registration names, not the matched 1% gate).
Old = main `57c3bc88` (GGML v0.9.0), new = the b12318 working tree, both
built on `spark`. Slowdown in percent, positive when the new arm is slower,
with the tool's one-sided upper bound in brackets; prefill is time to the
last first token, decode and wall are rates. Record:
[d3b-screen-speed.json](d3b-screen-speed.json) (raw runs outside Git).

| Family | Prefill C1 / C2 / C4 | Decode C1 / C2 / C4 | Wall C1 / C2 / C4 | Screen |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash (8K-class) | +1.76 [4.37] / +1.44 [4.47] / +1.56 [2.60] | −0.32 / −0.53 / −0.37 | +1.13 / +0.90 / +1.14 | within 10% |
| gpt-oss-120b MXFP4 | **−6.09** [−2.98] / – / **−6.14** [−5.30] | −0.05 / – / +0.19 | −3.38 / – / −3.97 | within 10%; faster |
| Qwen3.8 GGUF | +0.41 / +0.58 / −0.03 | +0.11 / +0.69 / −1.27 | +0.29 / +0.48 / −0.25 | within 10% |
| Qwen3.8 NVFP4 | −0.14 / −0.44 / −0.36 | −0.42 / −0.22 / −0.00 | −0.25 / −0.41 / −0.18 | within 10% |
| Gemma 4 26B-A4B | +3.58 [10.87] / – / −0.06 | −0.08 / – / −0.58 | +1.59 / – / −0.36 | within 10% (C1 prefill's two-block bound is wide) |
| Llama 3.2 1B Q8_0 (dense) | +1.24 / – / +1.31 | +0.70 / – / +1.14 | +0.88 / – / +1.31 | within 10% |

Peak memory moves by at most 0.09 GiB. Reading:

- **DeepSeek's prefill is about 1.6% slower.** The first-pass reading
  blamed upstream's tile width (J = 96, an expert's mean share at a 4,096-token
  chunk) and stream-k against 0004's tiled compact launch; the final gates'
  reading below corrects it: the gated UD-Q2_K_XL artifact's gate/up pair
  launches at a fixed J = 128 list and its down product on ds4's D2R kernel,
  so the tile width is not the cause, and the cost stays unexplained.
- **gpt-oss's prefill is about 6% faster**: its MXFP4 experts take upstream's
  list (the compact launch never covered MXFP4), with J chosen against an
  expert's mean share.
- The first gpt-oss attempt in `d3b-screen1` failed in both arms before
  ready: the family's artifact lives in F4's store, which a run names with
  `LLMP_TEST_V1_STORE` (as D3a's gpt-oss gates did); the rerun
  `d3b-screen-gptoss` sets it.

## Expert column groups on the tile list (0016)

Registered rule: keep 0016 only if the launcher's group is not slower than
upstream's order on gpt-oss prefill. One block each, same b12318 binary,
old arm `LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP=0` (upstream's order; job
`d3b-group3`, [record](d3b-screen-group-quality.json)):

| Family | Prefill C1 / C2 / C4 | Wall C1 / C2 / C4 | Decode |
| --- | --- | --- | --- |
| gpt-oss-120b | **−26.4** / – / **−26.3** | −16.2 / – / −18.7 | ±0.01 |
| DeepSeek V4 Flash | **−8.6** / **−9.2** / **−8.8** | −6.2 / −6.7 / −7.2 | −0.8 to +0.1 |

Upstream's order on its own list re-reads every expert's activations for
each row tile, as G6b measured on v0.9.0; grouping the list by expert keeps
those reads in L2. 0016 is kept.

## Quick quality controls (descriptive)

`speed_gate.py quality` for both arms (job `d3b-quality1`): DeepSeek V4
Flash, Gemma 4 26B-A4B, the Qwen3.8 GGUF and gpt-oss-120b score the fixed
passage with bit-identical NLL and score digests, and their two greedy
replies have identical digests, old against new. This is a regression
control against main over a passage of about 1K tokens, not the release's
independent-truth gate, and does not exercise 2K/8K expert launches.

## G6c (MMQ loop pipeline)

The parked MMQ loop-pipeline patch (`llmp-wt/g6c`, its 0018 v6, never built
or timed) does not apply to the b12318 series, textually or by three-way
merge: it was written against v0.6.0's `mul_mat_q_process_tile` (no
`x_gate`, fusion or `j_sup` arguments), against patch 0004's compact launch
(which it excluded, and which no longer exists) and against
`mmq_get_nbytes_shared(config, cc)`, whose callers now include upstream's
tile choice and llmpalooza's planner. It is therefore not carried; porting
it is a rewrite of its process-tile loop onto upstream's current one,
followed by G6c's own product A/B, its model runs and the identity dumps,
on the release base. Its earlier measurements (v4/v5 on v0.6.0, in the
G6c handback) do not transfer.

## Left open

DeepSeek's and Gemma26 C1's small prefill costs (above), G6c's port onto
upstream's process-tile loop, upstream's fused NVFP4 gate/up (5ce06fc71,
not used by llmpalooza's lowering) against separate products for Qwen3.8
NVFP4, and D3c.
