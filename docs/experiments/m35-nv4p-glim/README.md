<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NV4P-GLIM: Muse Glimmer 30B NVFP4 on ModelOpt FP8 W8A8

Plan item NV4P-GLIM ([plan.md](../../plan.md)); the change is NV4P's
([report](../m35-nv4p/README.md), D-130 amendment, owner 2026-11-20): a ModelOpt per-tensor FP8
module with its static `input_scale` declares W8A8 at import (`fp8_inputs`). Muse Glimmer 30B
NVFP4 (`nvidia/Muse-Glimmer-30B-NVFP4@47818374`, artifact `8d9bd2ca...`) is ModelOpt
`MIXED_PRECISION` with per-tensor FP8 layers and predates it (W8A16). Pre-registration, written
2026-11-20 before the new import is scored or timed; [prereg.json](prereg.json) holds the same
bounds. Nothing here changes code: both arms run the one main build (`007deacb`) on the old and
the new import.

## What is compared

- **Old** artifact: the one in the shared store (`8d9bd2ca...`, W8A16 FP8 layers).
- **New** artifact: `llmp import` of the same checkpoint with this tree (same stable ID by D-138,
  new content digest), kept in a temporary store while the A/B needs both, then replacing the old
  in the shared store on a pass (one copy per model/quant per machine).

## Quality (rule 11: independent truth, vLLM)

Same harness, prompts, reference dumps and bounds as F3's NVFP4 gate
([README section 9](../m35-muse-glimmer-30b/README.md), `gate2.sh native` / `compare`):

- prompts `m35-f3/qg/prompts-short.json` (1,023 targets), vLLM v0.33.0 dumps at
  `max-num-batched-tokens` 256, 512 and 1,024 (`reference-short-nvfp4-b*.jsonl`, bf16 K/V, made
  before any native NVFP4 run, reused unchanged), native: prefill chunk 512, F16 K/V, 1 slot;
- bounds [bounds-short-nvfp4.json](../m35-muse-glimmer-30b/bounds-short-nvfp4.json) (SHA-256
  `7c60c0bc...`, from vLLM's own spread, never rewritten): hard mismatches <= 1, mean
  |dNLL| <= 0.070, |PPL change| <= 1.0%, against all three dumps.
- The depth set was never gated for this checkpoint (F3 gated the short phase only) and no
  vLLM depth spread exists, so none is invented here; recorded as open.
- Control (not a gate): the old artifact scored the same way on the same build (the harness
  refuses a llmpalooza dump as a reference, so new-against-old is not computed).
- Disclosure inherited from F3: the bound file's floor of 1 hard mismatch sits above vLLM's own
  spread of 0 (the prose rule's value); the file governs, as F3's orchestrator ruled. A bound the
  new artifact meets only on that floor is stated as such.

Decision tree:

| Outcome | Action |
| --- | --- |
| all three comparisons within the bounds | proceed to speed |
| any bound exceeded | no BF16 truth exists for Muse (no BF16 checkpoint archived), so no truth re-gate is available: keep the old artifact in the shared store, delete the new one, record the numbers, leave NV4P-GLIM open with the per-alias opt-out (`fp8_activation_encoding = "bf16"`) as the route, never loosen a bound |
| the old artifact itself exceeds a bound on this build | the gate is not comparable; report both and stop |

## Speed (spark, `--gpu`, 3 rounds alternated new/old, page cache dropped per arm)

Harness: F3's `gate.sh speed|batch` (F1's `job.sh` and `bench.py`), see [speed.sh](speed.sh):
8K prefill (`--repeats 3`, median of repeats 2-3 a round, 1 slot, context 40,960) and C1/C2/C4
(12 slots, context 4,096, 1,024-ID prompts), plus decode after the 8K prompt as recorded by
bench.py. Both arms: the same runtime binary, so only the artifact differs.

Bounds (judgement, from NV4P's measured effect on Qwen3.8-27B NVFP4 and its run-to-run ranges):

- 8K prefill: new >= 1.05x old with disjoint ranges expected (the FP8 projections ran the decode
  tiles at 1,024-row chunks). Not a gate for landing beyond "not slower" (below), but the
  change is a speed feature: a result under 1.05x with overlapping ranges means the declaration
  does not win here and the artifact is not replaced (the old stays), recorded.
- C1/C2/C4 (and 8K decode): no cell slower than old: each new median >= old's minimum less old's
  range (max - min over the rounds); a median below that fails.

| Outcome | Action |
| --- | --- |
| quality pass, prefill >= 1.05x disjoint, decode cells within range | replace the old import, update docs, tick plan |
| quality pass, a decode cell slower than old beyond range | do not replace; hand back with the cell |
| prefill < 1.05x or overlapping | do not replace; record |

## After a pass

model-support.md, plan.md, the D-130 amendment text and CHANGELOG; check `approvals.cc` and
`tests/unit` data for the artifact ID or content digest (D-138: IDs are stable, the content digest
is the version); the Glimmer `models` tests on the new artifact (`--gpu-functional`).

## Results (2026-11-20; main 007deacb refbuild `b7a941b2de7817de` for every arm; [results.json](results.json))

Artifacts: stable ID `8d9bd2ca516b2241053a453feee1861aa300fee64f96b84189717cd92545cb42` (D-138) in
both arms; content digests old `7eabae54...` (the shared store on `spark`, imported 2026-11-17),
new `0aef97d1...` (`llmp import` of the staged checkpoint with the same build, 2026-11-20). The shared
store's copy on `spark-b` is older still (`2eae57bb...`); the A/B on `spark-b` used a copy of
`spark`'s old import so both Sparks compare the same bytes.

### Quality: passes (job `glim-qual`, spark, `--gpu-functional`)

Bounds file `7c60c0bc...` (hash printed first in the job's log): hard <= 1, mean |dNLL| <= 0.070,
|PPL| <= 1.0%; 1,023 targets against vLLM at `max-num-batched-tokens` 256 / 512 / 1,024.

| Arm | vLLM geometry | PPL change | mean abs dNLL | hard | near-tie | top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| old (W8A16) | 256 / 512 / 1,024 | +0.126 / -0.221 / +0.155% | 0.0525 / 0.0498 / 0.0531 | 0 / 0 / 0 | 37 / 49 / 38 | 0.964 / 0.952 / 0.963 |
| **new (W8A8)** | 256 / 512 / 1,024 | +0.077 / -0.270 / +0.106% | 0.0594 / 0.0631 / 0.0638 | 0 / 0 / 0 | 34 / 45 / 38 | 0.967 / 0.956 / 0.963 |

All six comparisons are inside the bounds, and the new artifact's hard mismatches are 0 (F3's
older artifact scored 1; vLLM's own worst pair 0). The mean is 0.059-0.064: inside the file's 0.070
and above vLLM's own worst pair (0.0554, the file's bound being 1.25x of it); PPL change and top-1
are as good as old's. The depth set remains ungated for this checkpoint (open since F3).

### Speed: prefill 1.30x, one decode cell (C2) 0.4% below its pre-registered bound on both Sparks

3 rounds alternated, `--gpu`, cache dropped per arm (min-median-max):

| Cell | spark old | spark new | new/old | spark-b old | spark-b new | new/old | spark-b new, opt-out |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 420.7-425.0-425.5 | 550.1-550.9-551.2 | **1.296** (disjoint) | 426.1-428.1-428.5 | 550.4-555.5-556.7 | **1.298** (disjoint) | 427.9 (1.000) |
| 8K decode tok/s | 11.16-11.18-11.20 | 11.15-11.15-11.16 | 0.997 | 11.13-11.13-11.14 | 10.92-11.12-11.17 | 0.999 | 11.13 |
| C1 | 11.25-11.28-11.29 | 11.23-11.25-11.28 | 0.997 | 11.24-11.25-11.29 | 11.24-11.24-11.25 | 0.999 | 11.25 |
| C2 | 22.27-22.29-22.30 | 22.17-22.21-22.28 | **0.996** | 22.22-22.25-22.25 | 22.13-22.16-22.19 | **0.996** | 22.23 (0.999) |
| C4 | 40.36-40.40-40.45 | 40.11-40.18-40.29 | 0.995 | 40.16-40.17-40.20 | 40.22-40.24-40.26 | 1.002 | 40.33 (1.004) |

Against the pre-registered rule (new median >= old minimum less old range): prefill met by a wide
margin (1.30x vs 1.05x); C1 and 8K decode met; **C2 misses on both Sparks** (spark 22.21 against
22.24, spark-b 22.16 against 22.19), and C4 misses on spark (40.18 against 40.27) but not on
spark-b. The `spark-b` opt-out arm (the new import with `fp8_activation_encoding = "bf16"`, W8A16 on
the new bytes) matches old on every cell (prefill 1.000, C2 0.999), so the C2 deficit follows the
W8A8 declaration, not the new import's bytes. The ranges are about 0.1-0.3% wide and the misses
0.1-0.2% beyond them: a small, repeatable cost at 2-4 decode rows.

### Outcome

By the decision tree (a decode cell slower than old beyond range: do not replace; no bound is
loosened) the old artifact stays in the shared store on both Sparks and the temporary new import is
deleted; NV4P-GLIM stays open with the cause to find (what the declared FP8 inputs change at 2-4
decode rows for this checkpoint: the planner's product choice or the input quantization at small
rows; NV4P's 27B C2/C4 sat within main's range) and a re-run after a fix. Reproduce: stage
`nvidia/Muse-Glimmer-30B-NVFP4@47818374` (about 20 GB), `llmp import` it into a temporary store,
[quality.sh](quality.sh) (`native`, `compare`) and [speed.sh](speed.sh).

Checks: quality `glim-qual` (spark, functional, 40G); speed `glim-speed` (spark), `glim-speed-b`
(spark-b); `MuseGlimmerGgufModelsTest.*` and `MuseGlimmerHfModelsTest.*` (the Glimmer `models`
tests, importer tests on the archived checkpoints; the tree's source is main's) pass 2/2, 0 skipped
(`glim-models`, spark). No serving test reads the NVFP4 artifact, and neither `approvals.cc` nor
`tests/unit/data` pins its ID or digest (the NVFP4 is not approved; `v1-ids.json` lists only the
Q4_K_M), so nothing there changes.

## Addendum 1 (2026-11-20): the cause, the fix, and the re-gate ([prereg-addendum.json](prereg-addendum.json))

**Cause: not the W8A8 product.** Decode rows (1-4 at C1-C4) never reach the FP8 GEMM (`kFp8GemmMinRows`
32): an nsys kernel trace of one C2 cell per arm (`--cuda-graph-trace=node`, spark, `--gpu`, jobs
`glim2-nsys3`/`glim2-nsys4`, refbuild `b7a941b2`) shows the same `VectorKernel<Fp8ScaledSplit>` W8A16
products, launch for launch, in old, new and new-opt-out. What differs is 209 extra
`cpy_scalar_contiguous<bf16,float>` launches a decode step (1,758 kernels against 1,549) in **both**
new arms: the old artifact (sealed 2026-11-17 from an older import) stores Muse's 209 norm scales
(four sandwich norms a layer and the final norm) as F32, the fresh import as the checkpoint's BF16,
and `NormScale` (`src/components/defs.h`) converts each one every step. The earlier opt-out arm's
match to old (spark-b, three runs) was within noise; the kernel lists settle it (RE-086). The per-call
`FillScaleGrid` is prefill-only (720 launches, 1.5 ms against 339 ms of FP8 GEMM in a C2 run) and is
left as is.

**Fix (generic, by role and encoding):** `WeightRole::f32_read` marks every norm-scale-like role the
decoder components read as F32 only through `NormScale`/`F32Parameters` (attention, ffn, blocks, moe,
gdn, mla, mqa, qsa, kda, mamba2, hc, per_layer, ple, inject; a subagent inventory and the review traced
every consumer), and `WidenUndeclaredParameters` (`src/import/parameter_folds.cc`) widens a whole plain
BF16/F16 copy of such a parameter exactly to F32 at import (at most 1 MiB as F32), so no step converts
it. A tensor the import reshapes, permutes or folds (HF conv taps, GDN's tiled heads, `norm.plus_one`)
still converts per step, and an import that applies no folds (EXL3 without part rules; GGUF, whose
norms are already F32) is unchanged. Existing artifacts keep loading (the roles still accept BF16). It
takes effect on re-import: Qwen3.8-27B NVFP4's served artifact is not re-imported here, so its plans are
unchanged (its re-import gains the same widening and is its own gated item).

**Operator screen:** the fixed import's decode step has 0 norm converts and the same 1,549 kernels as
old (`glim2-speed` step 1, nsys, spark).

**Fixed artifact:** stable ID `8d9bd2ca516b2241053a453feee1861aa300fee64f96b84189717cd92545cb42`
(D-138), content digest `29bbaa7c0583b85630c3b3f3f30b5bc0b33fd7f3333659820091af2fc3f0cf6f`; it differs
from old only in the FP8 layers' `fp8_inputs` (every other tensor's format equal, `index.json` diff).

**Quality** (`glim2-qual`, spark, functional; bounds file `7c60c0bc...`): identical to the first new
import, as the widening is exact: b256 / b512 / b1024 PPL +0.077 / -0.270 / +0.106%, mean |dNLL|
0.0594 / 0.0631 / 0.0638 (bound 0.070), hard 0 / 0 / 0, near-tie 34 / 45 / 38; all pass.

**Speed** (3 rounds alternated fixed/old, `--gpu`, cache dropped per arm; both arms this tree's
spark-native runtime on each Spark; min-median-max; `glim2-speed` spark, `glim2-speed-b` spark-b):

| Cell | spark old | spark fixed | fixed/old | bound (old min - range) | spark-b old | spark-b fixed | fixed/old | bound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 420.8-421.2-421.6 | 544.4-549.3-550.5 | **1.304** (disjoint) | >= 1.05x | 423.7-423.9-424.8 | 546.0-549.3-549.7 | **1.296** (disjoint) | >= 1.05x |
| 8K decode tok/s | 11.15-11.19-11.20 | 11.17-11.19-11.24 | 1.000 | 11.10 | 11.21-11.21-11.21 | 11.20-11.24-11.31 | 1.003 | 11.21 |
| C1 | 11.27-11.27-11.29 | 11.27-11.28-11.34 | 1.001 | 11.25 | 11.35-11.38-11.48 | 11.36-11.39-11.39 | 1.001 | 11.22 |
| C2 | 22.27-22.27-22.32 | 22.28-22.33-22.39 | 1.003 | 22.22 | 22.36-22.54-22.69 | 22.43-22.47-22.47 | 0.997 | 22.03 |
| C4 | 39.16-40.29-40.58 | 40.30-40.33-40.37 | 1.001 | 37.74 | 40.21-40.55-40.64 | 40.48-40.67-40.68 | 1.003 | 39.78 |

Every cell passes on both Sparks; C2's medians are 1.003x and 0.997x with overlapping ranges (spark-b's
old arm spread 22.36-22.69). **Outcome:** by the addendum's tree the fixed import replaced the old one
in the shared store on both Sparks (`spark` held content `7eabae54...`, `spark-b` the older
`2eae57bb...`; one copy each now, content `29bbaa7c...`), and NV4P-GLIM is done.

Checks (final tree): targeted Import/Components/Fp8/SelectedProduct/Planner tests 797/797 (`glim2-t8`,
spark); shared `-LE 'models|timing'` set 5,132/5,134 on spark (`glim2-shared`) and spark-b
(`glim2-shared-b2`, a tree before the review's test fixes), the two failures being stale widening
expectations (gpt-oss's BF16 norm and router bias, Gemma 4's MLX norms) fixed and re-run in
`glim2-t8`; one `Skipped` (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, a core-profile
test skipped on the default profile) and three disabled timing tests; Glimmer `models` tests 5/5
(`glim2-models`, spark). Reproduce: [prereg-addendum.json](prereg-addendum.json), then quality.sh and
speed.sh as above with this tree's `llmp import`.
