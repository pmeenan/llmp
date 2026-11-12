<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Muse Glimmer 30B: the Q-gate (M3.5 slice F3, 2026-11-05)

Muse Glimmer 30B (Meta; a dense decoder of 52 layers in the `sssg` schedule:
39 sliding-window layers with RoPE and 13 global layers without positions,
32 query heads over 2 KV heads at head size 128, a separate attention output
gate, sandwich norms, a logit softcap of 20; 202,048-token vocabulary; trained
context 131,072) served on the shared components from Meta's Q4_K_M GGUF
against llama.cpp on the same Spark, following slices
[F1](../m35-qwen38-27b/README.md), [F2](../m35-ornith-35b/README.md) and
[F4](../m35-gpt-oss-120b/README.md). Rule 11's other quants (the ModelOpt
NVFP4 and the ExLlamaV3 4.0 bpw checkpoints) are in section 9.

Everything ran on `spark-b` (`spark-56f5`, GB10, driver 580.178.04), every
model run a `spark-job --gpu` job, from the worktree `m35/f3` on main
`873f6f11` (J1) plus this slice's uncommitted changes. The slice was built in
several sittings and main moved four times; **only the jobs named `f3o-*` (and
`f3n-cpu`) ran on the final tree**, with `llmp-runtime`
`b323f129fa706d2dbd04908d630c3583f876f9ecd6038290996ab9518a35fc77`, and only
they are cited as evidence (logs: `~/.local/share/llmp/jobs/<name>/log` on
`spark-b`). Earlier jobs (`f3-*`, `f3b-*`, `f3c-*`, `f3d-*`, `f3g-*` … `f3m-*`)
are history; where one is quoted the text says so. Two results were not re-run
on the final binary: the heavy-path image gate (section 10, main `97f320fa`
against the tree of that sitting) and the ten-comparison Q-gate's *reference*
side (llama.cpp's dumps and servers, which do not depend on this tree).

**Verdicts (each against its pre-registered rule):**

| Done-when item | Result |
| --- | --- |
| Teacher-forced full-vocabulary scores within the pre-registered bounds, short and depth, against every reference geometry | **Met**: 10 of 10 comparisons pass (section 3) |
| Prefill and decode within 10% of llama.cpp at 8K / 32K | **Met**, at Muse's default chunk of 1,024: 8K prefill +10.1%, decode +2.7%; 32K prefill +9.1%, decode +3.6% (medians of five; section 4) |
| C1–C12 aggregate decode within 10% of llama-server | **Met, C12 thin**: medians of five C1 +1.6%, C2 +0.4%, C4 −1.2%, C8 −1.1%, C12 **−8.4%** (runs 88.8–97.8 against llama.cpp's 96.9–101.4; the rule is 10% and the spread about 8%). The first round's C12 was −13.8% (failed); the owner-root head-group tile (section 1) closed most of it (section 5) |
| Greedy rule at C1–C12 | **Met**: 0 breaks in all five runs, largest parting margin 0.239 nats against 0.5 (section 5) |
| No cross-request contamination | **Met**: identical orders, same-prompt ×4 and teacher-forced solo against batched at 0.0 (section 5) |
| Swap rows exact | **Met**: 12 of 12 rows exact (state hash and 16-token continuation, token and logit), the slowest 1.48 s (section 6) |
| Long context to the model's limit | **Met**: 131,000 + 16 tokens in 150.5 s; llama.cpp 162.8 s; the same 16 tokens (section 6) |
| Chat template hash equal to transformers' | **Met** for both templates (the checkpoint's `114f55eb…` and the GGUF's `cfc67e5f…`), 21 of 21 cases each; the two templates differ from each other on 2 of 21 (section 7) |
| Tokenizer | **Met with one recorded input difference**: the 12,000-character corpus prefix equals llama.cpp's; transformers differs on the one non-NFC fixture (section 7) |
| Memory within about 1.1× in shared mode | **Met at Muse's default chunk of 1,024**: 19.50 GB against llama.cpp's 17.79 GB (1.096×); at the benchmark's old chunk of 4,096 it is 20.91 GB (1.175×) (section 5b) |
| Rule 11, NVFP4 | Short gate against vLLM **passes the hashed bounds file** (1 hard mismatch in each of 3 geometries, limit 1) with the disclosure of section 9 (the prose rule gives 0; native sits on the floor, outside vLLM's own spread); C1 8K: decode −5.4% (met), prefill **−65.7% (failed)** (section 9) |
| Rule 11, EXL3 | Short gate against ExLlamaV3 **met** (0 hard, mean |ΔNLL| 0.0067); C1 8K prefill **−76.7% and decode −20.1% (both failed)** (section 9) |
| Heavy-path confirmation of the shared attention change | **Accepted by the orchestrator on bit-identical arms plus timing**: Qwen-Image's output is bit-identical between main and this tree and `generation_s` is −0.12% over two blocks; the gate's tool marks the runs invalid against its own stale default pixel pin and INCOMPLETE at two blocks (section 10). `GgmlExtOps` 163 of 163 and `ImageGeneration` pass on the final tree |

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `meta-models/Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a`, `Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`, 16,756,683,904 bytes, SHA-256 `4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e` |
| Other quants (rule 11) | `nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6` (ModelOpt MIXED_PRECISION: per-layer FP8 and W4A16 NVFP4 projections); `turboderp/Muse-Glimmer-30B-exl3@cbe266d6c3be4476bf7f47ae7cf8402d990a2bdc` (4.0 bpw) |
| Reference | llama.cpp v0.6.0 `d81235049384534c167caea52b85a694f6103d14` (`llmp-llamacpp-reference:20261103`, scores) and `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…` (servers); vLLM v0.33.0 (`llmp-vllm-reference:20261103`); ExLlamaV3 1.6.6 (`llmp-exl3-reference:20261103`) |
| Corpus and IDs | `m3-reference-corpus.txt` (`55381941…`), the GGUF tokenizer's IDs; `prompts-short.json` `b411a7e2…` (1,024 IDs), `prompts-depth.json` `d72906a7…` (9,216 IDs), `ids2/ids.i32` `068a26c5…` |
| Artifacts | Q4_K_M `322a1546bc814479d2bc870773964c2b773c0154f27ce1c6cbac152be8bc94c5` (pinned in `approvals.cc` as `muse-glimmer-30b-q4_k_m`: context 131,072, 12 slots; re-imported on the final tree as `f3g-import` and unchanged: the chunk policy is not part of the spec); NVFP4 `2eae57bb17bb3b4b9c4fb5936f31be09b959854058fea9a844ad102a555c905b`; EXL3 `8188cca2e87a972f6aa03e4bfad6c3194df748cb6a5f6ea73e411c6f8870e4fc` (the last two not approved) |
| Bounds | `bounds-short.json` `d1fa1759…`, `bounds-depth.json` `9acedc16…`, `bounds-short-nvfp4.json` `7c60c0bc…`; `f3o-final`, `f3o-nv-gate` and `f3o-ex-gate` print them first |

## 1. What changed

**The model (shared components, no per-family code).**

- *Embedding norm.* Muse RMS-norms each embedding row without a weight
  (llama.cpp's `embd_norm`): the `embedding.token` component's `norm_eps`
  parameter (`src/components/blocks.cc`, emit and reference).
- *Sandwich post-norm epsilon.* The attention and FFN post-norms use 1e-8 while
  the block norms use 1e-5: a `post_eps` parameter on `attention.dense` and
  `ffn.glu` falling back to `eps` (`src/components/attention.cc`,
  `src/components/ffn.cc`).
- *Query scale.* The transformers form states `qk_scale_factor` (3.87) and
  norms queries and keys without weights; the scale folds into the score scale
  `qk_scale_factor / sqrt(head_dim)` through a new mapping transform
  `Transform::kQuotientRoot` (`src/spec/mapping.{h,cc}`).
- *Mapping.* `MuseGlimmerMapping` carries the GGUF dialect and, new in this
  slice, the transformers dialect shared by the safetensors and EXL3
  containers (no MLX conversion of Muse is archived and its norm convention is
  unverified, so MLX is not a container of this mapping) under the config's own architecture name `muse_glimmer`
  (`src/spec/mappings/frontier.cc`): nested `text_config`, the vision tower,
  adapter and projector excluded as a text-only import, the static FP8
  `input_scale` tensors ignored (W8A16, as F2), the block norms stored as `w`
  and applied as `1 + w` by the components' `norm_zero_centered` flag, the
  final norm applied as stored. Verified against the checkpoints themselves:
  the GGUF's block norms equal the transformers' `1 + w` element for element
  and its `output_norm` equals the transformers' `norm.weight` (max
  difference 0.0 in both). Since slice fill1 (2026-11-12, review S4 closed) the
  dialect reads the config's `layer_types` as each layer's type (explicit layer
  rules: `layer_type_key` `layer_types` with the GGUF's sliding/full codes) and
  holds `layer_rope_theta` to it (0 exactly on the global NoPE layers, the
  rotary base on the others), so a variant with another schedule imports with
  its own; an unknown label, lists that contradict each other, or a config
  stating neither (vLLM's default counts the pattern back from the last layer,
  not forward from the first) are refused. `MuseGlimmerHfModelsTest` asserts
  both archived configs' schedules (39 sliding, 13 full, 13 zero thetas, the
  window and rope dimensions per layer) and each of those cases. Before fill1 the dialect left both lists auxiliary and built the
  mapping's `sssg` whatever the config said. The NVFP4 and EXL3 artifact IDs
  this report records predate fill1 and change on re-import (their metadata
  classification changed); they were not re-imported.
  `Transform::kQuotientRoot` is refused on a keyed rule.
- *Importer.* A stage's `norm.plus_one` fold covers all of the norm roles that
  could derive it or none (it clears every governing flag at once, and the
  publication check requires the receipt to equal the roles' tensors). Muse
  has zero-centred block norms and a final norm that is not, so the fold is
  not applied there: `FoldDerivedParameters` leaves a fold unapplied when a
  role that could derive it has its flag off (`src/import/parameter_folds.cc`).
  The block norms are applied as `1 + w` in F32 at run time. Before this the
  NVFP4 and EXL3 imports refused with "publication preprocessing does not cover
  its component tensor roles".

**Shared attention (heavy path).** Muse's global layers decode 32 query heads
over 2 KV heads (a ratio of 16) at head size 128. llama.cpp's tensor-core
kernel takes eight query heads of a KV head a tile and reads each K/V cell
once for the eight; ours read it eight times over.

- Grouped D128 instances `(128, 128, {1, 2, 4, 8}, 8)` of the MMA flash
  attention for the common path (`src/kernels/ggml/fattn_mma_d128.cu`,
  `fattn_mma_common.cu`, `fattn_mma.{cu,h}`: `PlanFlashAttnMmaCommon` groups at
  D128 at every row count whenever the ratio is a multiple of 8).
- `PrefersVectorDecode128` (`src/kernels/ggml/capabilities.cc`): upstream's
  choice of the vector kernel for one query row over 256-padded cells at head
  size 128 on an Ada-or-later device (`arch >= 89`; earlier devices take the
  tensor-core kernel, as upstream), unless the ratio is above 4 and the cells
  reach 8,192; every other shape takes the tensor-core kernel. At D128 the
  vector kernel is offered only where upstream gives it a product, or at a ratio
  of 1 (Qwen-Image's MHA). Upstream's sparse-decode branch is not modelled, and
  our grouped tile forms at ratios that are multiples of 8 where upstream's
  `ncols2` reaches ratios above 4, 2 and 1: the group-one tile covers the rest
  (conservative, not upstream's grouping).
  `GgmlLowerTest.D128AttentionChoosesTheVectorOrTheGroupedKernelAsUpstreamDoes`
  pins the selection (decode, long cells, several rows, ratio 1 and 4).
- Owner roots (twelve owners decoding): `OwnerGrouped` / `plan.group` in
  `fattn_owner_common.{cu,h}` build the same eight-head tile for D128 and one
  row an owner. This tile also replaces upstream's choice at the sliding layers
  (owners x one row under 8,192 cells), where the common path would take the
  vector kernel; upstream has no owner-roots path, so the C12 numbers are the
  justification. A first-round trace attributed C12's deficit to
  `flash_attn_owner_f16<128>` (20.7 ms a step against llama.cpp's 4.4 ms, plus
  about 6 ms of MMQ; jobs `f3-nsys12-*`, history); this change is what closes
  it (section 5).

**EXL3 GEMV selection (found by the rule-11 EXL3 serve).** The generic EXL3
source offered its GEMV for any shape its broad predicate accepted, but
upstream's `exl3_gemv_cfg` keeps the GEMM kernel for some shapes (Muse's down
projection, k 19,968, n 6,656), so lowering found no plan and the runtime
refused to start ("the frozen O profile does not select this GEMV"). The generic
source now offers the GEMV exactly where `GemvPlanAt` plans one with the
device's real co-resident block counts (the same function `Lower` uses;
`src/kernels/exl3/selected_source.cc`, `AcceptsGemvAtDeviceOccupancy`): on the
GB10 `n / 32` within the 96 narrow blocks is config 0 at any `k`, so Muse's k and
v projections (k 6,656, n 256) and F1's Qwen3.8-27B EXL3 K/V (k 5,120, n 1,024)
stay on the GEMV, and only shapes upstream sends to the GEMM do not. (A first
version read the count as 0 and removed those shapes; the review caught it.) The
pinned O/G profiles are untouched. `Exl3SelectedTest.GenericGemvIsOfferedWhereTheDeviceCountsGiveItAPlan`
queries the generic registry with GB10-like counts.

**Prefill chunk 1,024 (orchestrator decision).** Muse's mapping policy rule names
`prefill_chunk = 1024` (`kMusePolicies`, `frontier.cc`); `ResolveSettings`
(`src/runtime/model_settings.cc`) takes a policy rule's chunk where no setting
overrides it for any approved architecture that has a mapping, not only for
Gemma 4's bounded recipes. The F1 harness's `native.py` writes no
`prefill_chunk` line for `--chunk 0` and `env.sh` exports `F1_CHUNK=0`, so
the speed, concurrency, memory, swap and 131K runs below serve with the model's
own default (`runtime.log`: "prefill chunks of 1024 rows"); the Q-gate keeps its
explicit 512.

**Approval, data and tests.** `approvals.cc` row `muse-glimmer-30b-q4_k_m`;
`v1-ids.json` / `v1_frozen.h`; 21 chat fixtures each for the checkpoint's and
the GGUF's template (section 7).

## 2. Import

`llmp import` of the three checkpoints on `spark-b`: the Q4_K_M GGUF
(artifact `322a1546…`; 731 tensors), the NVFP4 checkpoint (`f3b-imp-nvfp4c`,
`2eae57bb…`; 9,952 weight extents, 20.83 GB) and the EXL3 checkpoint
(`f3b-imp-exl3c`, `8188cca2…`). The Q4_K_M artifact is also in the standing store
(`~/.local/share/llmp/artifacts`). `MuseGlimmerGgufModelsTest` and the new
`MuseGlimmerHfModelsTest` (both checkpoints normalize, validate, hold the `sssg`
schedule, `post_eps`, `norm_zero_centered` on the block norms and not on the
final norm, and carry no stage fold) pass with `ApprovalsModels` (job
`f3o-models`, 4 of 4 with `ComponentsQwen38Models.EveryInstalledImportMakesItsSpec`,
read with no skip).

## 3. Correctness: teacher-forced full-vocabulary scores

R0's tooling through F1's [qgate.sh](../m35-qwen38-27b/qgate.sh) and
[gate.sh](gate.sh). Both engines score the same IDs (the GGUF tokenizer's),
every position, one sequence, F16 K/V; llama.cpp at 512-row batches with flash
attention on, native at 512-row prefill chunks; float64 log-softmax. Short:
1,024 IDs (1,023 targets); depth: 9,216 IDs (9,215 targets).

**Bounds from the reference's self-variance, before any native run**
([prereg.json](prereg.json)): llama.cpp scored each phase at five geometries
(8-, 64-, 512- and 2,048-row batches with flash attention on; 512 with it
off), and all 20 ordered pairs gave: short worst hard mismatches 3, mean
|ΔNLL| 0.0554, |PPL change| 0.298%; depth 6, 0.0584, 0.201%. The rule
(max(1, 3 × hard), mean + 25%, max(2%, 2 × PPL)) gave
[bounds-short.json](bounds-short.json) (hard ≤ 9, mean ≤ 0.070, PPL ≤ 2.0%)
and [bounds-depth.json](bounds-depth.json) (hard ≤ 18, mean ≤ 0.074, PPL ≤
2.0%).

**Governing run (`f3o-final`, runtime `b323f129…`).** The job's first step printed the bounds'
hashes (`d1fa1759…`, `9acedc16…`) and the runtime's; fresh native dumps were
compared with each of the five reference geometries (a comparison passes only
if all five do):

| Phase | Reference geometry | PPL change | Mean \|ΔNLL\| | Hard | Near ties | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Short | 512 | +0.193% | 0.0528 | 0 | 28 | pass |
| Short | 8 | +0.119% | 0.0450 | 0 | 25 | pass |
| Short | 64 | −0.039% | 0.0509 | 0 | 26 | pass |
| Short | 2,048 | −0.105% | 0.0528 | 0 | 27 | pass |
| Short | FA off | +0.086% | 0.0516 | 1 | 27 | pass |
| Depth | 512 | −0.034% | 0.0563 | 0 | 242 | pass |
| Depth | 8 | +0.132% | 0.0499 | 1 | 226 | pass |
| Depth | 64 | −0.069% | 0.0567 | 3 | 270 | pass |
| Depth | 2,048 | −0.049% | 0.0567 | 1 | 247 | pass |
| Depth | FA off | +0.026% | 0.0554 | 6 | 243 | pass |

Ten of ten pass. The numbers equal digit for digit those of the first round's
binary (`18dc69f8…`, before the owner-root tile) because the scores run at
512-row prefill chunks, which that change does not touch.

## 4. Speed

`gate.sh speed` (F1's `job.sh` / `bench.py`): one slot, context 40,960, F16
K/V, exact-ID non-streamed requests; a 1-token request is the prefill, a
128-token request the decode; five repeats, each a different window of the IDs,
medians; Muse's own default prefill chunk (1,024 rows). llama.cpp's numbers are
its server runs on this Spark earlier the same day (jobs `f3-speed-llama-*`;
that engine does not depend on this tree).

| Depth | Metric | llmpalooza (`f3o-speed8k`, `f3o-speed32k`) | llama.cpp | Native vs llama.cpp |
| ---: | --- | ---: | ---: | ---: |
| 8,192 | prefill tok/s | 1,045.6 | 949.8 | **+10.1%** |
| 8,192 | decode tok/s | 12.77 | 12.43 | +2.7% |
| 32,768 | prefill tok/s | 1,012.3 | 927.8 | **+9.1%** |
| 32,768 | decode tok/s | 12.43 | 12.00 | +3.6% |

(The first repeat of each native run is a warm-up outlier the medians absorb:
889.5 / 14.71 at 8K.) At the F1 harness's explicit chunk of 4,096 the same
build gave 8K prefill −2.1% and 32K −2.8% (`f3d-*`, history), which is why the
default is 1,024.

## 5. Concurrency: C1–C12 and memory

[gate.sh](gate.sh) `batch` (jobs `f3o-batch-1` … `-5`, runtime `b323f129…`;
llama.cpp: jobs `f3-batch-llama-1` … `-5`): twelve distinct 1,024-ID prompts,
each alone with its top-2 log probabilities, then released together in cells
of 1, 2, 4, 8 and 12 with 128 tokens each, greedy. Medians of five runs of
each engine, aggregate decode tok/s:

| Cell | llmpalooza runs | Median | llama.cpp median (runs) | Native vs reference |
| ---: | --- | ---: | ---: | ---: |
| C1 | 12.9 / 12.9 / 12.9 / 12.7 / 12.9 | 12.90 | 12.70 (12.8, 12.3, 12.7, 12.7, 12.7) | +1.6% |
| C2 | 24.5 / 23.8 / 24.1 / 24.7 / 24.4 | 24.41 | 24.32 | +0.4% |
| C4 | 47.0 / 46.8 / 46.7 / 46.3 / 47.3 | 46.81 | 47.38 | −1.2% |
| C8 | 80.3 / 80.6 / 75.2 / 80.2 / 78.2 | 80.16 | 81.08 | −1.1% |
| C12 | 88.8 / 90.2 / 97.8 / 92.2 / 96.7 | 92.17 | 100.65 (96.9, 100.4, 100.7, 100.7, 101.4) | **−8.4%** |

The pre-registered rule (more than 10% slower fails, read against the
run-to-run spread, about 8% in F4) is met in every cell; C12 is close to the
line and its runs span 88.8 to 97.8. The first round's C12 (before the
owner-root tile) was −13.8% and failed; two intermediate five-run rounds on the
same code gave −6.0% and −6.2% (`f3d-batch-*`, `f3m-batch-*`, history), so −8.4%
is the least favourable of three medians of one code path, and I report it.

**Greedy rule.** Every request of every cell of every run equals its solo run
or parts at a step whose solo top-1 minus top-2 margin is below 0.5 nats:
rule breaks 0 in all five runs, the largest parting margin 0.239 nats
(`greedy_rule.py`). **Contamination** (`f3o-contam`, 4 slots): four distinct
prompts released together and in a permuted slot order give identical tokens, one
prompt four times gives four identical rows, and each prompt teacher-forced
alone and in a batch of four scores bit-identically (mean and max |ΔNLL|
0.0).

### 5b. Memory (shared mode)

`memory.sh` (job `f3o-mem`; peak node `MemAvailable` drop sampled every 100 ms
from before the engine starts, one 32K repeat, the speed run's settings, Muse's
default chunk): llama.cpp 17.791 GB; llmpalooza in shared-machine mode 19.498 GB
(**1.096×**, met); in the default dedicated mode 37.013 GB (a dedicated pool,
D-124). At the old harness chunk of 4,096 (`f3o-mem-4096`, shared) the peak is
20.907 GB (1.175×) and 32K prefill 867 tok/s against 949 at 1,024. The
reference's own figure moves by 0.6 GB between sittings (18.37 GB in the
earlier `f3d-mem`), so the ratio is about 1.10 to 1.13 by the other sittings'
references: the criterion is met at the edge, not with room.

What native holds beyond llama.cpp (shared run's `runtime.log`): the weights are
the same 16.74 GB; the workspace is **0.42 GiB of activations plus 0.03 GiB of
pool at 1,024 rows** (1.72 GiB and 0.11 GiB at 4,096), plus 9 plans (about 64 MiB)
and 8 captured graphs (about 179 MiB). The activations scale with the chunk;
that is the whole difference between the two rows above.

## 6. Swap and long context

**Swap** (`f3o-swap`, `swap.sh` over `llmp-runtime swap-table`, Muse Glimmer
and M3's Gemma 3 4B QAT, A→B→A both ways, first use and prepared, with 8K and 0
tokens of A's context): 12 of 12 rows are exact, state hash restored equal and
the 16-token continuation equal in token and logit. The slowest row is 1.483 s;
the peak is 38.8 GiB.

**131K** (`f3o-long`, one 131,000-ID prompt and 16 generated tokens at the
trained context): 150.5 s and the 16 generated IDs equal llama.cpp's
(`f3-long-llama-1`, 162.8 s, the earlier server run on this Spark). The global
layers' decode attention reads 131,000 cells through the owner-root grouped
tile.

## 7. Chat templates and the tokenizer

**Templates.** Muse ships two templates that differ: the checkpoint's
`chat_template.jinja` (SHA-256 prefix `114f55eb…`) and the one embedded in
the GGUF (`cfc67e5f…`). Each has a fixture of 21 cases rendered by
transformers 5.22.1 (`tests/unit/data/chat/muse-glimmer.json`,
`muse-glimmer-gguf.json`; [render_fixture.py](render_fixture.py),
[extract_template.py](extract_template.py)): the 13 shared cases plus Muse's 8
(a system prompt carrying a reasoning directive, reasoning content, tool rounds
with two calls, argument kinds, consecutive assistant messages, two system
messages). Neither has a native renderer; the sandboxed interpreter renders
both equal to transformers' text and IDs (`ChatTemplates` tests, job `f3n-cpu`,
379 of 379 with the rest of the targeted set). The two templates differ on 2 of
the 21 cases, both a system prompt that already carries a reasoning directive:
the checkpoint's appends `Reasoning strength: high.` after it; the GGUF's
leaves it and normalizes "Reasoning Effort" to "Reasoning Strength". The
template reads a `reasoning_strength` variable (default `high`) that the chat
route cannot set: it has no `chat_template_kwargs`. Both are in the
orchestrator's backlog.

**Tokenizer** (`f3o-tokenize`: native IDs through the literal route against
transformers' on the fixtures' texts, and against llama.cpp's on the corpus).
The corpus check covers the **12,000-character** prefix: 2,997 native tokens,
2,981 compared, **equal to llama.cpp's**. Against transformers 20 of the 21
GGUF-fixture cases are equal; the exception is `unicode-content`, whose user
text "Tiếng Việt …" is not NFC (`unicodedata.normalize('NFC', t) != t`):
transformers' `tokenizer.json` normalizes it and the GGUF's tokenizer carries no
normalizer, so llmpalooza and llama.cpp tokenize the raw code points, the same
cause F1 recorded for Qwen3.8 (its README, "The runtime's tokenizer"). The job
exits 1 on that difference by design of F1's script; the other 20 cases and the
corpus are equal.

## 8. The zero-centred final-norm path

The importer change of section 1 puts the `1 + w` of the block norms on the
run-time path for the first time at this scale. It is covered by: the
`ImportParameterFolds` case "a role that could derive the fold but whose flag
is off" (no fold; CPU, job `f3n-cpu`); `MuseGlimmerHfModelsTest` (both real
checkpoints keep no stage fold, flag on the block norms, off on the final norm);
the HF arm of `M35SyntheticFp64ConsistencyTest.
MuseGlimmerGgufNormalRopeVsSafetensorsNeoxRopeMatchSameAuthorFp64Formula`
(synthetic weights, the transformers form: unweighted query/key norms, the
query scale in the score scale, block norms `1 + w`, the final norm as stored;
same-author FP64 formula, so internal consistency only); and the real-weight
evidence of section 9: the NVFP4 artifact, which runs the flag path, scores
within vLLM's own spread, which a wrong final norm or a missing `+1` could not.

## 9. Rule 11: the other quants

**NVFP4** (ModelOpt, vLLM reference). vLLM's own variance at three
`max-num-batched-tokens` geometries (256, 512, 1024; all 6 ordered pairs;
bf16 K/V, jobs `f3-vllm-*`) fixed
[bounds-short-nvfp4.json](bounds-short-nvfp4.json) (`7c60c0bc…`; worst hard 0,
mean 0.0554, |PPL| 0.377% → hard ≤ 1, mean ≤ 0.070, PPL ≤ 1.0%) before the
first native run ([prereg.json](prereg.json) `rule11`). `f3o-nv-gate` (runtime
`b323f129…`) against all three dumps:

| vLLM geometry | PPL change | Mean \|ΔNLL\| | Hard | Verdict against the file |
| --- | ---: | ---: | ---: | --- |
| 256 | +0.071% | 0.0520 | 1 | pass |
| 512 | −0.276% | 0.0507 | 1 | pass |
| 1024 | +0.100% | 0.0538 | 1 | pass |

**Disclosure (review S1; the orchestrator's decision is that the hashed bounds
file governs).** The pre-registration's prose rule is
`max_hard_mismatches = ceil(1.25 x the worst pair's hard)`; vLLM's worst pair
had 0 hard mismatches, so the prose gives 0. `gate2.sh vllm-bounds` applied
`max(1, …)` and wrote 1, and native scores exactly 1 in each geometry: it
passes the file and sits on its floor, outside vLLM's own spread of 0. Under the
prose rule all three comparisons fail. `prereg.json` is not hashed by any job,
so its text is not proven unedited; the bounds file's hash is printed first in
the gate's log, and the vLLM dumps (`f3-vllm-*`) precede every native NVFP4
score.

C1 speed at 8K (medians of five; `f3o-nv-speed`, `f3o-nv-vllm`, vLLM with bf16
K/V and `max-num-seqs` 1): decode 11.03 against 11.66 tok/s (−5.4%, met);
prefill 410.6 against 1,198.2 tok/s (**−65.7%, failed**; owed to the CP and
F10 slices). A BF16 truth for the distance of each engine, as F2 showed for
Ornith, does not exist for Muse (no BF16 checkpoint is archived).

*Where the prefill goes* (`--debug-plans` of a 4,096-row prefill, job
`f3o-plans-nv`, `chat.log`; the job's rc 141 is `head` closing the script's
pipe after the log was written): all 386 projections of the plan run as
`llmp.decode.matrix.nvfp4.split` (206) and `llmp.decode.matrix.fp8_scaled.split`
(180), the decode-matrix kernels, at 4,096 rows; vLLM runs prefill GEMMs. That
localises the gap to the kernel choice for the NVFP4/FP8 projections at prefill
row counts; I did not measure which kernel would close it.

**EXL3** (4.0 bpw, ExLlamaV3 reference: `Model.forward` over the document, one
geometry, so the Q4_K_M short bounds apply as F2 borrowed them). `f3o-ex-gate`:
PPL change −0.087%, mean |ΔNLL| 0.00665, 0 hard mismatches (4 near ties), top-1
agreement 99.6%: **pass** with wide margin. C1 speed at 8K (ExLlamaV3's own
generator, [exl3_speed.py](exl3_speed.py) in its image, three repeats, F16 K/V,
against five native repeats; `f3o-ex-speed`, `f3o-ex-ref`): prefill 222.4
against 953.1 tok/s (**−76.7%, failed**), decode 12.45 against 15.58 tok/s
(**−20.1%, failed**); both owed to the CP and F10 slices. The artifact serves
only after the GEMV selection change of section 1 (before it the runtime
refused to start). The first version of that change (a co-resident count of 0)
gave the same decode, 12.45 tok/s (`f3d-ex-speed`), as the real-counts version,
so the k and v projections' selection does not explain the decode gap.

*Where it goes* (`f3o-plans-ex`): at 4,096 rows the 410 projections run as
`exl3.device.linear.gemm` (the in-kernel trellis decode GEMM); the
reconstruction-plus-cuBLAS paths (`reconstruct`, `reconstruct_fused`) are not
offered in the generic source for these shapes (they need pinned shapes), and
ExLlamaV3 itself reconstructs and uses cuBLAS at large row counts. Decode
(1 row) uses the GEMM/GEMV paths of section 1. I did not measure the
reconstruction path on Muse's shapes.

## 10. Heavy-path confirmation

The shared attention change (D128 grouped tile, `PrefersVectorDecode128`,
owner roots) alters kernel choice only at head size 128 (the grouped tiles
additionally need a GQA ratio that is a multiple of 8). Consumers at D128 that
changed kernel eligibility: **Muse** (32 over 2); **Qwen-Image's transformer**
(multi-head, ratio 1: the grouped tile does not apply, but
`AcceptsCommonVectorAttention` changed); and **Qwen-Image's text encoder** (32
heads over 8, ratio 4, prefill rows above one), which is now tensor-core only
where the vector kernel used to be eligible. Of the other served families the
archived Gemma 4 configs state head sizes 256 and 512; I did not check the
others against their configs. **Tests (final tree):** `GgmlExtOps` and the owner
cases, 163 of 163 `gpu`-labelled tests with the EXL3 and M35 sets (`f3o-gpu`),
`GgmlLowerTest.D128AttentionChoosesTheVectorOrTheGroupedKernelAsUpstreamDoes`
(`f3n-cpu`, 379 of 379 with the targeted set), and the `ImageGeneration` GPU set
(7 of 7, `f3m-img` on the tree before the J1 merge, which changed no image code).
**Speed:** the M3.6 matched gate's 2-block ABBA confirmation of the image family
against main `97f320fa` (`f3d-img-01`, `f3d-img-02`; `speed_gate.py plan --family
image --blocks 2`; `old` the main build `d2b44caa…`, `new` that sitting's tree
`1780725f…`, 4 runs a block and a priming run a session): **every one of the 8
timed runs and both priming runs produced the same pixels, SHA-256 `93356574…`,
in the old and the new arm**, so the change does not alter the image.
`generation_s`: old 34.236 s, new 34.196 s, **−0.12%** (upper bound +1.14%, sd
0.14%), peak +0.020 GiB. The tool's verdict is INCOMPLETE for the metric (the upper
bound is above the 1% margin after two blocks) and INVALID for the family: its
default pixel pin, `3b7770ca…` (`speed_gate.py` `IMAGE_PIXELS_SHA256`), is not what
either arm produces, and main does not reproduce that pin either. I did not set a
different pin after seeing the pixels. **The orchestrator accepts this
confirmation on the arms' bit-identical pixels plus timing within bounds; the
stale pin is in the backlog and is not changed here.** This gate was not re-run
on the final binary.

## Files

- [prereg.json](prereg.json), [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json), [bounds-short-nvfp4.json](bounds-short-nvfp4.json): the rules and bounds, written before the runs they govern.
- [env.sh](env.sh), [gate.sh](gate.sh), [gate2.sh](gate2.sh): the inputs and the Q-gate, speed, concurrency, swap and rule-11 drivers over F1's scripts.
- [contamination.py](contamination.py), [greedy_rule.py](greedy_rule.py), [summarize.py](summarize.py): the cross-request check, the greedy rule and the medians.
- [memory.sh](memory.sh), [nsys.sh](nsys.sh), [plans.sh](plans.sh), [refvar.sh](refvar.sh), [prep.sh](prep.sh), [vllm_bench.sh](vllm_bench.sh), [exl3_speed.py](exl3_speed.py): memory, profile, plan-census, reference-variance, preparation, the vLLM speed server and the ExLlamaV3 timing.
- [render_fixture.py](render_fixture.py), [extract_template.py](extract_template.py), [template.sh](template.sh), [tokenize_corpus.py](tokenize_corpus.py): the template fixtures and the tokenizer comparisons.
