<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-4.7-Flash Q8_0: the Q-gate (M3.5 slice F5, 2026-11-05)

Z.ai's GLM-4.7-Flash (31.2B / 3B active: 47 layers of Multi-head Latent
Attention, 20 heads over one 512-wide latent plus a 64-wide rotary part,
q-LoRA 768; layer 0 dense, layers 1–46 each 64 routed experts with 4 used and
one shared expert, sigmoid routing with a bias, route scale 1.8; 154,880-token
vocabulary; trained context 202,752) served from unsloth's Q8_0 GGUF on the
shared components, against llama.cpp on the same Spark, following slice F1's
[Qwen3.8-27B report](../m35-qwen38-27b/README.md) and F4's
[gpt-oss report](../m35-gpt-oss-120b/README.md) (its scripts, with
[env.sh](env.sh) and [gate.sh](gate.sh) for this family).

Everything here ran on `spark` (`spark-c4e2`, GB10), every model run a
`spark-job --gpu` job, from the worktree `m35/f5` on main `97f320fa` plus this
slice's uncommitted changes (section 1).

**Verdicts (each against its pre-registered rule).** Runtime: the measurements of sections
5–8 ran on `2d0aa2a7…` (main `97f320fa` plus this slice); the final tree is main `ec73e37e` plus this
slice (runtime `b68705f4…`), on which the governing scores, the unit and models tests, the chat-ID check,
the 12-slot diagnostic, one speed and one concurrency run, the context-100,000 start and the full
shared sets were repeated (section 11). Between the two, the capability gained the cells-multiple-of-256
condition and the ratio-20 restriction, and `StepContext::ReadCells` the final-pad rule (section 1).

| Done-when item | Result |
| --- | --- |
| Teacher-forced full-vocabulary scores within the pre-registered bounds, short and depth | **Met**: 10 of 10 comparisons pass on both binaries, mean \|ΔNLL\| 0.063–0.070 against bounds 0.086/0.088 (section 3) |
| Prefill and decode within 10% of llama.cpp at 8K / 32K | **Met**: prefill +21.8% / +18.8%, decode +3.3% / +2.8% (medians of five, engines alternated); F1's wall-difference decode formula gives −1.6% / −6.3% (section 5) |
| C1–C12 aggregate decode within 10% of llama-server | **Met** on medians of five: +5.9%, +6.1%, +11.3%, +2.2%, −5.0% (section 6) |
| Greedy rule at C1–C12 | **Not met at C12; recorded failed cell**: request 5 parts at step 24 with solo margin 9.232 nats in every native run; C1–C8 hold; llama.cpp's own C12 breaks the rule in four of five runs; no cross-request contamination. `max_slots` stays 12 (D-102) (section 6) |
| Swap rows exact | **Met**: 12 of 12 rows, slowest 2.93 s (section 8) |
| Long context to the model's limit | **Met**: 202,000 + 16 tokens at 202,752 in 827 s; llama.cpp 881 s (both over rule 9's 600 s) (section 8) |
| Chat template matches transformers | **Met, no GGUF/checkpoint divergence**: same bytes as `zai-org/GLM-4.7-Flash@7dd20894`'s; 19 of 19 renderings equal transformers', 226 of 226 texts tokenize as llama.cpp's (section 9) |
| Memory within about 1.1× in shared mode | **Met**: 34.92 GiB against llama.cpp's 33.28 GiB (1.05×) (section 7) |
| Rule 11 | Q8_0 is the only archived GGUF; the other 27 quantizations and the BF16 checkpoint are not archived, not run (section 10) |
| Repository checks | The full shared sets pass (CPU 4,000 of 4,000, GPU 555 of 555); the boundary check is clean of 576 but fails on main's literal 89 (F3's), `ApprovalsModels` fails on F3's artifact missing from the standing store (section 11) |

## Inputs and pins

| Item | Identity |
| --- | --- |
| Checkpoint | `unsloth/GLM-4.7-Flash-GGUF@0d32489ecb9db6d2a4fc93bd27ef01519f95474d`, `GLM-4.7-Flash-Q8_0.gguf`, 31,842,799,968 bytes, SHA-256 `8c0922b03326932a40315ce92bbee01cc836ad18664268019143c898bdd7dd0b` (archive manifest; staged to `spark` with `tools/stage-model`, job `f5-stage2`, hashed while copying, rehashed by F1's `run.sh`). Converted from `zai-org/GLM-4.7-Flash` (not archived) |
| Reference | llama.cpp v0.6.0 `d81235049384534c167caea52b85a694f6103d14`: R0's `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…f0044b`) for the logit dumps, `ghcr.io/ggml-org/llama.cpp@sha256:c604ea4f…07db` (b11429) for llama-server. The `deepseek2` architecture is registered in both (the dumps and servers loaded the file) |
| Corpus | `m3-reference-corpus.txt`, SHA-256 `55381941…8ceb` |
| IDs | The GGUF tokenizer's (F1's `collect_reference prepare`, binary `cf81a624…`, vocabulary only; jobs `f5-ids`, `f5-ids2`): 197,928 corpus tokens, first ID 6365. The first 40,000 (`ids1/ids.i32`, SHA-256 `795af038…88ef`) feed the score runs; the first 197,000 (`ids2/ids.i32`) the speed, concurrency and long-context runs |
| Prompts | `prompts-short.json` (1,024 IDs) `f3b8564c…1cd15`, `prompts-depth.json` (9,216 IDs) `9cf0156b…b12` |
| Native | This slice's tree (`m35/f5` on main `97f320fa`, uncommitted), `spark-native` on `spark`: `llmp-runtime` `2d0aa2a7213ec9dee6a55b58e116d14cfeef7a55c54e8dd1f50b9896b0f62726` for sections 2–8 (main `97f320fa` plus this slice); `f14995eafa424a0736aacac092d2de094c7317e4d569f5d49d4f60d62956ef74` on the final tree (main `873f6f11` plus this slice), section 11. An intermediate `8e5a55be…`/`5e351251…` ran the governing scores and failed the tests named in section 1 |
| Host | `spark` (`spark-c4e2`), GB10, driver 580.178.04, every model run a `spark-job --gpu` job (P3a-2's jobs share the host; the queue serialized them) |

## 1. What changed

**The mapping did not change.** `DeepSeek2Mapping()` (`src/spec/mappings/mla.cc`,
Spike 44) reads this GGUF as written: 47 layers (`deepseek2.block_count`),
layer 0 a dense SwiGLU (`leading_dense_block_count` 1), layers 1–46
`ffn.moe` (64 experts, 4 used, sigmoid routing with `exp_probs_b` bias,
normalized, route scale 1.8, one shared expert), `attention.mla` with split
`k_b`/`v_b` (heads 20, q-LoRA 768, latent 512, `qk_nope` 192 and `v_dim` 256
from the `k_b`/`v_b` tensors' dimensions, rope 64, base 1,000,000, no rope
scaling). `llmp import …/GLM-4.7-Flash-Q8_0.gguf` (job `f5-import1`) published
**`47f677bbed711a27ca1aea91f7879ee30392dfb3bdef7fbb130f93afe070f829`**:
844 tensors in their source encodings (Q8_0 projections, experts, embedding and
head, F32 norms, router and expert bias), no folds, stored spec SHA-256
`a9702eeb…ebca7`, native inventory `ea2a9e2d…fbea8`, both pinned in
`src/runtime/approvals.cc` (`glm-4.7-flash-q8_0`: context 202,752, 12 slots).
`GlmGgufModelsTest.ArchivedQ8NormalizesToItsApprovedSpec`
(`tests/unit/glm_models_test.cc`) normalizes the archived file and checks all
47 layers' parameters, the approval's inventory and spec, and the template's
hash (jobs `f5-o-tests1`, section 11).

**The GGUF carries no NextN block.** `deepseek2.nextn_predict_layers` is absent
and the tensors stop at `blk.46`, so the trunk is every block and there is
nothing to keep out of it (the test asserts the key's absence). The
checkpoint's one MTP layer is not in unsloth's file; the drafter (P2d) has no
source here. A GGUF that keeps the head would count it in `block_count`;
`DeepSeek2Mapping` has no `trailing_layers_key` and would refuse its `blk.47`
tensors (no mapping role) rather than read it as a trunk layer. I tried the key
as F2 did for Qwen: on the archived file with the key added, normalization
refused its own `blk.46` (see "Not done").

**New kernel recipe: absorbed MLA attention on GGML's tensor-core kernel.**
Before this slice the absorbed attention (head 576, value 512, 20 query heads
over one KV head, V the first 512 columns of K's cells) had no flash-attention
recipe: every plan decomposed it to `mul_mat` + `soft_max` + `mul_mat`, whose
score matrix at a 4,096-row chunk over 8K or more cells is larger than the
product kernels' 32-bit span, so the runtime **refused to start** at its
production chunk ("measuring a step: mul_mat operands beyond the selected
implementation's indexing or grid", job `f5-speed-nat1`). Scores at 512-row
chunks (the Q-gate's) ran decomposed.

| Where | What |
| --- | --- |
| `src/kernels/ggml/fattn_mma_mla.cu` (new) | GGML's `fattn-mma-f16.cuh` cases `<576, 512, ncols1, ncols2>` for `ncols2` 4 (`ncols1` 2, 4, 8, 16), 16 (1, 2, 4) and 32 (1, 2), as `template-instances/fattn-mma-f16-instance-ncols1_*-ncols2_{4,16,32}.cu` instantiate them (the kernel reads V from K's tile: `V_is_K_view` for head 576), with `PlanFlashAttnMmaMla`, a recorded copy of `launch_fattn`'s host arithmetic for a GQA ratio that is not a multiple of the tile group (`ntiles_z_gqa` = ceil(20 / group)), and `ChooseMlaTile`, `fattn.cu`'s `case 576` (GLM's ratio of 20: group 16 up to 8 rows and 4 above on the GB10, the other devices' rules as written there) with `switch_ncols1`'s column choice |
| `src/kernels/ggml/validate_ext.cc` `CheckFlashAttnMmaMla` | F32 Q, F16 K and V, finite mask, **V's data pointer equal K's with equal cell stride** (the kernel never reads V), no sinks/ALiBi/softcap/sparse bound |
| `src/kernels/ggml/capabilities.cc` `AcceptsMlaAttention`, `recipe_entries.inc`, `executor.cc`, `lower.cc`, `ops_ext.h`, `fattn_mma.h`, `CMakeLists.txt` | the recipe `ggml.flash_attn_ext.mma_mla`; capability only for `q.k == 576 && q.n == 512` with K and V both views of one cache at one stride and offset, so no other model's plan can select it |
| `src/kernels/ggml/fattn_mma_shape_body.cuh` | the occupancy query's kernel is `flash_attn_ext_f16<…, V_is_K_view = (D == 576)>` and its V tile stride K's, as upstream's case function has them (D 576 only; no other head size changes) |

`GlmMlaAttentionGpuTest.AbsorbedAttentionMatchesTheReferenceOnTheDeviceAndDecomposed`
(`tests/unit/glm_mla_gpu_test.cc`): the absorbed shape with K and V as views of
one cache, at 1, 2, 5, 8, 9 and 64 rows over 512 cells and 1,104 rows over 2,048
cells (the mask pre-pass), planned (it asserts `ggml.flash_attn_ext.mma_mla`
ran) and decomposed (`ggml.soft_max`), each against the reference executor's
`kAttention`. Job `f5-mla3` passed 1 of 1 on the first seven shapes. **The bound changed once:** the first
run (`f5-mla2`) used a flat 2e-3, written before it by analogy with gpt-oss's
64-wide heads, and failed three of fourteen comparisons (1,104 rows planned
3.15e-3; 5 and 8 rows decomposed 2.37e-3 and 2.40e-3). The tensor-core product
rounds the probabilities and the query to F16, which the double-precision reference
does not. I then replaced the bound with an analytic one (1.5 × 2⁻¹¹ × max|V|), which the review
rightly called a bound loosened after a failure (its query term and the 1.5 were not derived).
The test now uses the criterion llama.cpp's own `test-backend-ops` applies to
`FLASH_ATTN_EXT`, fixed independently of these runs: normalized mean squared error,
Σ(got − want)² / Σ want², at most 5e-4, for the kernel and for the decomposed form on
every shape. This bound is a unit test's; the model's correctness is governed by section 3.

**A second finding, from three more shapes** (1 row over 333 cells, 9 over 1,000,
64 over 777, added after the first pass): at 1,000 cells the kernel's output was
wrong (gap 1.1 against the reference) and at an odd count lowering refused ("unsupported
attention group head", fatal). Upstream selects this kernel only over cells padded to 256
(`fattn.cu`'s `gqa_opt_applies` requires `K->ne[1] % 256 == 0`, and `case 576` is
unreachable without it; llama.cpp pads `n_kv`); the common D64/128 recipes in this tree
tolerate a tail, the 576 kernel does not. The capability (`AcceptsMlaAttention`) and the
validator now require `cells % 256 == 0`; any other count keeps the decomposed form, which
the test asserts (it requires the recipe exactly when cells is a multiple of 256) and
checks against the reference.

**A third finding, from the review (B1): the cells a step reads were not always a multiple of
256.** `execution::ReadCellsFor` caps a step's read at the layout's context and the layout keeps
the configured context unpadded: at `context = 100000` the widest read was 100,000 cells, the
recipe was refused, the decomposed form exceeded the 32-bit span, and the runtime did not start
(reproduced by the reviewer, `f5-rev-ctx`; `99840` served). I first rounded the layout's context
up to 256 for every model; the full CPU set caught that this breaks a rule other models rely on
(`ComponentsDsv4Test.RoundedIndexerUsesCompletedCountsAndOneFullSelectedMask`: "padding is not
capacity", the compressed caches' visible capacity follows the context's count), and I reverted
it. The fix is where the count is formed: `StepContext::ReadCells` (`src/components/step.cc`)
returns the whole capacity for a per-position tensor (not a ring, fixed, per-row or recent
cell set) whose read lands in the capacity's final partial pad and whose capacity is at least two
pads. The capacity is the context at the cell padding (256), which every per-position tensor is
backed to; the cells past the context are past every position and the mask (built over the same
count) hides them, so a request never reads past the logical context unmasked. An aligned read
below the capacity is a multiple of the pad already, so only a read at or just under the context's
end changes, for any component (the earlier attempt to key it on a new `CellKey` field failed
at startup: masks are declared by the state contract's key, "a mask its component did not
declare", job `f5-t-final`). The reviewer's other readers of
`slots_.context(stage)` (commit and verify shapes) go through the same `ReadCells`.
`ComponentsTest.MlaReadsWholePadsAndMatchesReferenceAtARaggedRead` (a read of 300 cells over a
capacity of 512 equals the reference) holds the equivalence; `f5-w-ctx` serves GLM at `context = 100000`;
the full shared sets ran on the final tree (section 11).

**Chat stops.** The GLM template ends an assistant turn with no token of its
own (the next role's header closes it), so the interpreted path's end-of-turn
probe finds none and would stop only at `<|endoftext|>`. `src/chat/template.cc`
`kPinnedStops` now pins the template's hash (`d63ad536…`) to `<|endoftext|>`,
`<|user|>` and `<|observation|>`: the GGUF's eos, eot and eom IDs 154820,
154827 and 154829, the three tokens llama.cpp lists as end-of-generation for
this file (`f5-ids` log). `docs/tokenizer.md` records it.

**Harness (shared, additive).** `docs/experiments/m35-qwen38-27b/bench.py` gains
three optional flags, all off by default (F1, F2 and F4's runs are unaffected):
`--warmup` (a throwaway 1-token request at each depth), `--gen-long N` (a third
request of N tokens; `decode_slope_tok_s` is the rate between it and the
128-token one) and, in this directory, `summarize.py` takes `--key`. See the
speed section for why.

## 2. The reference's own variance, measured first

Before any native score, llama.cpp scored the same IDs at five geometries with
R0's `llamacpp_logits` ([refvar.sh](refvar.sh), [gate.sh](gate.sh) `reference`;
jobs `f5-ref-{short,depth}-{512,b8,b64,b2048,faoff}`): 512-row batches with
flash attention on (R0's default), 8-, 64- and 2,048-row batches, and 512 with
flash attention off. [prereg.json](prereg.json) fixed the rule first. All 20
ordered pairs per phase ([variance.py](../m35-qwen38-27b/variance.py)
`--all-pairs`, job `f5-variance`):

| Phase | Targets | Mean \|ΔNLL\| over the 20 pairs | Hard mismatches (R0's two-way 0.5-nat rule) | \|PPL change\| |
| --- | ---: | --- | --- | ---: |
| Short | 1,023 | 0.0627–0.0686 | 0–1 | ≤ 0.437% |
| Depth | 9,215 | 0.0671–0.0703 | 4–8 | ≤ 0.250% |

This model is stable against batch geometry (F2's Ornith: mean 0.16–0.22 with
29–415 hard mismatches). The bounds by the rule (max(1, 3 × worst hard),
worst mean + 25%, max(2%, 2 × worst PPL change)):
[bounds-short.json](bounds-short.json) (SHA-256 `15362d53…efe1e`: hard ≤ 3,
mean ≤ 0.086, PPL ≤ 2.0%) and [bounds-depth.json](bounds-depth.json)
(`8e5470d7…fe75`: hard ≤ 24, mean ≤ 0.088, PPL ≤ 2.0%), near tie 0.5. They
govern the native run against **every one** of the five reference dumps (all
ten comparisons must pass). Written before the first scoring native run; the
only earlier native starts were `f5-nat-short1` (an unrelated configuration
error, no scores) and `f5-speed-nat1` (below).

Perplexity of the corpus under the model: 14.61 (short, llama.cpp at 512 rows)
and 18.53 (depth).

## 3. Correctness: teacher-forced full-vocabulary scores

R0's tooling (`tools/reference/logits.py`) through F1's
[qgate.sh](../m35-qwen38-27b/qgate.sh) and [gate.sh](gate.sh) `final`. Both
engines score the same IDs (the GGUF tokenizer's), every position, one
sequence, F16 K/V; the reference at 512-row batches (and the four other
geometries), native at 512-row prefill chunks; full-vocabulary log-softmax in
float64. Short: 1,024 IDs; depth: 9,216.

**Governing run (job `f5-final1`).** Its first step printed the bounds', the
preregistration's and the runtime's SHA-256 (`15362d53…`, `8e5470d7…`,
`9c5d2675…`, runtime `2d0aa2a7…`, this tree's final binary), then dumped both
phases and compared each with all five reference dumps:

| Phase | vs reference geometry | Native PPL | Reference PPL | PPL change | Mean \|ΔNLL\| | Hard (bound) | Near ties | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 512 rows, FA on | 14.58 | 14.61 | -0.178% | 0.06678 | 1 (3) | 35 | pass |
| Short | 8 rows | 14.58 | 14.60 | -0.129% | 0.06810 | 0 (3) | 28 | pass |
| Short | 64 rows | 14.58 | 14.55 | +0.217% | 0.06551 | 1 (3) | 33 | pass |
| Short | 2,048 rows | 14.58 | 14.58 | +0.008% | 0.06586 | 0 (3) | 34 | pass |
| Short | 512 rows, FA off | 14.58 | 14.61 | -0.219% | 0.06311 | 0 (3) | 34 | pass |
| Depth | 512 rows, FA on | 18.54 | 18.53 | +0.071% | 0.06789 | 5 (24) | 350 | pass |
| Depth | 8 rows | 18.54 | 18.53 | +0.062% | 0.07021 | 6 (24) | 365 | pass |
| Depth | 64 rows | 18.54 | 18.49 | +0.272% | 0.06667 | 6 (24) | 371 | pass |
| Depth | 2,048 rows | 18.54 | 18.49 | +0.311% | 0.06862 | 4 (24) | 389 | pass |
| Depth | 512 rows, FA off | 18.54 | 18.52 | +0.113% | 0.06810 | 10 (24) | 379 | pass |

Two earlier native dumps ran before this binary existed and pass the same
bounds, in the same ranges: `f5-nat-short2` and `f5-nat-depth1` (runtime
`8b0d015a…`, **before** the attention recipe: the absorbed attention ran
decomposed, section 1), mean \|ΔNLL\| 0.0637–0.0684 (short) and 0.0684–0.0695
(depth), hard 0–1 and 6–8 (a smoke, not the governing run). So both attention
paths agree with llama.cpp to within llama.cpp's own geometry noise.

## 4. Which attention ran

[plans.sh](plans.sh) (`--debug-plans`, a 6K-token turn at the production chunk, job
`f5-plans2`, runtime `2d0aa2a7…`): 464 attention steps select `ggml.flash_attn_ext.mma_mla`
and none the decomposed form (`mul_mat` + `soft_max`); the earlier plan (`f5-plans1`,
before the recipe) selected `ggml.mul_mat.mmvf` + `ggml.soft_max` +  `ggml.mul_mat.mmvf`.
The governing scores of section 3 ran on the recipe (512-row chunks); the smoke dumps
before it ran decomposed, and both agree with llama.cpp inside its own noise.

## 5. Speed at 8K and 32K

[gate.sh](gate.sh) `speed` (F1's [job.sh](../m35-qwen38-27b/job.sh) and
[bench.py](../m35-qwen38-27b/bench.py)): each engine at its production
defaults (llmpalooza: prefill chunk 4,096, one slot, context 40,960;
llama-server `-ngl 999 -fa on -ctk f16 -ctv f16 -c 40960 -np 1`, its 512-row
default batch), exact-ID prompts, a different window each repeat,
non-streamed, no prompt cache. **Medians of five runs with the engines
alternated** (prereg.json): five jobs per engine, `sp-nat1`, `sp-ref1`,
`sp-nat2`, … (jobs `f5-sp-nat1`, `f5-sp-ref1`, `f5-spn2`, `f5-spr2` … `f5-spn5`,
`f5-spr5`; P3a-2's jobs ran between some of them on the same GPU, hot at
83 °C throughout), each job a throwaway warm-up request per depth, then two
repeats per depth; a job's value is the median of its repeats and the table's
is the median of the five jobs. Native runtime `2d0aa2a7…` (the printed
binary of every job).

| Measure | llmpalooza | llama.cpp | Native vs reference | Runs (native; llama.cpp) |
| --- | ---: | ---: | ---: | --- |
| Prefill 8K (tok/s) | 1,842.9 | 1,513.7 | **+21.8%** | 1,851.7 / 1,842.9 / 1,843.7 / 1,839.5 / 1,842.6; 1,513.7 / 1,511.8 / 1,513.4 / 1,523.5 / 1,524.6 |
| Decode at 8K (tok/s, slope) | 45.29 | 43.86 | **+3.3%** | 45.29 / 44.83 / 45.45 / 45.20 / 45.30; 43.86 / 44.04 / 44.10 / 43.77 / 43.05 |
| Prefill 32K (tok/s) | 1,034.4 | 870.6 | **+18.8%** | 1,034.0 / 1,034.4 / 1,033.7 / 1,035.4 / 1,034.7; 870.5 / 870.2 / 870.6 / 871.7 / 873.0 |
| Decode at 32K (tok/s, slope) | 35.62 | 34.64 | **+2.8%** | 35.77 / 35.49 / 35.62 / 35.69 / 35.53; 34.64 / 35.31 / 35.31 / 34.56 / 34.51 |

All four pass D-085 (more than 10% slower fails). TensorFold has no GLM
recipe.

**How decode is measured, and why it differs from F1, F2 and F4's.** Those
reports derive decode as `(tokens − 1) / (wall of 128 tokens − wall of 1 token)`
of the same prompt. At 32K that subtracts two runs of 32 s each, and
llama-server's run of the 1-token request is 0.3–0.4 s slower than the same
prefill inside the 128-token request: the figure for llama.cpp came out 11% above
the engine's own timing in the same runs (`timings.predicted_per_second`
34.6, 34.7 against the formula's 38.4, 38.7; `f5-speed-ref1`), and at 8K 2%
above. This slice therefore also times a third request of 512 tokens and takes
the **slope** between the 128- and the 512-token requests (`--gen-long 512`,
bench.py's `decode_slope_tok_s`): the same arithmetic for both engines over 384
tokens (about 11 s at 32K), with the prefill difference a small part of it.
llama.cpp's slope (34.64 at 32K) agrees with its own timing (median of the ten
requests 34.59). Under F1's original formula, from the same ten jobs, decode is
native 44.78 against llama.cpp 45.51 at 8K (**−1.6%**) and 35.19 against 37.55 at
32K (**−6.3%**): both pass 10% too, but the 32K figure is the artifact's, not a
speed gap. The earlier reports' llama.cpp figures carry the same llama-favouring bias,
measured by the review from their stored `timings` (formula against llama's own
`predicted_per_second`): F1 +0–3%, F2 +0–6%, F4 +3–12% (largest at 32K), F5 +9–11% at 32K; it
scales with the 0.3–0.4 s over the 128-token window and is largest for fast decoders at depth.
Past numbers are not rewritten, and native's own formula figure is also about 3% below its slope,
so the net past bias is smaller than llama's alone.

**Where the decode time goes (nsys, one pair).** [nsys.sh](nsys.sh) (jobs
`f5-nsys-native`, `f5-nsys-llama`; one 32K prompt then 128 tokens, node-level
graph trace; [nsys_steps.py](../../../tools/nsys_steps.py) over the last 100
decode steps of 15–60 ms; the first native build, runtime `2d0aa2a7…`):
span per step 28.31 ms native against 27.95 ms (+1.3%), kernel time 30.05
against 29.17 ms; flash attention 8.80 ms (47 launches) against 8.38 ms, both near the
cache's read bandwidth (47 layers × 32,768 cells × 1,152 B = 1.77 GB a step);
the expert and dense Q8_0 products 13.3 ms against 13.7 ms; the host gap after
a step 1.7 against 1.2 ms. Under nsys llama.cpp's graph launches are slowed
more than native's, so the pair says decode is at parity and not by how much.

**What changed the prefill.** Without the new recipe the runtime does not start
at the production chunk (section 1). With it, prefill is 19–22% above
llama.cpp's because GGML's absorbed-MLA kernel serves both engines' attention
and llmpalooza runs its 4,096-row chunk against llama-server's 512-row batch
(the prefill figures compare production defaults, not equal batches, as F2's
did). The peak MemAvailable drop of a 32K repeat in dedicated mode (the GB10
default) was 66–67 GiB (shared mode, section 7).

## 6. Concurrency: C1–C12

[gate.sh](gate.sh) `batch` ([bench.py](../m35-qwen38-27b/bench.py)): twelve
distinct 1,024-ID prompts, each alone with its top-2 log probabilities, then
released together in cells of 1, 2, 4, 8 and 12, 128 tokens each, greedy.
**Medians of five runs, engines alternated** (jobs `f5-btn1`…`f5-btn5`,
`f5-btr1`…`f5-btr5`; runtime `2d0aa2a7…`; llama-server `-np 12 -c 18432`):

| Cell | llmpalooza (tok/s) | llama.cpp batched (tok/s) | Native vs reference | Native runs | llama.cpp runs |
| ---: | ---: | ---: | ---: | --- | --- |
| C1 | 49.66 | 46.87 | **+5.9%** | 49.85 / 50.30 / 49.59 / 49.66 / 49.24 | 45.54 / 46.87 / 47.09 / 45.77 / 47.43 |
| C2 | 67.71 | 63.79 | **+6.1%** | 69.15 / 67.67 / 67.81 / 67.71 / 67.08 | 62.69 / 63.79 / 64.20 / 62.73 / 64.46 |
| C4 | 89.43 | 80.32 | **+11.3%** | 86.38 / 89.62 / 87.01 / 89.87 / 89.43 | 78.83 / 80.32 / 80.42 / 79.51 / 80.42 |
| C8 | 93.73 | 91.68 | **+2.2%** | 95.01 / 93.55 / 93.73 / 93.84 / 93.59 | 91.68 / 91.54 / 91.35 / 91.86 / 92.39 |
| C12 | 107.36 | 113.02 | **−5.0%** | 108.44 / 107.24 / 107.36 / 107.79 / 106.17 | 113.43 / 113.02 / 111.83 / 112.50 / 113.78 |

All five cells pass the 10% speed rule. Native's runs vary by at most 4% a cell.

**The greedy rule: not met at C12; C1–C8 hold.** The rule
([prereg.json](prereg.json), [greedy_rule.py](greedy_rule.py)): every request's
128 tokens equal its solo run's, or part first at a step whose solo top-1 −
top-2 margin is below 0.5 nats. In **all five** native runs (bit-identical in
this respect) 11 of 12 C12 requests part inside the margin and **request 5
parts at step 24 with a solo margin of 9.232 nats**; C1–C8 have no break. The
same request parts at the same step in llama.cpp's own batched run (solo margin 2.444, also above
0.5); llama.cpp's C12 breaks the rule in four of five runs (1–2 requests; run 3 broke it at C8:
request 3 at step 107, margin 1.647), and every request parts from its solo output from C4 up in
both engines.

**The C12 diagnostic** ([contamination12.py](contamination12.py), `gate.sh contamination12`, job
`f5-w-c12`, the final tree's runtime `b68705f4…` (the same numbers as `f5-s-c12` before the merge and the read fix); 12 slots, context 4,096, greedy, five top log
probabilities a step; [llama_solo.sh](llama_solo.sh), job `f5-s-llsolo`), run after the review asked
whether the break is a leak:
- *Content against count.* Request 5 beside the eleven other real prompts, beside eleven copies of
  one unrelated prompt (prompt 0) and beside eleven copies of itself: the same token at step 24 and
  the same five log probabilities in all three (1694 −0.918, 198 −0.603, 1112 −4.179 …). It does not
  depend on what the other slots hold.
- *Slot.* Request 5 in slot 5 (as given), 6 (reversed), 0 (twice) and 11: identical tokens and log
  probabilities in every slot. It does not depend on the slot.
- *Count.* Prompt 5 repeated N times (N = 2…12; every row identical to its neighbours in each run)
  parts from its solo run at step 38 (N = 2, 3), 30 (4), 28 (5–8) and **24 (9–12)**. With the real
  prompts, the first N of them: step 28 for 6–8 rows and step 24 from **9 rows**, one top-1 log
  probability (−0.603) for every N ≥ 9. Nine rows is where the routed-expert products leave the
  vector kernel for the matrix kernel (llama.cpp's `MMVQ_MAX_BATCH_SIZE` is 8 too); decode
  attention is per segment, one row, unchanged with the count.
- *Teacher forced.* Prompt 5 and its first 40 solo tokens scored alone and in the twelve (each with
  its own first 40): **bit-identical** at every position (max |ΔNLL| 0.0); a prefill batch does not
  change a row.
- *The step itself.* Native solo: token 1694 at −0.0004, 553 at −9.23. Batched at 9–12 rows: 1694
  −0.918, 198 −0.603, 1112 −4.179, 553 −4.610. llama.cpp's solo: the same tokens through step 24
  as native's (**identical solo prefixes** for request 5; prompts 0, 3, 5, 7, 8 and 10 agree through
  step 24 as well, 1, 2, 4, 6, 9 and 11 part earlier) and 1694 −0.157, 198 −2.601, 553 −2.887. Three
  computations of this one position (native solo, native at 9+ rows, llama.cpp solo) give three
  different distributions: the position is fragile in both engines, which is why both part there.

Result: the break is **count-dependent (onset at 9 rows) and independent of the other slots'
content and of the slot**; native is deterministic; the other requests part the same way. That is
batch-shape numerics of the expert products, as F4 found, not a leak between slots. The size of the
change (0.6 nats on the top token, a different second token) is large for rounding; my reading is a
routed-expert flip at one of the 46 layers (4 of 64 chosen), which a router-id log would show and
**this engine cannot produce yet** (the expert ids are not a step output): that last step stays a
hypothesis. Recorded as a failed cell, no slot cap (D-102); a router-id export is a BACKLOG item
("Not done"). `approvals.cc` serves twelve owners.

**No cross-request contamination** ([contamination.py](contamination.py),
`gate.sh contamination`, job `f5-contam1`, runtime `2d0aa2a7…`, 4 slots): four
distinct prompts released together as C4 and again in the slot order 3, 1, 0, 2
give each prompt the identical 128 greedy tokens in both orders; one prompt four
times at once gives four identical rows; and each prompt teacher-forced alone
and in a batch of four scores **bit-identically** (mean and max \|ΔNLL\| 0.0).

## 7. Memory (shared-machine mode)

[memory.sh](memory.sh) (job `f5-mem2`, runtime `2d0aa2a7…`): one 32K repeat with
the speed run's settings; the peak is the node-wide MemAvailable drop sampled
every 100 ms from before the engine starts.

| Run | Peak drop | Drop when ready | Engine RSS | Prefill tok/s (cold) |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp | 33.28 GiB | 32.92 GiB | 1.0 GiB | 868.3 |
| llmpalooza, shared-machine mode (`[memory] mode = "shared"`) | **34.92 GiB (1.05×)** | 1.14 GiB | 1.1 GiB | 933.1 |
| llmpalooza, dedicated mode (the GB10's default) | 67.28 GiB | 34.72 GiB | 1.1 GiB | 930.6 |

Dedicated mode adds the pool's pre-created empty backing handles (D-124); a
dedicated run's peak at 32K across the speed jobs was 66–67 GiB.

## 8. Swap and long context

**Swap.** F1's [swap.sh](../m35-qwen38-27b/swap.sh) (`gate.sh swap`, job
`f5-swap2`, runtime `2d0aa2a7…`): `llmp-runtime swap-table --pairs
glm47:gemma3,gemma3:glm47 --context-tokens 8192 --continue 16` with M3's Gemma 3
4B QAT (v1 ID `e6174d3a…`). **All 12 rows are exact** (restored state hashes
and 16-token continuation logits equal the unswapped ones); `problems` is
empty. Slowest row 2.928 s (Gemma to GLM, first use, 8K; GLM's 31.8 GB paged in
at 12.4 GB/s); lowest MemAvailable 46.5 GiB.

**Long context.** `gate.sh long` (jobs `f5-longn2`, runtime `2d0aa2a7…`, and
`f5-longr2`): one literal completion of 202,000 IDs (the corpus IDs repeated)
plus 16 tokens at the file's context of 202,752. Native completed in **827.4
s** (244 tok/s over the prompt; peak MemAvailable drop 87.4 GiB in dedicated mode, the 54 KiB-a-token latent cache being 10.6 GiB of it); llama-server in
881.0 s, **native 6% less time** (peak 42.0 GiB). Both generated 16 tokens and agree on the first two (`[30672, 1172]`),
then part (25166 against 26949, a repeated-text prompt, near-tied). Both jobs
exceeded rule 9's 600 s: the work cannot be shorter and still reach the limit;
the results stand. The time is attention: 47 layers × the quadratic term, about 4×10¹⁶
FLOP at 202K, which both engines run on the same GGML kernel.

## 9. Chat template and tokenizer

The GGUF's `tokenizer.chat_template` (SHA-256 `d63ad536c3c81880043e22ec7fd08db42b4d8fb7c89c7138bc562bfa25281375`) is
`zai-org/GLM-4.7-Flash@7dd20894`'s `chat_template.jinja` byte for byte: the
chat-template corpus
([manifest](../chat-template-corpus/README.md), entry `glm-4.7-flash`, and
`ToolCalls.ToolCallsForTemplate`'s GLM hashes) fetched the checkpoint's file
and records the same hash. **There is no GGUF-versus-checkpoint divergence to
record.** No native renderer is pinned to it, so serving renders it through the
template interpreter (the runtime log says so: "chat template d63ad536c3c8
rendered by the sandboxed template interpreter (D-067)"), with the tool-call
format `GlmToolCalls` (`<tool_call>NAME<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`)
and the stops of section 1.

[tools/reference/glm_chat_golden.py](../../../tools/reference/glm_chat_golden.py)
(`glm_chat_golden.sh`, committed generator; job `f5-chatgold`, image
`llmp-hf-reference:20261103`, transformers 5.22.1) renders the GGUF's template
text with transformers' own `render_jinja_template` over the 19 conversations
of `tests/unit/data/chat/corpus-conversations.json` (system, multi-turn,
reasoning content, thinking on/off, tools with a full tool round, unicode,
whitespace, content with tags, empty content, two systems, no generation
prompt, long history) into [golden/](golden/). All 19 render in transformers.
`GlmChat.TemplateRendersAsTransformersDoesThroughTheInterpreter`
(`tests/unit/glm_chat_test.cc`; jobs `f5-tests5` and `f5-o-tests1`) loads the
staged GGUF's template and tokenizer and checks the template's hash, that
`ChatTemplate::ForText` chooses the interpreter, the stops and their IDs
(154820, 154827, 154829), the tool-call format, and that each rendering's
text equals transformers' (19 of 19).

The archive holds no zai-org `tokenizer.json`, so the IDs are compared with
llama.cpp's: [chat_ids.sh](chat_ids.sh) (job `f5-chatids`, then `f5-o-chatids`; llama-server's
`/tokenize` with special tokens parsed against llmp-runtime's echo of the same
texts) gives **19 of 19 texts with identical IDs** (up to 383 tokens each, the
`<|system|>`/`<|user|>`/`<|assistant|>`/`<|observation|>` headers, `[gMASK]<sop>`
and the tool-call tags included). The same script
(job `f5-o-chatids`, final binary) also tokenizes the whole corpus in 207
segments of about 4,000 characters through both engines: **226 of 226 texts
(the 19 above and the 207 segments) have identical IDs**, so the native
tokenizer's `glm4` pre-tokenization agrees with llama.cpp's on 817 KB of text.

**The chat route** ([chat_smoke.py](chat_smoke.py), `gate.sh chat`, job
`f5-chat2`): a plain turn finishes `stop` with content "391" (17 × 23) after 288
completion tokens, a tools turn finishes `tool_calls` with `get_weather(city
"Paris", unit "c")` parsed from GLM's `<tool_call>` tags, and a tool-result turn
answers "The current weather in Paris is 18°C with cloudy conditions." Observation,
not investigated: the plain turn spent 288 tokens for a three-character answer and
`reasoning_content` is null, so the thinking text is neither returned nor in
`content`.

## 10. Rule 11: the other quantizations

`mise run archive:catalog -- show GLM-4.7` lists 28 GGUF variants of
`unsloth/GLM-4.7-Flash-GGUF@0d32489e` (BF16, Q8_0, Q6_K, Q5/Q4/Q3/Q2 K and
legacy, IQ4/IQ3/IQ2/IQ1, MXFP4_MOE, the UD-* dynamic quants and TQ1_0); **only
Q8_0 is archived.** The other 27 are **not archived and not run** (rule 14
forbids downloading what the archive lacks outside the owner's process). The
BF16 safetensors checkpoint, `zai-org/GLM-4.7-Flash`, is **not archived**
either (the archive has no `zai-org` repositories), so there is no
transformers gate of the same weights. The BF16 GGUF (59.9 GB) is also not
archived. The same MLA, MoE and recipe paths serve every one of those
formats' tensors through the shared format layer (Q4_K/Q5_K/Q6_K/IQ and
MXFP4 experts are the ones F1, F2, F4 and M3 gated), but this slice made no
claim on a format it did not run.

## 11. The final tree, and the repository checks

On main `ec73e37e` plus this slice (runtime `b68705f4710cc23c4c03cae9e9c488d6f661d735d1b661cf389025881242183f`,
printed by each job), driven by one chain of jobs `f5-w-*` after F3 landed:
- `f5-w-final`: the governing run again, bound hashes first (`15362d53…`, `8e5470d7…`, `9c5d2675…`):
  the same ten comparisons pass with identical numbers (section 3's table).
- `f5-w-ctx` (B1): `plans.sh` at `[models.glm47] context = 100000`, prefill chunk 4,096: **ready**, a
  5,995-token turn prefilled in 4.46 s, 464 attention steps on `ggml.flash_attn_ext.mma_mla`. The
  reviewer's `context = 100000` failed with "mul_mat operands beyond the selected implementation's
  indexing or grid" before the fix.
- `f5-w-tests` (`-L gpu|models|unit`, 106 tests: GlmMla ×10 shapes with the NMSE criterion, GlmGguf,
  GlmChat ×2, `ComponentsTest.Mla*` incl. `MlaReadsWholePadsAndMatchesReferenceAtARaggedRead`,
  GgmlExtOpsTest, Muse Glimmer's, ApprovalsModels): 105 pass. **One fails: `ApprovalsModels`**, on
  F3's artifact `322a1546…` (Muse Glimmer), which is not in spark's standing store (it was imported
  elsewhere); GLM's entry is checked in the same test and passed on every earlier tree
  (`f5-o-tests1`), and the artifact's absence is F3's to restore, not mine.
- `f5-w-chat`: the chat route again (thinking returned in `reasoning`; section 9).
- `f5-w-q8b`: `kv_cache_encoding = "q8_0"` on GLM: refused at start, as before.
- `f5-w-spn`: one more speed run: prefill 1,864.6 / 1,037.4 tok/s (+23.2% / +19.2% against section 5's
  llama.cpp medians), decode (slope) 45.21 / 35.49 (+3.1% / +2.5%). `f5-w-bt`: one more native batch run:
  48.41 / 67.46 / 85.36 / 93.69 / 102.11 tok/s at C1–C12, the C12 greedy break again (one request).
- The full shared sets on this tree: `f5-w-cpu` (`-LE gpu|models|timing`, CPU `--shared`): **4,000 of 4,000 passed**;
  `f5-w-gpu` (`-L gpu -LE models|timing`): **555 of 555 passed** (one timing test is Disabled, not run).
  An earlier attempt that rounded every layout's context up to 256 failed one test of that CPU set
  (`ComponentsDsv4Test.RoundedIndexerUsesCompletedCountsAndOneFullSelectedMask`) and was reverted
  (section 1); the final fix passed all of it.
- `python3 tools/llmp_boundaries.py`, `llmp_headers.py` and `tools/tests/test_boundaries.py`: `llmp_headers.py` clean; with 576 registered the boundary check has **one problem left, not mine**: main's
  `PrefersVectorDecode128` (F3, `capabilities.cc:1166`, `q.arch < 89`, the Ada compute capability) uses the
  literal 89, which is not in the allowed set, so `llmp_boundaries.py` and `ThisTree` in
  `tools/tests/test_boundaries.py` fail on main itself (`f5-w-hdr`; the other 20 tool tests pass). I did not
  add 89 (it is outside the 576 decision).
  The first run of the boundary check failed with 39 problems, all the literal 576 (the kernel's head
  size, 512 + 64) in `fattn_mma_mla.cu`, `fattn_mma_shape_body.cuh`, `capabilities.cc` and `lower.cc`; the
  orchestrator decided to register 576 in `HARDWARE_AND_ALGORITHM_CONSTANTS` as GGML's compiled
  absorbed-MLA head and to allow the `==`/`!=` comparison for it alone (`COMPILED_HEADS_ABOVE_512`,
  tests in `tools/tests/test_boundaries.py`, run under hostlock); no literal was renamed or disguised.

Earlier-tree results that still stand: the chat-ID check (226 of 226, `f5-o-chatids`), and the
speed, concurrency, swap, long-context, memory and contamination runs of sections 5–8 on
`2d0aa2a7…` (the final tree's single speed and batch repeats above agree with them).

## Not done

No `BACKLOG` file exists in the tree (F4's and F2's reports use the word the same way, and
`docs/model-support.md` records an owed item "here and in the F2 report"); the items marked
BACKLOG are for the orchestrator to carry there.

- **The MTP head** (BACKLOG). unsloth's GGUF has none (section 1); GLM-4.7's drafter belongs to
  P2d and needs a source (a GGUF that keeps the NextN block, or the checkpoint). The trunk side is
  done (slice fill1, 2026-11-12): `DeepSeek2Mapping` carries `trailing_layers_key =
  "nextn_predict_layers"`, and `GlmGgufModelsTest.TrailingNextnBlockIsLeftOutOfTheTrunk` adds the
  key to the archived file, its last block standing in for a head and marked as one by a renamed
  `blk.46.nextn.eh_proj.weight`: 46 layers, every `blk.46.` tensor left out; the unmarked block
  (a trailing layer must hold a `nextn.{eh_proj,enorm,hnorm}` tensor), a count of 47 and a
  stray `blk.47` are refused. The refusal this slice first met (`blk.46.attn_norm.weight`,
  "tensor has no mapping role or declared ignorable pattern", job `f5-tests6`) does not
  reproduce: the trailing-layer code F5 exercised (F2's `IgnoredTensor` branch, the `Bound`
  count) is unchanged since F5 but for formatting (`76186b9d`), and the attempt's code and job
  log were never committed and are gone, so its cause is not known; the likeliest is a test
  that added the key without the bound or metadata order the importer needs.
- **A router-id export** (BACKLOG): the expert ids a layer chose are not a step output, so the
  C12 hypothesis (section 6) cannot be shown. A debug output of the `ffn.moe` top-k ids per layer,
  or llama.cpp's eval callback on `ffn_moe_topk`, would settle it.
- **Archiving more of the family** (BACKLOG, review N4): only Q8_0 is archived and it exercises one
  weight format (section 10); the owner should archive at least one K-quant and `MXFP4_MOE` of
  `unsloth/GLM-4.7-Flash-GGUF@0d32489e`, and `zai-org/GLM-4.7-Flash` for a transformers gate.
- **Other quantizations and the BF16 checkpoint** (section 10): not archived, not run.
- **KV-cache quantization.** `kv_cache_encoding = "q8_0"` on GLM was run (jobs `f5-s-q8`, then `f5-w-q8b` on the final tree,
  `plans.sh` with `PLANS_EXTRA`): the runtime **refuses to start**, "measuring a step: planning a
  step (pattern): a decomposition at node 51: convert: casts a dense tensor to a dense encoding".
  That is not B1's span wall: the step's planner refuses a `convert` node (51) that casts a dense
  tensor to a dense encoding (the quantized cache's store); not investigated, and the recipe takes
  F16 K/V only anyway. Recorded as an honest refusal, not fixed here. Since slice fill1 the refusal
  comes at configuration with its reason: `attention.mla` refuses `kv_encoding` q8_0 on the latent
  cache ("quantized KV (kv_encoding q8_0) is not implemented for the latent cache; use f16"); the
  planning refusal above is the only evidence of the mechanism.
- **The discrete NVIDIA GPU** (`gpu-discrete`, sm_86): not run; `ChooseMlaTile` carries upstream's
  rules for it, untested here.
- **Ratios other than 20.** The capability admits 20 query heads over one KV head only (review
  S1); other MLA ratios (DeepSeek-V2/V3's 128, Kimi's) keep the decomposed form until they have
  shapes.

## Files

- [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json): the governing bounds, written from the reference's variance before any scoring native run; [prereg.json](prereg.json): the rules.
- [env.sh](env.sh), [gate.sh](gate.sh), [refvar.sh](refvar.sh), [plans.sh](plans.sh), [nsys.sh](nsys.sh), [memory.sh](memory.sh): this family's inputs and drivers over F1's scripts; [contamination.py](contamination.py), [greedy_rule.py](greedy_rule.py), [summarize.py](summarize.py), [chat_smoke.py](chat_smoke.py), [chat_ids.py](chat_ids.py), [chat_ids.sh](chat_ids.sh).
- [golden/](golden/): transformers' renderings of the template ([tools/reference/glm_chat_golden.py](../../../tools/reference/glm_chat_golden.py), `.sh`).
- Tests: `tests/unit/glm_models_test.cc`, `glm_chat_test.cc`, `glm_mla_gpu_test.cc`.

Raw outputs stay on `spark` under `~/.local/share/llmp/m35-f5/` (`qg/` for the dumps and reports, `sp-*`, `bt-*`, `swap1/`, `long-*`, `mem1-*`, `nsys-*`, `chatids*`, `chat1/`), outside Git.
