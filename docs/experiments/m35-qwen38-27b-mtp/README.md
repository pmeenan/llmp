<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Qwen3.8-27B MTP drafter: the D-gate (M3.5 slice P2a, 2026-11-04)

The NextN (MTP) drafter of the dense hybrid Qwen3.8-27B, from ggml-org's
`mtp-Qwen3.8-27B-Q4_0.gguf`, composed onto the F1 target
([Qwen3.8-27B Q4_K_M](../m35-qwen38-27b/README.md), v1 `9bdf990c…`) on the
shared components, against llama.cpp's own MTP speculation
(`--spec-type draft-mtp`) on the same GGUFs and Spark.

**Verdict: the D-gate passes, and speculation with this drafter is adopted
as the pair's default** (prereg.json's rule).

| D-gate step | Result |
| --- | --- |
| (1) Speculative output equals plain greedy | **PASS**: 36/36 speculative requests (C1, C2, C4; eight corpus and four agentic prompts, 128 tokens) equal the plain C1 run or part first at a near tie (17 equal, 19 near ties, every plain margin ≤ 0.087 nats against the 0.5-nat rule). Plain decoding parts from itself as often (C2/C4 against C1: 16 near ties), as llama.cpp's own speculation does against its plain run (18) |
| (2) Draft logits, teacher-forced on real target hidden states | **PASS** both phases against bounds set from llama.cpp's own variance before the first native run: short PPL −0.07%, mean \|ΔNLL\| 0.0418 (≤ 0.0536), 0 hard; depth (9,214 targets) PPL +0.009%, mean \|ΔNLL\| 0.0508 (≤ 0.0646), 1 hard (≤ 9) |
| (3) Acceptance per depth and decode gain against llama.cpp | Depth 1 / 2: 0.78 / 0.55 against llama.cpp's 0.76 / 0.53 (C1, adaptive depth); at fixed depth 3, 0.78 / 0.54 / 0.36 against 0.76 / 0.53 / 0.37. Speculative decode 22.5 / 39.1 / 52.5 tok/s at C1 / C2 / C4, 1.96× / 1.91× / 1.39× llmpalooza's plain decode on the same binary, against llama.cpp's 24.1 / 32.1 / 57.1 (−6.6% / +21.7% / −8.1%: inside D-085's 10%) |
| (4) Approval and docs | `mtp-qwen3.8-27b-q4_0` in `approvals.cc` (target `qwen3.8-27b-q4_k_m`), v1 `249435ec…` in `v1-ids.json` with the pair `qwen38-27b+mtp`; model-support, plan, record and CHANGELOG |

## Inputs and pins

| Item | Identity |
| --- | --- |
| Drafter | `ggml-org/Qwen3.8-27B-GGUF@71bc7b627595dc8a91039addd9c791ae548d6747`, `mtp-Qwen3.8-27B-Q4_0.gguf`, 1,680,271,776 bytes, SHA-256 `c5be331f82fb61f5304adfa00ccd60c6743c8ce52255d66fa863446231d49ba4` (archive manifest; staged to `spark-b` with `tools/stage-model`, hashed while copying, and rehashed by `mtp.sh reference`) |
| Why Q4_0 | The revision holds the drafter as BF16, Q8_0 and Q4_0. llama.cpp's own pairing (`common/download.cpp` `find_best_sibling` at the pin: the `mtp-` sibling with the quantization bits closest to the model's) gives Q4_0 for a Q4_K_M target, so the reference's usage is Q4_0 |
| Target | F1's: `Qwen3.8-27B-Q4_K_M.gguf`, v1 `9bdf990c405a8b7bbef3fe2074320265a269665161efabdaf90f37cfda8a40e6` (approval `qwen3.8-27b-q4_k_m`) |
| Reference | llama.cpp v0.6.0, source `d81235049384534c167caea52b85a694f6103d14` (b11429), image `llmp-llamacpp-reference:20261103` (`sha256:026eefe0…f0044b`). It supports this drafter: `src/models/qwen35.cpp` builds `graph_mtp` for `qwen35` (one NextN block, asserted), and `common/speculative.cpp`'s `common_speculative_impl_draft_mtp` drives it |
| Reference dumper | [`tools/reference/mtp_logits.cc`](../../../tools/reference/mtp_logits.cc) (moved there from this directory unchanged, SHA-256 `cd044868…a5dd9`, so the golden generator builds it too), built by `mtp.sh compile` with the pinned SDK's Clang against the image's captured headers and libraries, run inside the image through `tools/reference/logits.py llamacpp` |
| Native dumper | [`benchmarks/mtp_teacher_forced.cc`](../../../benchmarks/mtp_teacher_forced.cc) (`llmp_mtp_teacher_forced`) over [`tests/support/mtp_teacher_forced.h`](../../../tests/support/mtp_teacher_forced.h), on serving's component build |
| IDs | F1's (the GGUF tokenizer's, no BOS): short = the first 1,024, depth = the first 9,216 |
| Host | `spark-b`, GB10, every model run a `spark-job --gpu` job |

## The drafter

llama.cpp converts the checkpoint's MTP block with `convert_hf_to_gguf.py
--mtp` into a file of `general.architecture = qwen35` that repeats the
trunk's metadata (`block_count` 65, `nextn_predict_layers` 1) and holds the
one NextN block as `blk.64.*`, beside copies of the token table, the head and
the final norm (18 tensors). Its graph (`llama_model_qwen35::graph_mtp`), for
the row of token t at position p and the target's final-norm output h of
position p − 1:

1. x = `eh_proj`([`enorm`(embed(t)); `hnorm`(h)]) (RMS norms; one 10,240 →
   5,120 product);
2. one gated full-attention block, the target's full-attention layer form
   (Q with its sigmoid gate, QK norms, partial M-RoPE over 64 of 256 dims,
   its own K/V cache), then the dense SiLU FFN, both pre-norm;
3. `shared_head_norm`, then the drafter file's own head.

A further draft takes the previous pass's token and its own
`shared_head_norm` output as h (llama.cpp's `h_nextn` of the drafter). The
target's h of every row reaches the drafter through the target's unmasked
nextn embeddings.

**The mapping** (`qwen35-mtp`, `src/spec/mappings/qwen35.cc`) composes it from
shared components onto a `qwen35` target, selected by naming the component
(`llmp import --component mtp --target 9bdf990c…`):

- `embedding.mtp` in its new **joined** form (`src/components/ple.cc`): a
  stage of one stream, both inputs RMS-normed, joined and projected by one
  matrix; its state is the feature tap of every row
  (`CellRule::kPerRow`), which the target's steps write;
- `attention.dense` and `ffn.glu` with the target mapping's full-attention
  and FFN parameters;
- `norm.rms` (shared_head_norm) whose output is also the drafter's next
  feature (the new `features` flag, `src/components/blocks.cc`);
- `head.linear` over the drafter's own head, every row an output.

The target writes the tap from its final norm, every row
(`TapPoint::kPostFinalNorm` with a per-row reader: `src/components/step.cc`
runs the final norm over every row of every step that has such a reader,
with or without a head, and does not narrow the rows before it).

**Import.** Two declarative mapping features, both new:
`Mapping::source_layers_key` (`block_count`: the stage's
`nextn_predict_layers` layers are the source's last, named from 0) and
`TensorAlias::stage_layer` (`blk.<n>.nextn.enorm.weight` and the other
stage-level NextN tensors, named without the layer). The file's
`output_norm.weight` (the target's norm, copied; graph_mtp reads
`shared_head_norm`) is not imported. A total that does not hold the block,
more than one block, or a drafter tensor llama.cpp would prefer when present
(`nextn.embed_tokens`, `nextn.shared_head_head`) is refused. The archive path
of `llmp import --component mtp` also read an indexed drafter's file list for
a GGUF drafter (`src/cli/import.cc`), which aborted; it reads the plan's
source files now.

**Catch-up.** The engine's MTP catch-up (`engine/decoding.cc`) runs the
drafter over the committed rows from position 1: position 0 has no target
feature. llama.cpp decodes the drafter's row 0 with a zero feature
(`pending_h`'s initial zeros), so its drafter K/V holds that row; the
reference's `--skip-first 1` variant measures the difference (section 2).

## 1. Import

`llmp import …/mtp-Qwen3.8-27B-Q4_0.gguf --store … --component mtp --target
9bdf990c…` (job `p2a-import6`) published **`249435ec45bb59e62d19ff2b3e282c5f0c587590ec5ae1e258f32b63f6921588`**:
17 tensors (Q4_0 matrices, F32 norms, in their source encodings; the
converter's `norm.plus_one` fold recorded, no importer fold), the composed
spec SHA-256 `47f91d38…26bd` (the approval's pin). The earlier attempts,
each refused or replaced:

- `p2a-import1`–`3`: the mapping as first written was refused by the
  importer's table validation (a list rule's key it did not select; stage
  tensors spelled with a layer field), then the FFN norm's llama.cpp
  spelling (`post_attention_norm`) had no alias;
- `p2a-import4`: the archive path's abort above (`plan->parts()` of a GGUF
  drafter), fixed in `src/cli/import.cc`;
- `p2a-import5` published `df0ffed6…` with the head reading every row; a
  draft pass's catch-up runs several rows and proposes from the last, which
  the head refused (`p2a-nat-tf3`), so the head gathers its output rows
  (the default) and `p2a-import6` replaced it.

`Qwen38DenseGgufModelsTest.TheMtpDrafterImportsOntoItsTarget`
(`tests/unit/import_mlx_normalize_test.cc`) checks the canonical names, the
composed stage, the target's tap, `ValidateSpec`, the approval's pins and
three refusals (a total that does not hold the block, a total below the
stage's layers, two NextN blocks).

## 2. Draft logits on real target hidden states, teacher-forced

Each engine runs its own target over the IDs and feeds its drafter, row by
row, the target's final-norm output of the row before; the drafter's logits
of row q score ID q + 1, over the full 248,320-entry row in float64
(positions 2 onward: 1,022 targets short, 9,214 depth). The reference is
[`mtp_logits.cc`](../../../tools/reference/mtp_logits.cc) in the pinned image, through
`logits.py llamacpp` (512-row batches, flash attention on, F16 K/V); the
native side is [`llmp_mtp_teacher_forced`](../../../benchmarks/mtp_teacher_forced.cc)
on serving's component build (128-row target chunks, each followed by the
drafter's step over the same positions), wrapped by `mtp.sh native`.
Comparison is R0's `logits.py compare` (two-way 0.5-nat near-tie rule).

**The reference's own variance, measured first** (job `p2a-ref-short`,
`p2a-ref-depth`; the governing dump against each other geometry; bounds
files [measure-short.json](measure-short.json) and
[measure-depth.json](measure-depth.json) only count targets):

| Phase | Against the governing 512-row, FA-on dump | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| | Near ties | Hard | Top-20 overlap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | 64-row batches | −0.085% | 0.04283 | 0.652 | 16 | 0 | 0.970 |
| Short | 2,048-row batches | −0.089% | 0.04219 | 0.430 | 18 | 0 | 0.972 |
| Short | flash attention off | −0.160% | 0.03774 | 0.415 | 15 | 0 | 0.972 |
| Short | row 0 not decoded (`--skip-first 1`) | +0.054% | 0.00896 | 0.062 | 7 | 0 | 0.993 |
| Depth | 64-row batches | −0.149% | 0.05168 | 1.860 | 230 | 3 | 0.967 |
| Depth | 2,048-row batches | −0.064% | 0.05025 | 1.238 | 257 | 1 | 0.967 |
| Depth | flash attention off | +0.040% | 0.05029 | 2.375 | 250 | 1 | 0.968 |
| Depth | row 0 not decoded | +0.016% | 0.01011 | 0.084 | 53 | 0 | 0.993 |

The reference's draft perplexity is 10.040 (short) and 13.418 (depth); the
target's own is 6.92 and 8.71 (F1). Leaving the drafter's row 0 undecoded
moves the draft logits far less than any batch or attention geometry does,
so llmpalooza's catch-up from position 1 is not a measurable difference.

**Bounds** (written after those runs and before any native run, by
[prereg.json](prereg.json)'s derivation; SHA-256 below):
[bounds-short.json](bounds-short.json) (hard ≤ 1, mean |ΔNLL| ≤ 0.0536,
|PPL change| ≤ 2%) and [bounds-depth.json](bounds-depth.json) (hard ≤ 9,
mean |ΔNLL| ≤ 0.0646, |PPL change| ≤ 2%).

**Native against the reference** (job `p2a-nat-tf6`; the earlier attempts
failed before any score: `p2a-nat-tf1` read no IDs (the harness's own
input check), `p2a-nat-tf3` hit the head refusal above, `p2a-nat-tf5` the
runner's host staging, which the harness now sizes with its own steps as
setup shapes; its first step printed
the bounds' SHA-256: `bounds-short.json` `5abbdf59…8c37c6`,
`bounds-depth.json` `f03a974b…0cba`, `prereg.json` `b79689cf…3101`;
`llmp_mtp_teacher_forced` `084145d2…4880`, drafter v1 `249435ec…`):

| Phase | Targets | Native PPL | Reference PPL | PPL change | Mean \|ΔNLL\| | Max \|ΔNLL\| (position) | Top-1 agreement | Near ties | Hard | Top-20 overlap | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 1,022 | 10.0325 | 10.0397 | −0.072% | 0.04180 | 0.374 (575) | 97.95% | 21 | 0 (≤ 1) | 0.970 | **PASS** |
| Depth | 9,214 | 13.4192 | 13.4180 | +0.009% | 0.05077 | 1.430 (2,742) | 97.08% | 268 | 1 (≤ 9) | 0.967 | **PASS** |

The one hard mismatch (depth, position 8,044: native 16, reference 19) is a
near tie on the reference's side (0.044 nats) and just over the rule on
native's (0.520). Every native figure sits inside the reference's own spread
across its geometries (mean |ΔNLL| 0.0377–0.0428 short, 0.0503–0.0517 depth;
the worst depth position, 2,742, is the reference's own worst against its
64-row and flash-off runs).

## 3. Speculative output against plain greedy, acceptance and decode gain

**Prompts** ([spec.py](spec.py) `prompts`, job `p2a-prompts`;
`spec-prompts.json` SHA-256 `14f1db64…3b0d2`, on `spark-b`): eight 1,024-ID
windows of F1's IDs (bench.py's stride 1,531) and the four agentic
transcripts of [m35-dspark-confidence-budget](../m35-dspark-confidence-budget/agentic_prompts.json)
(tool-using coding-agent conversations), rendered by llama-server's
`/apply-template` from the GGUF's template and tokenized by its `/tokenize`
(2,326–3,163 IDs). Both engines run the same IDs.

**Method** (`spec.py run`): per cell C (1, 2, 4), every prompt once, C
released together; a 1-token group and a 128-token greedy group (top-2 log
probabilities); aggregate decode = Σ(tokens − 1) / (wall of the 128-token
group − wall of a cold 1-token group). llama.cpp runs with
`cache_prompt: false`; llmpalooza's literal completions reuse no prompt
state (every request's `cached_tokens` is 0, recorded), so both of its
1-token groups are cold. 1,492 decode tokens a cell on both engines (some
requests end at EOS). Engines: `llmp-runtime` with production defaults but
context 16,384, four slots and F16 K/V (`spec.py serve`; speculation with
the drafter: `draft_rows` 3, adaptive depth, the runtime's defaults);
llama-server of the pinned image (`mtp.sh llama`: all layers on the GPU,
flash attention, F16 K/V, four sequences; speculative: `-md
mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3`, its
default three drafts).

**Deviation from prereg.json (disclosed).** prereg.json registered "three
drafts a verify on both engines (llmpalooza `draft_rows` = 3)". With
`draft_rows` 3 the runtime's MTP drafting is *adaptive*
(`execution/adaptive_depth.h`: it chooses two or three drafts a verify from
measured acceptance and its depth cost), so the default runs judged two
drafts in about half their verifies, and their per-depth acceptance is
conditioned differently from llama.cpp's always-three. The runtime has no
fixed-depth setting below 8, so the like-for-like run (`p2a-nat-depth3`, C1)
sets `depth_cost_ratio = 0.01`: three drafts then cost almost nothing against
two, the adaptive choice stays at three, and only its periodic probes at two
remain (83 of 568 verifies). Its acceptance is also read over the
three-draft verifies alone ("full"), which is llama.cpp's reading. The speed
and adoption rule are unaffected (they measure the default).

**Acceptance per depth** (the share of verifies whose first d drafts were
all kept). llama.cpp's from its `/metrics` counters (accepted tokens per
draft position over verification steps; it always drafts three).
llmpalooza's from the runtime's draft-calibration diagnostic
(`LLMP_DIAGNOSTIC_DRAFT_CALIBRATION`), which now records a drafter without
confidences too (its judged and accepted counts, `judged` in the record).
"Depth d" divides by the verifies that judged d or more; "full" by the
three-draft verifies alone.

| Cell | Engine (job) | Verifies (2 / 3 drafts) | Depth 1 | Depth 2 | Depth 3 | Full: 1 / 2 / 3 | Accepted a verify | Decode tok/s |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| C1 | llmpalooza, fixed depth 3 (`p2a-nat-depth3`) | 568 (83 / 485) | 0.769 | 0.540 | 0.361 | 0.777 / 0.540 / 0.361 | 1.62 | 23.35 |
| C1 | llmpalooza, default adaptive (`p2a-nat-spec5`) | 605 (346 / 259) | 0.779 | 0.549 | 0.305 | — | 1.46 | 22.48 |
| C1 | llama.cpp (`p2a-llama-spec1`) | 560 (0 / 560) | 0.759 | 0.532 | 0.368 | 0.759 / 0.532 / 0.368 | 1.66 | 24.07 |
| C2 | llmpalooza, default | 597 (343 / 254) | 0.767 | 0.558 | 0.406 | — | 1.50 | 39.12 |
| C2 | llama.cpp | 568 (0 / 568) | 0.745 | 0.530 | 0.349 | 0.745 / 0.530 / 0.349 | 1.62 | 32.15 |
| C4 | llmpalooza, default | 597 (280 / 317) | 0.750 | 0.539 | 0.391 | — | 1.50 | 52.50 |
| C4 | llama.cpp | 554 (0 / 554) | 0.767 | 0.549 | 0.372 | 0.767 / 0.549 / 0.372 | 1.69 | 57.15 |

At a fixed three drafts the drafter's acceptance is llama.cpp's within two
points at every depth (0.777 / 0.540 / 0.361 against 0.759 / 0.532 / 0.368),
and its C1 decode is 23.35 tok/s, −3.0% against llama.cpp's, faster than
the adaptive default's 22.48 on these prompts. The adaptive default stops at
two drafts in about half its verifies, so it accepts fewer a verify; its
choice is the runtime's general MTP policy and is left as it is here (a
recorded lead: on this drafter three fixed drafts measured faster).

**Decode on one binary** (tok/s, aggregate; llmpalooza runs `p2a-nat-plain2`
and `p2a-nat-spec5`, both `llmp-runtime` `2142410d…a890a`, the merged final
tree):

| Cell | llmpalooza plain | llmpalooza speculative | Gain | llama.cpp plain (`p2a-llama-plain1`) | llama.cpp speculative (`p2a-llama-spec1`) | Its gain | llmpalooza against llama.cpp, speculative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 11.46 | 22.48 | 1.96× | 11.16 | 24.07 | 2.16× | −6.6% |
| C2 | 20.52 | 39.12 | 1.91× | 15.25 | 32.15 | 2.11× | +21.7% |
| C4 | 37.74 | 52.50 | 1.39× | 31.87 | 57.15 | 1.79× | −8.1% |

The adoption rule (≥ 1.10× at C1, not slower at C2 and C4, the same binary)
holds, so speculation is the pair's default (the runtime's default whenever
the configuration names the drafter). C1 and C4 are inside D-085's 10%
against llama.cpp's speculation. The pre-merge runs gave the same picture:
plain `p2a-nat-plain1` (runtime `0a39444a…`) 11.33 / 20.46 / 37.53, and
speculative `p2a-nat-spec4` (`ec40a096…`) 22.79 / 39.75 / 52.68 and
`p2a-nat-spec3` (`c8428443…`) 22.37 / 38.70 / 52.15.

**Greedy equality** (`spec.py compare`, the 0.5-nat near-tie rule fixed in
prereg.json): every speculative request against the same prompt's plain C1
tokens of the same binary (`p2a-nat-plain2`).

| Comparison | Equal | Near ties (largest plain margin) | Failures |
| --- | ---: | --- | ---: |
| llmpalooza speculative, default (`p2a-nat-spec5`; 36 requests) | 17 | 19 (0.087 nats) | 0 |
| llmpalooza speculative, fixed depth 3 (`p2a-nat-depth3`; 12, C1) | 5 | 7 (0.087 nats) | 0 |
| llmpalooza plain C1/C2/C4 against plain C1 (control; 36) | 20 | 16 | 0 |
| llmpalooza `p2a-nat-spec4` against `p2a-nat-plain1` (pre-merge; 36) | 17 | 19 (0.087 nats) | 0 |
| llama.cpp speculative against its plain C1 (36) | 18 | 18 | 0 |
| llama.cpp plain against its plain C1 (control; 36) | 27 | 9 | 0 |

Every parting is at a top-1/top-2 margin below 0.12 nats in the plain run;
plain batched decoding parts from plain C1 at the same kind of positions.

## 4. The Q8_0 and BF16 drafters

The revision's other two MTP files (`mtp-Qwen3.8-27B-Q8_0.gguf`, 3,164,006,816
bytes, SHA-256 `6447a4e9…309d`; `mtp-Qwen3.8-27B-BF16.gguf`, 5,946,010,016
bytes, `6131b1d2…5fdc`), staged by `p2a-stage2`, import onto the same target
(`p2a-stage2`): Q8_0 v1 `0a701d8c55942cc75d1ae974964933d9f9ee5f24160d5b88b75930158d81572c`,
BF16 v1 `156ef13aeeee9d460698a4fe06426945f89e638f22ca5952885d7e3e1f4c214f`.
Each ran the short teacher-forced D-gate against llama.cpp with that file
(`MTP_QUANT`), bounds written from the reference's own variance first
(`p2a-ref-Q8_0`, `p2a-ref-BF16`; [bounds-short-q8_0.json](bounds-short-q8_0.json)
`4701659a…`, [bounds-short-bf16.json](bounds-short-bf16.json) `115d0bf8…`,
printed by the governed job `p2a-nat-quants`, harness `0ce48d1f…`), and a C1
speculative speed cell on each engine (`p2a-nat-q8bf16`, runtime
`2142410d…`; `p2a-llama-q8bf16`):

| Drafter | Reference variance (worst mean \|ΔNLL\|, hard) | Native PPL change | Mean \|ΔNLL\| (bound) | Hard (bound) | Verdict | C1 decode, llmpalooza / llama.cpp | Depth 1 / 2 / 3, llmpalooza full / llama.cpp |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Q4_0 (`p2a-nat-quants`, final harness) | 0.04283, 0 | −0.072% | 0.0418 (0.0536) | 0 (1) | **PASS** | 22.48 / 24.07 (−6.6%) | see above |
| Q8_0 | 0.04178, 0 | −0.129% | 0.0416 (0.0523) | 0 (1) | **PASS** | 21.37 / 21.56 (−0.9%) | 0.793 / 0.616 / 0.463 against 0.760 / 0.557 / 0.388 |
| BF16 | 0.03568, 0 | −0.179% | 0.0350 (0.0446) | 0 (1) | **PASS** | 19.39 / 18.72 (+3.6%) | 0.788 / 0.610 / 0.448 against 0.759 / 0.554 / 0.388 |

The Q8_0 and BF16 approvals are not added: the pair's approval and the
published pair stay the Q4_0 drafter, llama.cpp's own pairing for this
target. Both other drafters admit, serve and pass the short gate; the depth
(8K) gate, greedy equality, C2/C4 and 230K plain control were later completed
in [P2a-d](../m35-p2a-d/README.md).

The final harness (`0ce48d1f…`, the same arithmetic moved into
`tests/support/mtp_teacher_forced.h`) reran Q4_0's short and depth dumps in
the same job: the same results as `p2a-nat-tf6` to every printed digit
(short −0.0715%, 0.0418; depth +0.0086%, 0.05077, 1 hard; both PASS).

## 5. Long context and 12 slots

Two speculative smokes on the final runtime (`2142410d…`), the Q4_0 pair,
configured at the approval's limits (context 262,144):

| Run | Configuration | Result |
| --- | --- | --- |
| `p2a-nat-long` | 1 slot; one 230,000-ID prompt (F1's 207,836 corpus IDs repeated, `long-prompts.json` `cb310743…`), 16 tokens | Admitted and completed in 469 s (prefill nearly all of it); 4 verifies, all three-draft, 11 of 12 drafts accepted (depth 1 / 2 / 3: 1.00 / 1.00 / 0.75); every emitted token's plain top-1/top-2 margin ≥ 9.6 nats; no refusal, 0 coverage violations |
| `p2a-nat-slots12` | 12 slots, C12, the corpus/agentic prompts, 64 tokens | Admitted and completed in 35.8 s; 320 verifies, acceptance 0.741 / 0.494 / 0.268; every request equals `p2a-nat-plain2`'s C1 tokens or parts at a near tie (5 equal, 7 near ties, 0 failures) |

Not run: a plain control at 230K (so the long smoke shows completion and
acceptance, not greedy equality there), and 12 slots each holding a long
prompt (the 12-slot run fits the configured pool at 262,144 context but its
prompts are short).

## 6. Regression tests

- `ComponentsQwen38Test.TheTargetWritesItsMtpDraftersFinalNormEveryRow`
  (CPU, `tests/unit/components_qwen38_test.cc`): a synthesized qwen35
  target composed with a `qwen35-mtp` drafter writes the post-final-norm
  tap for every row of a headless 16-row chunk, the target alone narrows
  its final norm to one row while the composed target does not, and a
  stage without a final norm is refused. The step builder's two other
  `row_final_tap` conditions (a tap after the step narrowed, a narrowing
  final norm) cannot arise once the narrowing is off, so they are
  invariant checks (`base::Check`), not refusals.
- `Qwen35MtpGoldenGpu.DraftLogitsMatchLlamaCppsWithinItsOwnVariance` (gpu,
  models, `tests/unit/qwen35_mtp_golden_gpu_test.cc`): the published pair,
  teacher-forced on the device (`tests/support/mtp_teacher_forced.h`, the
  harness's own arithmetic), against [golden/mtp_logits.json](golden/mtp_logits.json):
  llama.cpp's draft-mtp logits over 128 of F1's IDs (positions 2..127),
  generated by `tools/reference/qwen35_mtp_golden.sh` in the registered
  `llmp-llamacpp-reference:20261103` image ([provenance](golden/provenance.json)).
  [golden/bounds.json](golden/bounds.json) was written from the
  reference's own variance over the same positions (worst mean |ΔNLL|
  0.05896, 0 hard; bound 0.074 and 1 hard) before the test ran.
  On spark-b (`p2a-gpu2`, `p2a-swap1`): mean |ΔNLL| 0.04993, 0 hard, 2
  near ties, passing. With `ple.cc`'s joined input swapped to `[h; e]`
  (a temporary edit made and reverted on spark-b inside the job; the test
  binary rebuilt to its original SHA-256 `a5a4a3cd…`) it fails: mean
  |ΔNLL| 10.79, 126 of 126 rows hard.

## Binaries and runs

| Run | Binary (SHA-256) | Final tree? |
| --- | --- | --- |
| `p2a-nat-plain2`, `p2a-nat-spec5`, `p2a-nat-depth3`, `p2a-nat-q8bf16`, `p2a-nat-slots12`, `p2a-nat-long` | `llmp-runtime` `2142410d…a890a`, built from the merged tree (main `fde94c69` plus this slice, review fixes included) | yes |
| `p2a-nat-quants` (draft logits, all three drafters) | `llmp_mtp_teacher_forced` `0ce48d1f…fbf0d`, the same tree | yes |
| `p2a-nat-tf6` (draft logits, first pass) | `llmp_mtp_teacher_forced` `084145d2…4880` | no (pre-review; `p2a-nat-quants` reproduces it to every printed digit) |
| `p2a-nat-spec4`, `p2a-nat-plain1` (first pass) | `llmp-runtime` `ec40a096…7a60`, `0a39444a…4673` | no (pre-review, two binaries; superseded by the rows above) |
| `p2a-ref-*`, `p2a-llama-*` | `mtp_logits` `8c9cb04b…c8d6` (source `cd044868…a5dd9`); the pinned image | — |

## Files

- [`tools/reference/mtp_logits.cc`](../../../tools/reference/mtp_logits.cc): llama.cpp's teacher-forced MTP draft
  logits (the reference dumper); [`tools/reference/qwen35_mtp_golden.{py,sh}`](../../../tools/reference/qwen35_mtp_golden.py):
  the golden generator; [`tests/support/mtp_teacher_forced.h`](../../../tests/support/mtp_teacher_forced.h):
  the teacher-forced native run shared by the harness and the golden test.
- [golden/](golden/): the committed llama.cpp golden, its provenance and bounds.
- [mtp.sh](mtp.sh): compile, prompts, reference, native, llama-server and
  compare.
- [spec.py](spec.py): prompts, the speculative runs (both engines), the
  native serve wrapper and the greedy comparison.
- [prereg.json](prereg.json), [bounds-short.json](bounds-short.json),
  [bounds-short-q8_0.json](bounds-short-q8_0.json), [bounds-short-bf16.json](bounds-short-bf16.json),
  [bounds-depth.json](bounds-depth.json), [measure-short.json](measure-short.json),
  [measure-depth.json](measure-depth.json).
- Raw dumps, run JSON and logs stay on `spark-b` under
  `~/.local/share/llmp/m35-p2a/` (not in the repository).
