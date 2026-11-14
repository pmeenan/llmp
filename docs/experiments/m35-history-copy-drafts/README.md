<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# History-copy drafts: no gain beside a drafter; a default speed-up without one (M3.5 slices S3, 2026-11-04, and S3g, 2026-11-05)

**Results.**
1. *With a drafter (Qwen3.8-27B + MTP): negative.* Substituted for the MTP
   token, history copies measure 0.97 to 1.00 of MTP's decode at C1/C2/C4
   (section 2). Not wired.
2. *Without a drafter: a large speed gain on the dense decoders, on by
   default for the measured class.* A drafterless model that speculates from
   copies of its own history (`history_rows`) decodes **2.26 times plain on
   Llama 3.2 1B and 2.10 times on Qwen2.5 0.5B** (7 rows, geomean over
   C1/C2/C4), output equal to plain except at the engine's own verify noise
   (section 4). The re-measured uncached-prefill rule passes on both models
   (v4, section 5), so `history_rows = 7` is the default for exactly the
   qualified class: the `llama` and `qwen2` mappings, **head size 64, GGUF**.
3. *Gemma 3 4B: qualified on quality and on by default* (slice S3g,
   section 10). It failed the near-tie rule (output parts from plain at
   margins up to 2.7 nats even with a 2-row verify), but that rule measured
   agreement with llmpalooza's own decode, which no GGML backend can meet on
   Gemma ([VQ](../m35-vq-verify-equivalence/README.md)). Gated instead on
   quality against llama.cpp's one-row forward within llama.cpp's own batch
   sensitivity, it passes every criterion, and 7 rows decode **2.29 times
   plain** (geomean over C1/C2/C4) with uncached prefill within 0.3%, so
   `history_rows = 7` is its default (GGUF, head size 256). *Gemma 4 26B-A4B
   and 31B without their assistant*: failed the first pre-registration by one
   hard choice whose bound had no noise term; re-registered with a doubled
   sample and a 2σ bootstrap term, both pass every criterion and decode 1.46
   and 1.76 times plain, so `history_rows = 7` is the default there too (head
   sizes 256 and 512, GGUF). Every other unmeasured recipe or head size refuses
   the setting (section 5).
4. The prompt-only `Branch::history()` fallback is removed (section 7).

**Measured, exactly:** Llama 3.2 1B Instruct Q4_K_M (GGUF, head size 64),
Qwen2.5 0.5B Instruct FP16 (GGUF, head size 64), Gemma 3 4B QAT Q4_0 (GGUF,
head size 256) and Gemma 4 26B-A4B UD-Q4_K_M and 31B UD-Q4_K_XL (GGUF, head
sizes 256 and 512; section 10). Not measured, hence refused or off: head size 128
(Llama 3.x 8B and up, Qwen2.5 7B and up), `mistral`, EXL3 and safetensors
containers, other quantizations (K-quant kernels differ), recurrent-state and
MoE models (Gemma 4 26B-A4B's MoE aside), Gemma 2.

## Inputs

- [`corpus.json`](corpus.json), built by [`make_corpus.py`](make_corpus.py):
  60 multi-turn coding-agent transcripts (system prompt, task, `read_file` /
  `grep` / `run_tests` calls with results, a final "answer now" turn) over 15
  of this repository's own Apache-2.0 sources at `1cfe37a2`; seven task
  categories, the copy-heavy ones (edit, diff, quote, port, tests) and
  prose-heavy controls (explain, review). No user prompt or log.
- Models, on `spark` (GB10): Qwen3.8-27B Q4_K_M + MTP Q4_0 (v1 `9bdf990c…` /
  `249435ec…`) and Gemma 3 4B QAT Q4_0 (v1 `e6174d3a…`, imported from
  `ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d0`; no drafter) and Llama 3.2 1B
  Instruct Q4_K_M (v1 `522a36e6…`, `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c`;
  no drafter).
- [`run.py`](run.py) drives the runtime; `capture` records prompt + greedy
  generated token IDs (literal completions with echo and token-ID logprobs);
  `bench` streams the chat route at C1/C2/C4.

## 1. Acceptance of history-copy proposals (replay of greedy transcripts)

`llmp_history_copy_replay` (`benchmarks/history_copy_replay.cc`) replays
`ProposeHistoryCopyDrafts` over the captured tokens; under greedy a proposal is
accepted exactly when it equals the model's token, so the replay is exact. It
cross-checks itself against `EvaluateHistoryCopyTranscript`. 320 new tokens per
transcript, suffix 4 to 8 tokens, window 4,096 (since replaced by HDraft-b's whole-context index). "Tokens/step" is committed
tokens per verify with proposals alone and ignores the verify's cost.

| Model | Width | Overall coverage | Accept rate | Accepted per proposing step | Tokens/step | edit / port / explain tokens/step |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.8-27B | 3 | 20.3% | 80.6% | 2.42 | 1.49 | 2.47 / 2.19 / 1.02 |
| Qwen3.8-27B | 7 | 13.7% | 64.9% | 4.53 | 1.62 | 3.27 / 2.71 / 1.02 |
| Gemma 3 4B | 3 | 25.1% | 80.5% | 2.41 | 1.60 | 3.18 / 2.20 / 1.03 |
| Gemma 3 4B | 7 | 17.1% | 65.4% | 4.56 | 1.78 | 5.02 / 2.75 / 1.03 |

Suffix length trades coverage for precision (Qwen, width 3): suffix 2, 3, 4, 6
give coverage 37.4, 25.5, 20.3, 15.8% and accept rates 58.3, 72.6, 80.6, 87.1%.
By category the proposals are strong where the answer quotes the context (edit,
port: 89 to 95% accepted) and useless on prose (explain: 22 to 32%). Full
per-category tables: `llmp_history_copy_replay TRANSCRIPTS --widths=3,7`.

## 2. End to end on Qwen3.8-27B + MTP

Pre-registered in [`prereg.json`](prereg.json) (SHA-256 `dd0e4868…8137`) and
[`prereg_variants.json`](prereg_variants.json) (`af7a72e6…70fc`), each printed
first in the job logs. 8 corpus prompts, 192 tokens, greedy, streamed, context
8,192, aggregate decode tokens/s (mean per-request rate times width; prefixes
were already cached, `cached_tokens` 1611 of 1616). Jobs `s3-mtp`, `s3-hist`,
`s3-mtp_b`, `s3-plain` ran the tree before the merge of main `81991e80`
(runtime `ed637e1c…`); `s3-mtp_c`, `s3-hist4`, `s3-hist8` ran the merged tree
(runtime `21dd22e8…`). Four first attempts failed before any measurement (the
literal route does not stream) and were rerun on the chat route.

| Arm | C1 | C2 | C4 |
| --- | ---: | ---: | ---: |
| plain | 11.42 | 20.56 | 36.16 |
| mtp / mtp_b / mtp_c | 30.14 / 30.17 / 30.07 | 50.09 / 49.86 / 49.90 | 58.19 / 58.11 / 59.31 |
| history, suffix >= 4 (`hist`; `hist4` merged tree) | 29.46; 29.49 | 48.47; 48.46 | 58.02; 57.22 |
| history, suffix >= 8 (`hist8`) | 30.21 | 49.64 | 58.57 |

MTP is 2.64 / 2.44 / 1.61 times plain. Self-variance of the mtp arm
(`mtp_b/mtp`): 1.0008 / 0.9954 / 0.9987 (the largest band N = 0.46%; `mtp_c`
differs by up to 1.9% at C4, a wider band than the pre-registered one).

| Ratio to the adjacent mtp arm | C1 | C2 | C4 | Greedy text differences (of 8) |
| --- | ---: | ---: | ---: | --- |
| `hist` / `mtp` | 0.9776 | 0.9677 | 0.9972 | 0 / 1 / 1 |
| `hist4` / `mtp_c` | 0.9809 | 0.9710 | 0.9649 | 0 / 1 / 1 |
| `hist8` / `mtp_c` | 1.0047 | 0.9946 | 0.9876 | 0 / 0 / 0 |

**Adoption rule** (geometric mean of the ratios >= 1.05, none below 0.98, text
differences within the mtp self-comparison + 2): **not met** by any arm. Geomean
`hist` 0.981, `hist4` 0.972, `hist8` 0.996.

Why: the corrected counters (`hist4`, 4,000 or so drafted tokens) show history
had a candidate for 1,299 drafter positions, but it differed from the MTP
token at only 160; of those 160 history tokens the target accepted 10 (6%).
Where the history copy and MTP agree, the copy adds nothing; where they
disagree, MTP is nearly always right (it sees the target's hidden state),
and the substitution costs verify rows and acceptance (84.0% accepted
drafts for mtp, 80.1% for `hist4`). Suffix 8 substitutes at 74 positions
and accepted 6; it is neutral.

## 3. Drafterless, end to end (the shared decode path, `history_rows`)

Built: `DecodingMode::history_depth` (verify rows come from a configured depth,
not a drafter's) and `DecodingPolicy::history_propose` over the engine's
`DecodeWork::history` (every token through the anchor, generated ones too),
`src/engine/decoding.{h,cc}`; `Llm` proposes from it for greedy requests only
and speculates a unit when its history proposes something
(`Llm::SpeculatesFrom`, `src/runtime/llm_execution.cc`), so a step with no
match is an ordinary graph-captured decode. In a wave of both kinds the
non-proposing units verify their anchor alone beside the proposing ones (one
verify wave; section 6). The model setting `history_rows`
(`src/runtime/model_settings.cc`, `component_build.cc`) is refused unless the
recipe marks its verify qualified. No per-family code.

**Round 1** (`prereg_drafterless.json`, SHA-256 `f0867f76…ef43a`; Gemma 3 4B
QAT and Llama 3.2 1B, an earlier tree with the two-wave form; chat route, 8
corpus prompts, 192 tokens, aggregate decode tok/s):

| Model / arm | C1 | C2 | C4 | Geomean over plain |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 plain / plain_b | 79.67 / 78.88 | 143.46 / 141.12 | 161.20 / 157.58 | |
| Gemma 3 `history_rows=3` / `7` | 143.83 / 193.73 | 166.99 / 195.89 | 202.72 / 246.63 | 1.383 / 1.719 |
| Llama 3.2 1B plain / plain_b | 238.27 / 234.14 | 324.11 / 328.22 | 570.23 / 577.51 | |
| Llama 3.2 1B `history_rows=3` / `7` | 490.54 / 650.90 | 569.28 / 697.50 | 705.33 / 926.55 | 1.648 / 2.122 |

**Round 2, the final tree** (`prereg_drafterless_v3.json`, SHA-256
`9e235f4c…c8846`, printed first in every `s3-v3-*` job log; Llama 3.2 1B and
Qwen2.5 0.5B FP16; the runtime sha is in the logs):

| Model / arm | C1 | C2 | C4 | Geomean over plain |
| --- | ---: | ---: | ---: | ---: |
| Llama plain / plain_b | 235.9 / 237.8 | 322.1 / 330.4 | 569.8 / 559.8 | |
| Llama `history_rows=3` | 485.0 | 690.3 | 892.8 | 1.904 |
| Llama `history_rows=7` | 643.6 | 759.0 | 1023.5 | 2.260 |
| Llama 7 rows, two-wave form (`LLMP_DIAGNOSTIC_HISTORY_SPLIT`) | 640.1 | 687.1 | 934.2 | 2.117 |
| Qwen2.5 plain / plain_b | 209.2 / 209.4 | 320.6 / 314.8 | 490.1 / 455.9 | |
| Qwen2.5 `history_rows=3` | 425.5 | 570.4 | 686.6 | 1.718 |
| Qwen2.5 `history_rows=7` | 555.4 | 744.3 | 738.9 | 2.103 |
| Qwen2.5 7 rows, two-wave form | 565.9 | 634.7 | 667.2 | 1.939 |

Rules (1) and (2) pass for every arm. Self-variance (plain_b/plain): at most
2.6% (Llama), 7.0% (Qwen2.5, at C4). Drafted/accepted: Llama 7 rows 2,657 /
2,180, Qwen2.5 3,243 / 2,125. Qwen2.5 0.5B's replies are short (95 tokens on
average against Llama's 264), which limits what a copy can win.

## 4. Does the output equal plain's?

The round-1 rule 3 (chat-text differences within plain_b's + 2) could not tell
a near tie from a defect, so [`prereg_drafterless_v2.json`](prereg_drafterless_v2.json)
(SHA-256 `e0067028…a040c`) added a margin test on the literal route (60 prompts,
320 tokens, C1, top 5 logprobs) with a borrowed 0.5-nat bound. The review
rightly objected that the bound was borrowed, not the engine's own, and that
only each prompt's first parting was checked. [`prereg_drafterless_v3.json`](prereg_drafterless_v3.json)
replaces it with a bound from the engine's own measured noise:

- `N` = the largest |logprob of the chosen token in the arm minus in plain|,
  over every position of every prompt's shared prefix (the verify-versus-decode
  noise, measured, not borrowed);
- pass: plain_b equals plain on all 60; `N` is at most 0.25 nats (a noisier
  verify is not rounding); each prompt's **first parting** (the only one
  checked; the shared-prefix bound covers everything before it) is at a
  position where plain's top-1 minus top-2 is at most `2N` and the arm took
  plain's second choice.

| Model / arm | Equal to plain (of 60) | Parted | `N` (nats) | Largest parting margin | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Llama 3.2 1B, 3 rows | 32 | 28 | 0.174 | 0.094 | pass |
| Llama 3.2 1B, 7 rows | 27 | 33 | 0.138 | 0.217 | pass |
| Qwen2.5 0.5B, 3 rows | 59 | 1 | 0.007 | 0.002 | pass |
| Qwen2.5 0.5B, 7 rows | 59 | 1 | 0.007 | 0.002 | pass |
| Gemma 3 4B, 3 / 7 rows (v2 captures, re-scored) | 15 / 17 | 45 / 43 | up to 1.34 | up to 2.75 | **fail** (`N` > 0.25) |

(The Llama v2 captures, scored under v3 after the fact as the v3 file
declares, give the same.) `analyze_v3.py` prints the table. Gemma 3's `N` is
beyond rounding on one proposal too (diagnostic arms `h1`, `h2`). The cause is
the model's own sensitivity to arithmetic order, not a defect: over the same
token IDs llmpalooza's verify against decode and llama.cpp's ubatch 4 against
ubatch 1 give the same statistics ([VQ](../m35-vq-verify-equivalence/README.md)). The check covers each prompt's first
parting only and measured the host-choice path over verify rows
(`need_logits`), while speed ran the device-verify path; both read the same
rows.

## 5. Which recipes may run it, and the default

`ServingRecipe::multirow_verify_qualified` and `multirow_verify_head_dims`
(recipe data, `src/spec/mapping.h`; a model qualifies only when every one of
its attention head sizes is listed): the dense serving recipe
(`src/spec/mappings/dense.cc`: the `llama` and `qwen2` mappings; `mistral`
shares the decoder but stays unqualified) marks the verify qualified **for head
size 64 only**, the attention kernel class of the two measured checkpoints.
The head sizes are read from the stored spec's `attention.dense` components
(`ArtifactFacts::attention_head_dims`). Since slice S3g the Gemma 3 recipe is
qualified for head size 256 and the Gemma 4 recipe for 256 and 512, with the
same default (section 10). `ResolveSettings` refuses a
non-zero `history_rows` on any other recipe or head size, naming the
architecture, the head size found and the one measured
(`ModelSettings.HistoryRowsNeedAQualifiedVerifyAndAreIgnoredWithADrafter`),
and ignores it with a warning beside a drafter. A head-128 dense checkpoint
(Llama 3.1 8B, Qwen2.5 7B) must pass v3's exactness rule, after F3's
`PrefersVectorDecode128` change lands, before the head size is added.

**The default.** The v3 uncached-prefill rule C failed on Qwen2.5 from one
sample per arm (1.074 at C4, inside plain's own 5.6% spread). The orchestrator
ordered a re-measure, pre-registered as
[`prereg_drafterless_v4.json`](prereg_drafterless_v4.json) (SHA-256
`566fd02e…049d5`, printed first in every `s3-v4-*` log): uncached (salted),
chat route, 8 prompts, max_tokens 16, C2 and C4; 5 runs per arm per model
(fresh runtime start each), strictly alternating plain and `history_rows=7`;
the median of the 5 run means per arm; pass at a median ratio of at most 1.05.
`analyze_v4.py` prints:

| Model | Width | Median plain (s) | Median 7 rows (s) | Ratio | Result |
| --- | --- | ---: | ---: | ---: | --- |
| Llama 3.2 1B | C2 | 0.1606 | 0.1682 | 1.048 | pass |
| Llama 3.2 1B | C4 | 0.2662 | 0.2770 | 1.041 | pass |
| Qwen2.5 0.5B | C2 | 0.1350 | 0.1317 | 0.976 | pass |
| Qwen2.5 0.5B | C4 | 0.2127 | 0.2033 | 0.956 | pass |

(The five runs per cell are in the analyzer's output; Llama C2 is close to the
limit.) Both models pass, so `.default_history_rows = 7` is set in
`kDenseServing`, taking effect only where the recipe's qualification holds
(head size 64) **and the container is GGUF** (the two measured). An explicit
`history_rows = 0` per alias turns it off.

## 6. Side effects of the first tree, fixed

- *Prompts and media* (review S1): the drafter-only refusals tested
  `speculate_`, so `history_rows` turned off joined prefill and refused media
  and hidden prompts. They now test `Llm::drafted_` (speculation with
  drafters), `src/runtime/llm_prompt.cc`, `llm.cc`; the verify-row
  over-reservation (`StepTokenBoundFor`, `PrepareDecodeStateFor`) and the
  cohort scheduler's 4-token decode unit cost follow the step's own kind and
  `drafted()`. Uncached C2/C4 prefill (v3 rule C): Llama 1.000 / 1.047 of plain's
  time to the first chunk; Qwen2.5 0.997 / 1.074.
- *One wave, not two* (review S2): the first tree ran a plain wave and a verify
  wave when only some units had a match. `Speculate` already verifies an
  anchor alone, so the non-proposing units are promoted to verify beside the
  proposing ones. Measured (v3 section B, 7 rows): the one-wave form is 1.105 /
  1.096 times the two-wave form at C2 / C4 on Llama and 1.173 / 1.108 on
  Qwen2.5, so it is adopted and the two-wave form (and its `LLMP_DIAGNOSTIC_HISTORY_SPLIT` measurement path) is deleted.

- *A side effect to know.* In a wave where some unit proposes, a unit with no
  match is promoted to a verify of its anchor alone, so it runs the verify
  kernels' row instead of the decode row. At near ties (Llama's measured noise,
  at most 0.17 nats) its output can therefore depend on which peers it is
  scheduled with, sampled requests included. A forced (certain-span) unit does
  not trigger the promotion and does not suffer it: a wave whose only
  speculative candidate is a forced span stays on plain decode
  (`DrafterlessForcedUnitDoesNotPromoteItsNonMatchingPeers`). A promoted unit
  carries a per-slot `anchor_only` flag the proposer honours, so a proposal
  can never outgrow the one row its state reserved.

## 7. The old fallback

`Llm::ProposeDraftsWithHistory` / `history_copy_fallback_` suffix-matched
`Branch::history()`, which holds the prompt only (`history_` is written at
prefill, `llm_prompt.cc:372`), and ran only when a drafter returned fewer than
`want` tokens, which the MTP and DSpark paths never do. Removed with its
setter. The new proposer reads the engine's `DecodeWork::history`.

## 8. Tests

`EngineLlmTest.DrafterlessHistoryCopyProposesFromGeneratedTokens` (the prompt
holds none of the cycle the fake head walks, so only generated tokens match),
`...RejectionRollsBackToThePlainChain` (a phase-shifted prompt makes the first
proposals wrong: accepted < drafted, output and state equal the plain chain),
`...DrafterlessWaveOfProposingAndNonProposingUnitsRunsOneVerifyWave`,
`...DrafterlessSampledUnitBesideAProposingGreedyUnitKeepsItsChain`,
`...DrafterlessForcedUnitDoesNotPromoteItsNonMatchingPeers`,
`...WithoutADrafterOrHistoryNothingSpeculatesAndNoVerifyIsBuilt` (history_rows
0: no verify shape, no speculation, same chain);
`ComponentSetupTest.TheHistoryVerifyFrontierIsMeasuredAndAbsentWithoutIt`
(setup shapes with and without the history mode); the settings test above.
Slice S3g adds `ModelSettings.Gemma3HistoryRowsAreQualifiedAndOnByDefaultAtHeadSize256`,
`ModelSettings.AnUnqualifiedVerifyTakesHistoryRowsOnlyUnderTheMeasurementDiagnostic`
and, on the published artifacts (label `models`),
`HistoryRowsGemmaGpu.AGreedyOwnersOutputIsIndependentOfItsPeerAndReproducible`
(gemma3, gemma26, gemma31): a greedy owner whose prompt repeats a passage
generates with `history_rows = 7` beside a sampled peer, which never proposes,
so the wave's composition is the greedy owner's alone; its tokens and every
logits row are bit-identical when the peer's prompt content and seed change at
the same length, and a repeated run is bit-identical for both owners, with the
rows kept and (tokens only) without.
`ComponentLlmBuild`'s and `ComponentServingDomain`'s history branches are
exercised by the end-to-end jobs on real artifacts (every `s3-*` arm), not by
a unit test: both need a node and an artifact store.

## 9. Not done

- Sampled (non-greedy) requests never use history proposals.
- A history-copy mode beside a drafter for the rows a drafter leaves free
  needs a hook after the drafters; only substitution was tried.
- Recurrent-state and other MoE models without a drafter, Gemma 2 and
  Mistral: unmeasured, hence refused. Other Gemma quantizations and
  containers (EXL3, NVFP4, safetensors) stay off by default (the default is
  GGUF only) though the recipe's verify is qualified.
- The search window was the last 4,096 tokens (a speed knob, not a limit);
  long agent contexts lost older matches. HDraft-b (2026-11-14) replaced it with
  a whole-context index ([report](../m35-hdraft-b/README.md)); the measurements
  above are of the 4,096 window.

## 10. The Gemmas, gated on quality (slice S3g, 2026-11-05)

Section 4's rule measured agreement with llmpalooza's own plain decode. Under
AGENTS.md rule 11 (owner, 2026-11-05) a gate compares with an independent
truth within that truth's own variance, so the Gemmas were re-gated on
quality. Pre-registered in [`prereg-gemma-quality.json`](prereg-gemma-quality.json)
(v1, SHA-256 `e25d9da0…7fd2`) and, for Gemma 4 after its v1 result,
[`prereg-gemma4-quality-v2.json`](prereg-gemma4-quality-v2.json) (v2, `dd41d14c…9faa`);
every governed job printed the hashes first (`~/scratch/s3g/job.sh` on `spark-b`).

**The truth and the reference.** llama.cpp v0.6.0 (`d8123504`, image
`llmp-llamacpp-reference:20261103`, CUDA, flash attention, its default cache
geometry), through [`history_quality.cc`](../../../tools/reference/history_quality.cc)
and [`history_quality_golden.sh`](../../../tools/reference/history_quality_golden.sh).
The truth is its rows from decodes of one row each (ub1), the prompt but its
last token in decodes of 512. Its own spread comes from three greedy arms:
R1 (prompt in decodes of 512), R2 (of 128, llmpalooza's Gemma prefill chunk)
and R3 (history-copy lookup: each decode verifies the anchor and up to 7
drafts from the same proposer as llmpalooza's, rejected rows removed).

**Workload.** The corpus prompts rendered by [`history_quality.py`](history_quality.py)
`render`, tokenized once by llama.cpp, the same IDs sent to every arm
(`run.py capture --prompt-ids`, literal route, greedy, one request at a time);
native arms plain (`history_rows 0`), hist (7) and hist_b (7 again). Gemma 4's
arms opt in through `LLMP_DIAGNOSTIC_UNQUALIFIED_HISTORY_ROWS=1`
(`ServingOptions::diagnostic_unqualified_history_rows`, never configuration),
since its recipe is not qualified.

**Criteria.** Every generated position is scored teacher-forced under the
truth: regret = log p(truth's argmax) − log p(chosen token), NLL = −log p(chosen).
Drate is the share of positions with regret > 0, Hrate the share above
0.5 nats, R the mean regret. The *envelope* is llama.cpp's own batch
sensitivity: the same statistics for the argmax of its rows from decodes of
K = 2, 4, 8 rows, on the hist arm's texts.
- Q1 (teacher-forced): v1: hist ≤ plain + the largest envelope value, for
  Drate, Hrate and R. v2 (Gemma 4): for Drate and Hrate, rate(hist) − rate(plain)
  ≤ the largest envelope rate + 2σ, σ from 10,000 paired bootstrap resamples
  of the prompts; R as v1.
- Q2 (free generation): |NLL(hist) − NLL(plain)| ≤ max − min NLL over R1–R3.
- E1: hist_b's tokens equal hist's on every prompt (C1, a fixed composition).
- E2: `HistoryRowsGemmaGpu` (below): no cross-request leak, bit-reproducible.
- Speed: S3's rules, medians of 5 strictly alternated runs (each pair in one
  job): decode geomean over C1/C2/C4 ≥ 1.05, no width below 0.98; uncached
  prefill ≤ 1.05 at C2 and C4.

### Gemma 3 4B QAT (60 prompts, 320 tokens; v1)

| Text set | Rows | D | H | R | NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| llmpalooza plain | 16,955 | 187 | 33 | 0.00327 | 0.09541 |
| llmpalooza hist | 17,021 | 184 | 34 | 0.00321 | 0.09266 |
| R1 | 17,506 | 0 | 0 | 0 | 0.08666 |
| R2 | 17,310 | 188 | 29 | 0.00326 | 0.09352 |
| R3 | 17,493 | 169 | 26 | 0.00259 | 0.09398 |

Envelope on the hist texts (D / H / R): ub2 194 / 23 / 0.00268, ub4 189 / 23 /
0.00259, ub8 205 / 25 / 0.00331. R1's zero regret everywhere confirms that
llama.cpp's generation and scoring are the same deterministic forward.

- Q1 **pass**: Drate 0.0108 ≤ 0.0231, Hrate 0.0020 ≤ 0.0034, R 0.0032 ≤ 0.0066.
- Q2 **pass**: −0.0027 within 0.0073.
- E1 **pass** (60 of 60). E2 **pass**.
- Speed **pass** (`s3g-g3-dec-*`, `s3g-g3-pre-*`):

| Width | Plain tok/s | 7 rows tok/s | Ratio |
| --- | ---: | ---: | ---: |
| C1 | 81.6 | 201.5 | 2.468 |
| C2 | 144.0 | 282.3 | 1.960 |
| C4 | 147.5 | 367.4 | 2.491 |

  Geomean 2.293. Uncached prefill (median first-chunk time) 0.996 at C2 and
  1.003 at C4.

llmpalooza's plain decode differs from the truth (D 187) about as much as
llama.cpp's own K-row batches do (189–205); the history arm adds nothing
measurable. These arms ran the tree before main `07677f1d` was merged; on the
merged trees (`07677f1d`/`5ec3ad9d`, job `s3g-g3-merged-hist`, and the final
`a97baea8`, `s3g-g3-final-hist`), with the recipe's new default and no
override or diagnostic, the hist arm's 60 transcripts are byte-identical to
the measured ones. So the Gemma 3 recipe marks its verify qualified for
head size 256 and sets `default_history_rows = 7` (GGUF; per-alias
`history_rows = 0` turns it off).

### Gemma 4 26B-A4B and 31B

**v1 (26B-A4B, 30 prompts × 256 tokens): fail, on record.** Q1's Hrate: 21
hard choices in 7,187 rows (0.002922) against a bound of 0.002786 (plain's 18
in 7,179 plus the envelope's largest, 2 in 7,187). Drafterless Drate
(0.0117 ≤ 0.0195), R (0.00427 ≤ 0.00556), Q2 (−0.00039 within 0.00149), E1
(30 of 30) and E2 passed. The bound was a raw count sum with no allowance for
the counts' own sampling noise, where one count of about 20 is well inside it;
llama.cpp's own R2 arm has 24 hard choices against the same truth. The 31B was
paused after its reference arms.

**v2** (`prereg-gemma4-quality-v2.json`, written after that result and before
any v2 native run; 26B-A4B all 60 prompts × 256 tokens, 31B the 40 prompts of
index i % 3 ≠ 2 × 160 tokens; v1's reference arms reused where the prompts
overlap, byte-identical prompt IDs checked; every native arm run again on the
tree with main `07677f1d` and `5ec3ad9d` merged, runtime `f73be79b…` in every
log). Q1's count criteria allow 2σ of their paired prompt-bootstrap noise:

| Model | Text set | Rows | D | H | R | NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 26B-A4B | llmpalooza plain | 14,781 | 164 | 32 | 0.00350 | 0.06644 |
| 26B-A4B | llmpalooza hist | 14,789 | 154 | 35 | 0.00339 | 0.06545 |
| 26B-A4B | R1 / R2 / R3 | 14,879 / 14,757 / 14,807 | 0 / 157 / 72 | 0 / 41 / 2 | 0 / 0.00415 / 0.00084 | 0.06352 / 0.06648 / 0.06324 |
| 31B | llmpalooza plain | 6,278 | 47 | 7 | 0.00219 | 0.05216 |
| 31B | llmpalooza hist | 6,273 | 45 | 6 | 0.00213 | 0.05162 |
| 31B | R1 / R2 / R3 | 6,278 / 6,276 / 6,277 | 0 / 49 / 12 | 0 / 7 / 0 | 0 / 0.00264 / 0.00020 | 0.04956 / 0.05423 / 0.04976 |

Envelope on the hist texts (D / H / R): 26B-A4B ub2 86 / 4 / 0.00098, ub4 98 /
2 / 0.00103, ub8 97 / 2 / 0.00103; 31B ub2 16 / 0 / 0.00030, ub4 17 / 0 /
0.00035, ub8 12 / 1 / 0.00025.

| Criterion | 26B-A4B | 31B |
| --- | --- | --- |
| Q1 Drate: delta ≤ envelope + 2σ | −0.00068 ≤ 0.00663 + 2 × 0.00104 = 0.00870, pass | −0.00031 ≤ 0.00271 + 2 × 0.00071 = 0.00414, pass |
| Q1 Hrate: delta ≤ envelope + 2σ | 0.00020 ≤ 0.00027 + 2 × 0.00050 = 0.00128, pass | −0.00016 ≤ 0.00016 + 2 × 0.00028 = 0.00072, pass |
| Q1 R ≤ plain + envelope | 0.00339 ≤ 0.00453, pass | 0.00213 ≤ 0.00254, pass |
| Q2 \|ΔNLL\| ≤ spread | 0.00098 ≤ 0.00324, pass | 0.00054 ≤ 0.00468, pass |
| E1 hist_b = hist | 60 of 60, pass | 40 of 40, pass |
| E2 | pass | pass |

(v1's own Q1 rule also passes on the v2 data of both models.) Speed, the
v1 rules, on the same tree (`s3g-v26s-*`, `s3g-v31s-*`, 128 tokens):

| Model | Width | Plain tok/s | 7 rows tok/s | Ratio |
| --- | --- | ---: | ---: | ---: |
| 26B-A4B | C1 | 53.7 | 79.7 | 1.483 |
| 26B-A4B | C2 | 73.5 | 103.6 | 1.409 |
| 26B-A4B | C4 | 75.7 | 112.9 | 1.492 |
| 31B | C1 | 10.4 | 21.1 | 2.016 |
| 31B | C2 | 17.4 | 29.2 | 1.679 |
| 31B | C4 | 22.7 | 36.5 | 1.613 |

Geomeans 1.461 and 1.761, so both pass; uncached prefill 0.990 / 0.989
(26B-A4B) and 0.995 / 1.011 (31B) at C2 / C4. Both models pass v2 and the speed
rules, so the Gemma 4 recipe marks its verify qualified for head sizes 256 and
512 and sets `default_history_rows = 7` (GGUF, no drafter; with the assistant
configured the setting is ignored). On the final tree (main `a97baea8`
merged), with the default and no override or diagnostic, the hist arms'
transcripts are byte-identical to the measured ones (60 of 60 and 40 of 40;
`s3g-v26-final-hist`, `s3g-v31-final-hist`).

## Reproduce

`make_corpus.py REPO corpus.json`; `run.py ... capture|bench|logprobs` (see its
header; `--extra history_rows=N`, `--no-tools`, `--salt`); `analyze.py`,
`analyze_drafterless.py`, `analyze_exactness.py`, `analyze_v3.py`;
section 10: `history_quality.py render|analyze [--v2]|speed` with
`tools/reference/history_quality_golden.sh tokenize|generate|score` (raw
output on `spark-b` under `~/scratch/s3g/`);
`llmp_history_copy_replay transcripts.txt`. The MTP substitution experiment is
[`wiring-experiment.patch`](wiring-experiment.patch). Raw transcripts, logs and
bench JSON stay on `spark` under `~/scratch/s3-hc/`.
