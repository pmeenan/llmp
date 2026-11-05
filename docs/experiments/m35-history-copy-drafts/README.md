<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# History-copy drafts: no gain beside a drafter; opt-in speed-up without one (M3.5 slice S3, 2026-11-04)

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
3. *Gemma 3 4B fails the near-tie rule* (output parts from plain at margins
   up to 2.7 nats even with a 2-row verify). That is not a defect: its verify
   equals its decode up to the model's measured batch sensitivity, as
   llama.cpp's does ([VQ](../m35-vq-verify-equivalence/README.md)), but the rule
   cannot pass, so `history_rows` is **refused** on every recipe or head size
   that has not been measured (section 5).
4. The prompt-only `Branch::history()` fallback is removed (section 7).

**Measured, exactly:** Llama 3.2 1B Instruct Q4_K_M (GGUF, head size 64) and
Qwen2.5 0.5B Instruct FP16 (GGUF, head size 64). Not measured, hence refused
or off: head size 128 (Llama 3.x 8B and up, Qwen2.5 7B and up), `mistral`,
EXL3 and safetensors containers, other quantizations (K-quant kernels
differ), recurrent-state and MoE models, Gemma 2/3/4.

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
transcript, suffix 4 to 8 tokens, window 4,096. "Tokens/step" is committed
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

`ServingRecipe::multirow_verify_qualified` and `multirow_verify_head_dim`
(recipe data, `src/spec/mapping.h`): the dense serving recipe
(`src/spec/mappings/dense.cc`: the `llama` and `qwen2` mappings; `mistral`
shares the decoder but stays unqualified) marks the verify qualified **for head
size 64 only**, the attention kernel class of the two measured checkpoints.
The head size is read from the stored spec's first `attention.dense`
component (`ArtifactFacts::attention_head_dim`). `ResolveSettings` refuses a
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
`ComponentLlmBuild`'s and `ComponentServingDomain`'s history branches are
exercised by the end-to-end jobs on real artifacts (every `s3-*` arm), not by
a unit test: both need a node and an artifact store.

## 9. Not done

- (Explained by slice VQ: Gemma 3's multi-row verify differs from its decode as llama.cpp's batches do.)
- Sampled (non-greedy) requests never use history proposals.
- A history-copy mode beside a drafter for the rows a drafter leaves free
  needs a hook after the drafters; only substitution was tried.
- Recurrent-state and MoE models without a drafter, Gemma 2/4 and Mistral:
  unmeasured, hence refused.
- The search window is the last 4,096 tokens (a speed knob, not a limit);
  long agent contexts lose older matches.

## Reproduce

`make_corpus.py REPO corpus.json`; `run.py ... capture|bench|logprobs` (see its
header; `--extra history_rows=N`, `--no-tools`, `--salt`); `analyze.py`,
`analyze_drafterless.py`, `analyze_exactness.py`, `analyze_v3.py`;
`llmp_history_copy_replay transcripts.txt`. The MTP substitution experiment is
[`wiring-experiment.patch`](wiring-experiment.patch). Raw transcripts, logs and
bench JSON stay on `spark` under `~/scratch/s3-hc/`.
