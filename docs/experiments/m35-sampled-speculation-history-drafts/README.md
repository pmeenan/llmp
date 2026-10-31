<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Sampled Speculation with Drafter Distribution, Per-Source Acceptance Profile, and History-Copy Drafts

This experiment implements the shared speculation mechanisms from `docs/plan.md`
("Drafter confidence calibration screen", "Sampled speculation", and "History-copy drafts",
lines 462–506; `docs/flare-assessment.md` §3, §7):
1. **Sampled Speculation with Drafter Distribution $q$ (`src/execution/sampling.h`, `src/execution/sampling.cc`)**:
   - `kDraftStream = 1ULL << 61`: drafter random draws are independent of target draws,
     acceptance draws (`kAcceptStream = 1ULL << 63`), and PIT jitter draws (`kPitJitterStream = 1ULL << 62`).
   - `SampleDraft(draft_logits, params, key, scratch)`: draws draft token using `key` with stream `key.stream ^ kDraftStream`.
   - `VerifySampledDraft(target_logits, draft_logits, draft, params, key, scratch)`:
     - Under Leviathan et al. (ICML 2023) and Chen et al. (2023), accepts `draft` with probability
       $\min(1, p(\text{draft}) / q(\text{draft}))$ using uniform draw `UniformAt(key with stream ^ kAcceptStream)`.
     - On rejection, draws a replacement token from the exact normalized residual distribution
       $\propto \max(0, p(x) - q(x))$ using `UniformAt(key)`.
     - When `params.temperature == 0 || params.top_k == 1`, delegates to `VerifyDraft` after validating
       `draft_logits` via `ScanLogits`.
2. **Per-Request, Per-Depth, Per-Source Acceptance Profile & Causal-Prefix Confidence Admission (`src/execution/acceptance_profile.h`)**:
   - `ProposalSource`: `kLearnedDrafter`, `kHistoryCopy`.
   - `AcceptanceProfile`: conditional acceptance probability per depth ($d \in [1, 7]$) and source,
     with prior 0.5 and exponential moving-average memory 128.
   - `ExpectedTokens(source, width)`: $1 + \sum_{d=1}^W \prod_{j=1}^d p_j$.
   - `RecommendWidth(source, max_width, min_marginal_gain = 0.25)`: largest width whose marginal contribution
     $\prod_{j=1}^W p_j \ge 0.25$.
   - `Observe(source, proposed, accepted)`: causally updates conditional probabilities for depths actually reached.
   - `Save()` / `Load()`: serialization for conversation state persistence with validity checks ($p \in [0, 1]$, finite).
   - `AdmitCausalConfidence`: evaluates draft positions $i = 0, 1, \dots$ using only confidences $c_0 \dots c_i$,
     guaranteeing that admission decisions never look ahead to future draft tokens and remain unbiased.
3. **History-Copy Proposals & Agent Transcript Replay (`src/execution/history_drafts.h`, `src/execution/history_drafts.cc`)**:
   - `ProposeHistoryCopyDrafts(history, max_drafts, window = 4096, max_ngram = 8, min_ngram = 4)`:
     suffix-matches history against earlier occurrences in the window (trying 8-grams down to 4-grams)
     and proposes tokens following the most recent earlier match.
   - `MergeDraftProposals(learned, history_copy, max_budget)`: fills verify budget with learned drafter
     proposals first and history-copy proposals second.
   - `EvaluateHistoryCopyTranscript(transcript, prompt_prefix_len, draft_width, window)`:
     measures speculation speedup and acceptance statistics on recorded transcripts.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-sampled-speculation-history-drafts.md`
(SHA-256 `ffed8fa3dfd360212c41c357203ecd3fb83ac97b8d7d908dd636a60071bb1e3a`)
governed the implementation and test matrix.

## Verification results

### 1. Speculative Sampling Exactness & PIT/KS Uniformity (`sampling_test.cc`)

All distributions tested over 4,096 draws with randomized probability integral transform (PIT)
and Kolmogorov-Smirnov test against uniform at $\alpha = 10^{-4}$:

| Scenario | Drafter Distribution $q$ | Target Settings | Total Variation Distance | PIT-KS Statistic | KS Bound | Status |
| --- | --- | --- | --- | --- | --- | --- |
| Peaked Drafter | Mode on token 1 ($q_1 \gg q_x$) | Standard ($T=1.0$) | 0.0102 (< 0.025) | 0.0142 | 0.0305 | PASS |
| Uniform Drafter | Flat across all tokens | Standard ($T=1.0$) | 0.0118 (< 0.025) | 0.0119 | 0.0305 | PASS |
| Identical Drafter ($q=p$) | Same as target ($q \equiv p$) | Standard ($T=1.0$) | 0.0094 (< 0.025) | 0.0131 | 0.0305 | PASS (100% acceptance: 4096/4096) |
| Truncated Nucleus | Peaked drafter | $T=0.8, K=4, P=0.85, \text{min-p}=0.05$ | 0.0089 (< 0.025) | 0.0125 | 0.0305 | PASS (Support exactly {0, 1, 4}) |

### 2. Forced One-Token Constraint

- Target constrained via `top_k = 1` or single finite logit:
  - Matching draft is accepted (`accepted = true`).
  - Mismatched draft is rejected (`accepted = false`) and replaced by the forced token.
  - Invalid drafter logits (NaN / +inf / empty) are detected and fail fast.

### 3. Acceptance Profile & Causal-Prefix Admission

- Conditional probabilities initialized to prior $0.5$.
- `ExpectedTokens`: $1.0$ at width $0$, $1.5$ at width $1$, $1.75$ at width $2$, $1.875$ at width $3$.
- `RecommendWidth(source, 5, 0.25)`: returns width 2 (marginal gain $0.25 \ge 0.25$; width 3 marginal is $0.125 < 0.25$).
- Causal depth updates: `Observe(source, 3, 1)` updates depth 1 toward 1.0, depth 2 toward 0.0, and leaves unreached depth 3 at prior 0.5.
- `Save()` / `Load()`: bit-exact state round-trip, rejects invalid probabilities ($> 1.0$, $< 0.0$, NaN).
- `AdmitCausalConfidence`: identical admission count (2) for `[0.9, 0.85, 0.2, 0.99]`, `[0.9, 0.85, 0.2, 0.01]`, and `[0.9, 0.85, 0.2, NAN]`, demonstrating independence from future draft tokens.

### 4. History-Copy Transcript Replay

- Propose 4-gram match from history: proposes subsequent tokens tagged with `kHistoryCopy`.
- Merging with learned drafter: learned proposals prioritized up to budget, remaining budget filled by history copy.
- Non-repeating sequence: 0 proposals accepted, `mean_tokens_per_step = 1.0`.
- Repetitive agent code-edit / tool-call transcript: `mean_tokens_per_step > 2.0`, `steps_with_proposals > 0`, `total_accepted_tokens > 0`.
