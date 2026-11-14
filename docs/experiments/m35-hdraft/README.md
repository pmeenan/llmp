<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# HDraft-a: how far exact repeats reach in an agent workload (M3.5, 2026-11-14)

Offline, on token streams, no engine change. The rules and decision tree
were written before the full run: [prereg.json](prereg.json) (SHA-256
`6e75e330…cbacb`). Every number here is a count or a ratio of counts; no
transcript text is in Git (rule 8).

**Verdict (the prereg's tree).**

- **(a) history beside a drafter: not built under the prereg's
  baseline, but not settled.**
  - **Against the prereg's baseline.** Its best cost-weighted gain, the
    better of the two policies, is 0.965 (DeepSeek/DSpark) and 0.939
    (Qwen3.8/MTP) against the 1.05 bar, on every scope.
  - **Why.** A history step commits 5.1–6.0 tokens against the drafter's
    4, but it pays a wider verify.
  - **Break-even.** One more verify row must cost at most 0.06–0.09 of a
    step on Qwen3.8 or 0.08–0.11 on DeepSeek (cross scope lowest), and
    0.02–0.065 for +5%. DeepSeek's measured cost is 0.15 (S1b-3: 4 → 5
    rows, C1 35.3 → 30.8 tok/s).
  - **The verdict rests on the baseline (review finding).** The prereg's
    baseline credits the drafter with its full 4 tokens wherever history
    committed. With the drafter's average rate instead (2.82 for DSpark,
    3.0 for MTP), the cost-weighted gain is:
    - DeepSeek: 1.074 (window), 1.102 (whole, recent 8), 1.069 (cross),
      all above the bar;
    - Qwen3.8: 1.016, 1.033 and 0.990, all below it.
  - **What settles it.** DSpark's measured acceptance at history-covered
    positions. That is the open item before (a) is dropped for DeepSeek.
- **(b) a whole-context index: build**, unanimity among the 8 most recent
  occurrences. Drafterless tokens per step rise 1.18–1.21× over today's
  4,096-token window (bar 1.10).
- **(c) a node-wide cross-request index: build**, as a fallback where the
  own context holds no occurrence. It adds 1.12× (Qwen3.8 tokens) and 1.14×
  (Qwen2.5) over (b) (bar 1.10). It helps the drafterless path only:
  beside a drafter it lowers the cost-weighted gain.

Both (b) and (c) serve drafterless models (`history_rows`). Their gates are
the end-to-end runs the prereg names. The proxy's caveat matters here: the
decoded tokens are Claude's outputs, not the target's.

## Workload

- **Source.** The owner's Claude Code transcripts on the workstation: 1,250
  session files, 1,155 of them subagents.
- **Extraction.** [`extract_transcripts.py`](extract_transcripts.py) splits
  them at compaction boundaries into 1,311 request sequences and 373,609
  messages.
  - Thinking blocks and images are dropped.
  - 301 tool results whose call was not in the preceding assistant message
    are dropped.
- **Rendering.** `llmp_history_reach tokenize`
  (`benchmarks/history_reach.cc`) renders each sequence through the
  target's own template and tokenizer (results/tokenize-*.json):
  - Qwen3.8: the native `qwen3.8-flash-next` renderer.
  - DeepSeek V4 Flash 0731: native `deepseek-v4-flash-0731`.
  - Qwen2.5 0.5B: interpreted. Llama 3.2's template refuses several tool
    calls in one message.
  - No sequence is refused, and no boundary is mismatched.
  - In all, 208–218 M tokens per model, of which 53–57 M are decoded.
- **The positions counted.** The primary population is the decode
  positions at a context of at most 262,144 tokens: 39.5 M (Qwen3.8),
  42.8 M (DeepSeek) and 39.2 M (Qwen2.5). These sessions often run past
  262K, beyond what the targets serve. results/ also holds every position;
  the conclusions are the same.
- **Replay.** `llmp_history_reach analyze` replays every message in
  timestamp order, as one node would see the requests.
  - It asks ProposeHistoryCopyDrafts' rule (n-grams 8 to 4, unanimous
    continuation, ambiguous → none) over four scopes, measuring proposals
    to 64 tokens.
  - Acceptance is exact match against the recorded next tokens.
  - Walks: drafterless at 7 rows, and beside a depth-3 drafter. The
    prereg's pessimistic baseline credits the drafter with its full depth
    wherever history committed.
  - It took about 1.6 min and 12 GB per model on the workstation, under
    hostlock.

## Results (positions at most 262,144 tokens into their context)

| Tokens | Scope | Covered | Accepted > 3 | Accepted ≥ 8 | Drafterless tokens/step (7 rows) | Beside drafter (policy 0, prereg baseline): history share, gain at equal cost, cost-weighted |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.8 | window 4,096 | 38.3% | 21.8% | 14.5% | 1.455 | 32.0%, 1.077, 0.935 |
| | whole, all | 50.2% | 26.6% | 16.8% | 1.730 | 40.2%, 1.103, 0.924 |
| | whole, recent 8 | 51.6% | 28.5% | 18.6% | **1.756** | 42.1%, 1.113, 0.925 |
| | + cross | 60.5% | 30.8% | 20.0% | **1.964** | 48.0%, 1.096, 0.872 |
| DeepSeek | window 4,096 | 41.8% | 26.6% | 18.6% | 1.532 | 36.8%, 1.101, 0.960 |
| | whole, recent 8 | 54.2% | 32.9% | 22.6% | 1.848 | 46.4%, 1.137, 0.955 |
| | + cross | 62.5% | 35.1% | 24.0% | 2.072 | 52.4%, 1.124, 0.909 |
| Qwen2.5 | window 4,096 | 36.2% | 20.5% | 14.2% | 1.410 | (drafterless) |
| | whole, recent 8 | 48.7% | 25.7% | 16.9% | **1.666** | |
| | + cross | 59.5% | 28.3% | 18.4% | **1.904** | |

- **Accepted > 3** is the share of positions where a unanimous match longer
  than the drafter's depth exists and is right.
- **Covered** is the share of positions with any proposal.
- **The cost-weighted column** charges 0.16 (MTP) or 0.15 (DSpark) of a
  step for each verify row beyond the drafter's 4.
- **The DeepSeek walks** use DSpark's measured 2.82 tokens a step; MTP's
  use 3.0.

**Reach** of accepted history tokens, whole context and recent 8 (Qwen3.8 /
DeepSeek / Qwen2.5):

- the same assistant message: 15 / 12 / 18%;
- earlier, within 4,096 tokens: 46 / 54 / 49%;
- **beyond 4,096 tokens: 39 / 35 / 33%**.

With the cross index, accepted tokens from other conversations are 8.1 /
7.7 / 11.9% of all accepted tokens. About 60% of those come from another
conversation of the same session (subagents and their parent).

**Unanimity.** Requiring every occurrence in a whole context to agree is
slightly worse than the 8 most recent (1.730 against 1.756). At most 7
queries per model stopped at the 65,536-entry scan bound, all in the cross
scope (about 1 in 4×10⁶ cross proposals).

**Biases, all small and none of which changes a verdict.**

- **Message-level walks.** A walk counts a whole message that starts
  within 262,144 tokens, including any positions that run past that.
- **Rounding.** Drafter steps advance a fractional position, which is
  floored.
- **Cross continuations stop at message ends,** while own-context
  continuations run on.
- **An ambiguous own match blocks the cross fallback.** Both of these
  make the measurement conservative for (c).
- **Duplicated messages.** 362 of the 165,617 assistant message IDs
  (0.22%) appear in more than one session file (resumed sessions). They
  are not deduplicated, so a small part of the `other_session` reach may
  be copies.

## Reproduce

On the workstation, with heavy steps under hostlock:

```
python3 extract_transcripts.py $SCRATCH/conv.jsonl
llmp_history_reach tokenize <checkpoint dir or GGUF> $SCRATCH/conv.jsonl $SCRATCH/m.bin
llmp_history_reach analyze $SCRATCH/m.bin 3 <tokens/step> <row cost>
python3 summarize.py m=analysis.json
```

The `.bin` token files hold transcript content: keep them in the
scratchpad, mode 0600, and delete them afterwards.
