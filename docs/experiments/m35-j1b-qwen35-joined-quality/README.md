<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Joined prefill for qwen35, gated on quality (M3.5 slice J1b, 2026-11-05)

Slice J1 ([report](../m35-j1-qwen35-joined-prefill/README.md)) measured
joined prompt prefill for the `qwen35` mapping (Qwen3.8-27B chat, the
Clef-Flash BF16 backbone) and the Clef backbone mapping. It gated joined
answers on their distance from solo answers, and did not adopt joining.
The owner judged that the wrong gate: under AGENTS.md rule 11 the test is
quality against the independent reference. J1 also found no chat speed-up.
J1b asks two things:
- **Part A:** why was there no speed-up?
- **Part B:** does joining pass on quality?

**Verdict:** **not adopted; `prompts_alone` stays set for `qwen35`.**
**Superseded by slice J1c** ([report](../m35-j1c-qwen35-joined-adopt/README.md),
2026-11-05), which adopted this capped design for `qwen35` and `clef`. The
owner accepted the two failures below as exceptions. J1c also explains
the C1 slowdown under "Unexplained" below: on first use of each slot, the
plan cache pays one lowering. Joining itself does not slow C1.
- **Quality fails on one request.** Clef-Flash Q4_K_M request 2 is 0.00215
  from llama.cpp's answer against its per-request bound of 0.00205. That
  bound is v4's tightest: twice llama.cpp's own spread for that request.
  Every other request of all six models is within its bound.
- **A registered exact check fails.** The check was "case 0 is bit-equal
  beside case 4 and beside case 5 at one head geometry". It fails on all
  six models: a peer of another length changes the joined step's rows,
  and the products' numerics depend on the row count. The content check
  passes everywhere, so nothing crosses owners: case 0 is bit-equal
  beside a peer of the same lengths with other content.
- **Joining is faster where Part A says it should be.**
  - Decision batches of 4 take 0.69 to 0.85 of the time alone.
  - Short chat waves: 8 × 64 IDs reach their first token in 0.57 of the
    time.
  - Chat decode is unchanged.

The final tree serves exactly what main serves. It keeps:
- the A/B switch;
- the prefill counters;
- the joined-row bound mechanism, which no rule sets;
- the decision test's added quality-against-reference checks, beside
  its unchanged batched-vs-solo bounds.

All runs were on `spark` with one `llmp-runtime` binary per comparison.
`LLMP_DIAGNOSTIC_PROMPTS_ALONE=1|0` (new, internal, environment-only)
forces the admitted rule's `prompts_alone` on or off. So "alone" and
"joined" are the same binary, alternated.

## Part A: why joined chat did not speed up

### 1. The prompts did join, completely

- **What the components allow.** qwen35's components declare no batching
  limit of their own (`components::StageBatching`, `src/components/step.cc`):
  - up to 16 owners join prompt rows (`join_prefill`);
  - joined owners need no equal rows (no `equal_prefill`);
  - a joined step has no row cap (no `max_step_rows`);
  - each owner's chunk is at most `prefill_chunk` rows (4,096 here).
- **The counts.** J1's `joined_prefill_steps` 20 and rows 61,440 are 60
  prompts of 1,024 IDs in 20 joined steps. That is exactly C2's 10 waves
  (warm and timed, five runs each) plus C4's 10. Every simultaneous wave
  joined whole.
- **This slice's counters.** It added `prefill_steps`, `prefill_chunks`
  and `prefill_rows` to the runtime's `serving final` line
  (`Llm::Counts`). In `j1b-pf-s1` (uncapped):
  - the alone arm ran 126 chunks in 126 steps;
  - the joined arm ran the same 126 chunks in 27 steps, one a wave, all
    of them joined.

### 2. The metric could not see prefill

J1's metric was aggregate decode tok/s,
Σ(tokens − 1) / (wall − the 1-token wall). That subtracts the prefill.
This slice measured the prefill side directly with
[prefill.py](prefill.py):
- C prompts of L IDs released together;
- each request's time to first token (a `max_tokens` 1 literal
  completion);
- the wave's prefill rate C·L / the longest request;
- end-to-end latency at 16 tokens.

### 3. Uncapped joining is slower past about 2,048 rows a step

The uncapped design ran in job `j1b-pf-s1`: one run per arm, joined
policy without a row bound, 8 slots. Each cell is the wave's time to first
token, alone / joined:

| L \ C | 2 | 4 | 8 |
| --- | --- | --- | --- |
| 64 | 0.450 / 0.328 s | 0.564 / 0.533 | 1.134 / **0.668** |
| 256 | 0.824 / 0.705 | 1.234 / 1.280 | 2.464 / 2.248 |
| 1,024 | 2.225 / 2.203 | 4.042 / **4.778** | 8.094 / **11.464** |

- **Short prompts gain.** 8 × 64 runs 1.70 times faster.
- **Wide joined steps lose.** 8 × 1,024 (one 8,192-row step) runs at 0.71
  times the alone rate. The cause is the step's row count, not joining:
  - one 8,192-ID prompt in two 4,096-row chunks takes 9.54 s, against
    11.38 s for 2 × 4,096 joined into one 8,192-row step (`j1b-diag1`);
  - with nsys (`j1b-diag2`, the one trace this slice took, to chase this
    gap), `mul_mat_q` takes 12.5 s over 1,968 launches at 4,096 rows
    against 16.8 s over 986 launches at 8,192 rows, for the same products.
    Every other kernel is equal.
  - `--debug-plans` (`j1b-diag1`) shows the same implementations
    (`ggml.mul_mat.mmq`) at both widths. Only GGML's MMQ rate falls with
    width.
- **Per-row cost by step width, one prompt alone** (`j1b-diag4`, chunk
  1,024 / 2,048 / 4,096):

  | Prompt | 1,024-row chunks | 2,048 | 4,096 |
  | --- | --- | --- | --- |
  | 4,096 IDs | 1,007 tok/s | 982 | 904 |
  | 16,384 IDs | 976 tok/s | 958 | 882 |

  A plausible cause is that the step's quantized activations outgrow the
  L2 cache (4,096 rows × 5,120 × 1.125 B is 23.6 MB). That is a
  hypothesis: it was not measured with cache counters.
  **A lead outside this slice:** qwen35's 4,096-row `prefill_chunk`
  fallback is about 10% slower than 1,024 for a single long prompt. That
  is one run each; it is not adopted here. Slice K1 found the cause, GGML's
  stream-k tile order, and fixed it ([report](../m35-k1-mmq-width/README.md)).
- **Per-owner overhead is small.** In `j1b-diag3` (nsys, 4 × 256), the
  GPU time of the joined 1,024-row step is 1,017 ms against 4 × 298 ms
  alone. The GDN recurrence and convolution run once per owner (same
  total time). The outputs' `concat_cont` adds 56 ms. Neither is a
  serialisation point worth a change.

**The fix measured:** a joined prompt step holds at most 2,048 rows. It is
not adopted (Part B), so no rule sets the bound in the final tree:
- `PolicyRule::joined_prompt_rows` in `spec/mapping.h` (2,048 in the
  measured qwen35 rule);
- `model::Batching::max_prompt_step_rows`, applied in the wave composer's
  `Join` (`engine/wave_composer.cc`);
- registered in [prereg-j1b-cap.json](prereg-j1b-cap.json) before any
  capped run.

Why 2,048: it is the widest step within 3% of the best width, and it holds
a Clef decision batch of cases 0–3 (1,093 rows). With the bound:
- a 4,096- or 16,384-ID prompt's chunks (4,096 rows) never join;
- 8 × 1,024 runs as four 2,048-row steps.

**Capped, alternated, the median of five jobs** (`j1b-g1-1` to
`j1b-g1-5`, the order alternating; [prefill-summary-g1.json](prefill-summary-g1.json)).
Each cell is the wave's time to first token, then the wave's end-to-end
wall (16 tokens), alone / joined, with joined / alone in brackets:

| L | C | TTFT | End to end | Prefill tok/s |
| --- | --- | --- | --- | --- |
| 64 | 2 | 0.449 / 0.321 s (0.71) | 1.869 / 1.735 s (0.93) | 285 / 399 |
| 64 | 4 | 0.559 / 0.515 (0.92) | 2.024 / 1.800 (0.89) | 458 / 497 |
| 64 | 8 | 1.120 / 0.637 (**0.57**) | 2.782 / 2.267 (0.82) | 457 / 804 |
| 256 | 2 | 0.825 / 0.698 (0.85) | 2.219 / 2.094 (0.94) | 620 / 733 |
| 256 | 4 | 1.231 / 1.244 (1.01) | 2.693 / 2.525 (0.94) | 832 / 823 |
| 256 | 8 | 2.457 / 2.216 (0.90) | 4.124 / 3.865 (0.94) | 834 / 924 |
| 1,024 | 2 | 2.224 / 2.215 (1.00) | 3.632 / 3.613 (0.99) | 921 / 925 |
| 1,024 | 4 | 4.035 / 4.166 (1.03) | 5.544 / 5.693 (1.03) | 1,015 / 983 |
| 1,024 | 8 | 8.091 / 8.306 (1.03) | 9.806 / 10.073 (1.03) | 1,013 / 986 |

- **The governing metrics.** The prereg's governing metrics are the
  wave's time to first token and end-to-end wall (rule 11: finish all the
  work soonest). Eleven cells gain (≤ 0.95) and none regresses (> 1.10).
- **Mean time to first token is worse joined**, up to 1.83 times at
  1,024 × 8. Alone, the first prompt of a wave answers early; joined,
  every prompt answers at the end of its step. The prereg reports this
  and does not gate it.
- **4,096 and 16,384 IDs:** their 4,096-row chunks never join under the
  bound, so both arms run the same composition.
  - Jobs `j1b-g2-3`/`-4` and `j1b-g3-2`/`-3`: 0.991 to 1.001 of alone
    ([g2](prefill-summary-g2.json), [g3](prefill-summary-g3.json)).
  - These are two runs each, not the registered five and three. The other
    jobs were cancelled once the decision gate had failed (below).
- **Chat decode, J1's cells** (one arm a job, `j1b-chat2-joined` and
  `j1b-chat2-alone`, per [prereg-j1b-chat.json](prereg-j1b-chat.json)
  after `j1b-chat1` hit its 600 s limit;
  [chat-summary.json](chat-summary.json)). C1/C2/C4 aggregate decode, the
  median of five, alone / joined:
  - C1: 11.18 / 11.17 tok/s (0.998);
  - C2: 20.55 / 20.40 (0.993);
  - C4: 37.89 / 38.18 (1.008).

  The greedy rule holds in every joined run. The 1,024-ID prompts' prefill
  walls are 1.003 / 1.116 s (C1), 2.012 / 2.071 (C2) and 4.122 / 4.264
  (C4).
- **Unexplained:** a lone prompt (C1, which cannot join) is 11% slower
  with prompts allowed to join (`j1b-chat1` shows the same). It was not
  investigated, because the gate had already failed.

## Part B: the gate on quality

Pre-registered in [prereg-j1b.json](prereg-j1b.json)
(`a8a02451…d9ae`, printed first by every job), before any joined run.
The cap and the reduced 16K cells are in
[prereg-j1b-cap.json](prereg-j1b-cap.json) (`8ac8d856…f569`), registered
before any capped run.

**Decisions.** In every composition, each member's worst per-option
|p − reference| must be within the bound that request meets alone. These
are the existing bound files, unchanged:
- Clef-Flash GGUF: v4 per request;
- Clef-Flash BF16, Clef BF16 and the Clef GGUFs: P1's pooled
  `bounds.json`.

Case 4 on the GGUFs has no llama.cpp answer: llama.cpp's own record is
1,258 tokens against upstream's 1,274. It is held to upstream's answer:
- joined worst |p − upstream| ≤ alone's + the pooled bound.

**Exact checks** (unchanged from J1):
- reproducibility at a fixed head geometry;
- content independence.

Joined-vs-solo differences are printed, not gated.

### Results (runtime `e4ca0ca4…fe82`, jobs `j1b-dec-{flash,clef}-{joined,alone}`)

Each request's worst per-option |p − reference| over every joined
composition, with its bound in brackets. Case 4 on the GGUFs is
|p − upstream| (its alone value + the pooled bound). **Bold** misses its
bound.

| Model | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Flash BF16 | 0.00054 (0.0092) | 0.00052 (0.0092) | 0.00030 (0.0092) | 0.00418 (0.0092) | 0.00190 (0.0092) | 0.00009 (0.0092) |
| Flash Q4_K_M | 0.00257 (0.00753) | 0.00788 (0.01167) | **0.00215 (0.00205)** | 0.0483 (0.1444) | 0.1167 (0.1143 + 0.1444) | 0.00009 (0.001) |
| Flash Q8_0 | 0.00286 (0.00619) | 0.00338 (0.00423) | 0.00101 (0.00463) | 0.0174 (0.0303) | 0.0228 (0.0228 + 0.0304) | 0.00016 (0.001) |
| Clef BF16 | 0.00025 (0.0137) | 0.00571 (0.0137) | 0.00328 (0.0137) | 0.00468 (0.0137) | 0.00744 (0.0137) | 0.00066 (0.0137) |
| Clef Q4_K_M | 0.00196 (0.0141) | 0.00634 (0.0141) | 0.00462 (0.0141) | 0.00741 (0.0141) | 0.0284 (0.0284 + 0.0141) | 0.00009 (0.0141) |
| Clef Q8_0 | 0.00053 (0.0157) | 0.00619 (0.0157) | 0.00224 (0.0157) | 0.00750 (0.0157) | 0.0127 (0.0058 + 0.0157) | 0.00039 (0.0157) |

- **Flash Q4_K_M request 2.** Alone it is 0.00100 from llama.cpp (the
  alone arm). Joined, two compositions move it to 0.00207 and 0.00215.
  Joined-vs-solo for it is 0.0031.
- **The route's batches pass on quality.** In
  `BackendBatchAnswersEachMemberAlone` (Flash BF16, joined), every member
  is within its bound.
- **The exact checks:**
  - reproducibility at a fixed geometry passes in every model;
  - content independence passes in every model: the altered peer moves
    its own answers by 0.76 to 0.78;
  - the peer-length check fails in all six, as described under the
    verdict.

  J1 had already attributed this to row-count numerics. Registering the
  peer-length check as exact was a mistake in this slice's
  pre-registration, and it is recorded as a failure.
- **Throughput** (the test's batching line, best of three; one batch of
  cases 0–3, 1,093 tokens, both arms in the same binary):

  | Model | Alone | Joined | Joined / alone |
  | --- | --- | --- | --- |
  | Flash BF16 | 0.597 s | 0.416 s | 0.70 |
  | Flash Q4_K_M | 0.510 | 0.434 | 0.85 |
  | Flash Q8_0 | 0.579 | 0.436 | 0.75 |
  | Clef BF16 | 1.778 | 1.225 | 0.69 |
  | Clef Q4_K_M | 1.478 | 1.232 | 0.83 |
  | Clef Q8_0 | 1.730 | 1.202 | 0.69 |

- **Not run:** the Qwen3.8-27B Q-gate. The policy was not adopted, and
  the final tree's single-sequence path is main's.

### What would let it pass

- The miss is 5% past a bound set at twice llama.cpp's own spread for one
  request.
- A run that makes a GGML product's arithmetic independent of the step's
  row count, at least below the bound, would pass both failures. For
  example, the products could take fixed-width row tiles whatever the
  step's width.
- So would a per-request basis that measures llama.cpp's own sensitivity
  to batching rather than to flash attention. llama.cpp's
  `/v1/systemone` does not batch, so that basis does not exist today.
- This slice changes neither.

## Files

- [arms.py](arms.py): the A/B launcher. One binary, one runtime per arm;
  it records the `serving final` counters.
- [prefill.py](prefill.py): the prefill-side client.
- [job.sh](job.sh): the jobs (`prefill`, `chat`).
- [summarize.py](summarize.py): medians and the rules.
- [prefill-summary-g1.json](prefill-summary-g1.json), `-g2`, `-g3`,
  [chat-summary.json](chat-summary.json): the medians as run.
- [prereg-j1b-cap.json](prereg-j1b-cap.json),
  [prereg-j1b-chat.json](prereg-j1b-chat.json): addenda registered before
  the runs they govern.

Raw outputs are on `spark` under `~/.local/share/llmp/m35-j1b/`, outside
Git.
