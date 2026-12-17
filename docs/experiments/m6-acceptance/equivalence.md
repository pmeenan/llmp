<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Output equivalence and the nondeterminism floor — slice M0e, 2026-12-17

How the [M6 acceptance](../../retention-policy.md#correctness-gates) decides
that two schedules of the frozen trace produced equivalent outputs, the
measurements its bounds come from, and the bounds. These are written before
any acceptance run; M0p pre-registers them unchanged or says why not. No
acceptance trial was run here.

## The two checks

[`tools/m6_equivalence.py`](../../../tools/m6_equivalence.py), bounds in
[`equivalence-bounds.json`](equivalence-bounds.json), tests in
[`tools/tests/test_m6_equivalence.py`](../../../tools/tests/test_m6_equivalence.py).

**Quality, across schedules (`judge`).** For each timed response (B outward,
R return), the same-format reference engine scores the request's tokens plus
the response's own tokens, teacher-forced: llama.cpp for FP16, ExLlamaV3 for
EXL3. That is the truth. The runtime's top 20 log-probabilities at each decode
step are compared with the truth's at the same position of the same history:

- `max_mean_kld_nats`: mean over the response of KL(truth ‖ runtime) over the
  truth's top 20 (`logits.position_kld`);
- `max_position_kld_nats`: the worst single position;
- `max_mean_abs_nll_diff`: mean |NLL difference| of the emitted tokens;
- `max_hard_mismatches`: positions where the emitted token is not the truth's
  argmax and the truth scores it more than `near_tie` below that argmax.

Every response is judged by itself, against bounds per model and request. No
arm is the reference for another, and outputs of different arms need not match.

**Invariants, between runs (`repeat`).** For one request at a fixed
composition, and for A's return when B was sent other content (no
cross-request leak): the prompt and the reused-token count are equal; the
greedy tokens are equal, or first differ at a position where each run scored
the other's token within `max_tie_nats`; and the top-20 log-probabilities up to
there stay within `max_position_kld_nats` of each other. Bitwise equality of
logits is not an invariant of this runtime (below).

## How it was measured

`spark-b`, GB10, `llmp-runtime` from `3c1be7502` (`spark-native`,
`-DLLMP_CUDA_ARCHITECTURES=121`, job `m6-m0e-build-1`), the trace's artifacts
`2a061cb5…` (FP16) and `cc8cd682…` (EXL3 4.0 bpw), the frozen messages of
[`trace.json`](trace.json), `capture` through `/v1/chat/completions` (greedy,
seed 42, the trace's caps). Each run is a fresh process with a fresh data
directory. Both orientations:

| Schedule | Requests sent | Runs per orientation | R reuses |
| --- | --- | ---: | ---: |
| switch | A1, A2, A3, B on the other model, R | 10 | 5,795 |
| live | A1, A2, A3, R | 6 | 5,795 |
| fresh | R, then B on the other model | 6 | 0 |
| chunk512 | as fresh, `prefill_chunk = 512` instead of 4096 | 4 | 0 |
| switch, altered B | as switch, B's incidents in reverse order (`B2`) | 3 | 5,795 |
| switch, pinned tuning | as switch (o2 only), every run starting from one saved `state/tuning/` | 8 | 5,795 |

Jobs: `m6-m0e-cap-o1`, `m6-m0e-cap-o2` (captures), `m6-m0e-truth-1` (truth and
the pinned runs), `m6-m0e-truth-2` (the references' own alternate schedules),
`m6-m0e-judge-3` (the declared bounds over all of it, and the wrong-history
control). References: `llmp-llamacpp-reference:20261207` (b13043, defaults) on
`Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db` FP16, `llmp-exl3-reference:20261207`
(uncached `flash_attn_nc`) on
`blockblockblock/Qwen2.5-0.5B-Instruct-exl3-4.0bpw@7009334d`.

## Nondeterminism floor

Every pair of runs of one schedule, over the responses' common history.

| Model, request | Schedule | Runs | Bit-identical pairs | Max position KL, nats | Max top-1 logprob difference, nats |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 R | switch | 10 | 1 / 45 | 1.4e-5 | 1.1e-3 |
| FP16 R | live | 6 | 6 / 15 | 2.4e-6 | 1.4e-4 |
| FP16 R | fresh | 6 | 10 / 15 | 1.0e-8 | 2.4e-7 |
| FP16 R | chunk512 | 4 | 6 / 6 | < 1e-15 | 0 |
| EXL3 R | switch | 10 | 4 / 45 | 5.4e-3 | 3.4e-2 |
| EXL3 R | switch, pinned tuning | 8 | 1 / 28 | 2.9e-3 | 2.5e-2 |
| EXL3 R | live | 6 | 0 / 15 | 3.0e-3 | 2.5e-2 |
| EXL3 R | fresh | 6 | 15 / 15 | < 1e-15 | 0 |
| EXL3 R | chunk512 | 4 | 6 / 6 | < 1e-15 | 0 |
| FP16 B | switch | 10 | 45 / 45 | < 1e-15 | 0 |
| FP16 B | switch, pinned tuning | 8 | 16 / 28 | 1.6e-8 | 1.4e-4 |
| FP16 B | fresh | 6 | 10 / 15 | 1.6e-8 | 1.4e-4 |
| FP16 B | chunk512 | 4 | 6 / 6 | < 1e-15 | 0 |
| EXL3 B | switch, fresh, chunk512 | 10, 6, 4 | all | < 1e-15 | 0 |

The untimed history turns show the same: worst pair 3.4e-5 nats KL and 7.3e-3
top-1 on FP16 (A2), 5.8e-4 and 2.3e-2 on EXL3 (A2).

- **Greedy-token divergence: none.** Every request of every schedule had one
  distinct output; 0 of 794 same-schedule pairs diverged.
- **Log-probabilities are not bit-reproducible** across fresh processes of the
  same build, artifact and request sequence, most visibly after reuse.
- **It is the runtime's timed choices, not its kernels** (F20,
  [RE-107](../../rough-edges.md)): the startup kernel race picks other winners
  in a fresh process, and at `3c1be7502` raced again even from a saved tuning
  directory (hence the pinned runs' spread), and history-copy drafts size
  their verify steps from measured costs. With both pinned, fresh processes
  are bit-identical.
- **Altered B content did not move A's return** beyond this floor on either
  orientation.

## Distance from truth

Range over every run of the schedule. Top-1 agreement with the truth's argmax
was 100% and hard mismatches 0 in every cell.

| Model, request | Schedule | Mean KL, nats | Max position KL, nats | Mean \|ΔNLL\|, nats |
| --- | --- | ---: | ---: | ---: |
| FP16 R | switch | 1.30–1.34e-5 | 4.39–4.66e-4 | 1.01–1.10e-4 |
| FP16 R | live | 1.32–1.33e-5 | 4.52–4.66e-4 | 1.01–1.02e-4 |
| FP16 R | fresh | 1.33e-5 | 4.60e-4 | 1.07e-4 |
| FP16 R | chunk512 | 1.33e-5 | 4.68e-4 | 1.04e-4 |
| EXL3 R | switch | 2.48–4.62e-5 | 6.15e-4–2.75e-3 | 1.49–3.54e-4 |
| EXL3 R | live | 2.49–4.62e-5 | 5.22e-4–1.79e-3 | 1.65–3.39e-4 |
| EXL3 R | fresh | 4.95e-5 | 1.12e-3 | 2.48e-4 |
| EXL3 R | chunk512 | 1.21e-4 | 1.34e-2 | 5.96e-4 |
| FP16 B | switch, fresh | 9.81e-4 | 9.41e-3 | 1.44e-2 |
| FP16 B | chunk512 | 9.99e-4 | 9.83e-3 | 1.44e-2 |
| EXL3 B | switch, fresh | 2.17e-3 | 2.12e-2 | 2.55e-2 |
| EXL3 B | chunk512 | 2.19e-3 | 2.37e-2 | 2.37e-2 |

The reference engines against their own truth, same responses and positions,
one setting changed:

| Model, request | Reference schedule | Mean KL, nats | Max position KL, nats | Mean \|ΔNLL\|, nats |
| --- | --- | ---: | ---: | ---: |
| FP16 R | llama.cpp, ubatch 64 | 1.06e-5 | 2.77e-4 | 1.29e-4 |
| FP16 R | llama.cpp, flash attention off | 3.39e-5 | 1.13e-3 | 2.37e-4 |
| FP16 B | llama.cpp, ubatch 64 | 7.69e-4 | 5.55e-3 | 1.61e-2 |
| FP16 B | llama.cpp, flash attention off | 1.02e-3 | 6.09e-3 | 1.80e-2 |
| EXL3 R | ExLlamaV3, 256-token cached chunks | 3.42e-7 | 1.03e-5 | 2.72e-5 |
| EXL3 R | ExLlamaV3, 64-token cached chunks | 6.18e-7 | 4.03e-5 | 4.10e-5 |
| EXL3 B | ExLlamaV3, 256-token cached chunks | 7.54e-6 | 4.34e-5 | 1.17e-3 |
| EXL3 B | ExLlamaV3, 64-token cached chunks | 7.64e-6 | 4.61e-5 | 1.28e-3 |

On FP16 the runtime sits inside llama.cpp's own schedule variance. On EXL3 the
distance is dominated by the two implementations' different kernels (it is
there on a fresh recompute, with no reuse or switch) and ExLlamaV3 varies far
less with its chunk size.

## Bounds

Rule: three times the largest value measured for that model, request and
metric, over every schedule above and the reference's alternate schedules,
rounded up to one significant digit. No hard mismatch was measured, so none is
allowed. `near_tie` is 0.2 nats, about six times the largest repeat difference.

| Model, request | `max_mean_kld_nats` | `max_position_kld_nats` | `max_mean_abs_nll_diff` | `max_hard_mismatches` |
| --- | ---: | ---: | ---: | ---: |
| FP16 R | 2e-4 | 4e-3 | 8e-4 | 0 |
| FP16 B | 4e-3 | 3e-2 | 6e-2 | 0 |
| EXL3 R | 4e-4 | 5e-2 | 2e-3 | 0 |
| EXL3 B | 7e-3 | 8e-2 | 8e-2 | 0 |

Repeat invariant, per model, from the floor over all requests (history
included): `max_position_kld_nats` 2e-4 (FP16) and 2e-2 (EXL3), three times
the worst pair rounded up; `max_tie_nats` 0.05 (FP16) and 0.2 (EXL3), about
three times the two top-1 differences a flip needs.

## Checks of the bounds

- All 108 judged responses (B and R of every schedule, the pinned runs
  included, which the bounds were not needed to fit) pass, and `repeat` holds
  on the switch runs of both orientations, with and without altered B content.
- **Power.** R answered from a history whose records 0–4 carry wrong timeouts
  (every message, same token count), scored as if it were R's answer, fails
  every bound on both models: mean KL 0.43 (FP16) and 0.34 (EXL3), max
  position KL 10.7 and 9.6, 7 and 4 hard mismatches.
- **Blind spot.** The same change made only in user turn 1's first four
  records, or only in user turn 2, mostly passes (FP16 turn 1 exceeded
  `max_position_kld_nats` alone, at 6.0e-3; the other three passed): a
  128-token answer restates records it can copy from the fixed assistant
  replies and barely reads the rest of the history. The quality gate therefore
  detects wrong state only where the answer depends on it. It is not a
  state-integrity check; that stays with spill digests, the pinned
  reused-token counts and the functional cases.

## Running it

```sh
tools/m6_equivalence.py capture --base http://127.0.0.1:PORT \
    --trace docs/experiments/m6-acceptance/trace.json --token-arrays token-arrays.json \
    --tokenizer <EXL3 artifact>/meta/tokenizer.json \
    --send fp16:A1,fp16:A2,fp16:A3,exl3:B,fp16:R --model fp16=NAME --model exl3=NAME \
    --label o1-switch --out captures/o1-switch-00.json
tools/m6_equivalence.py prompts --token-arrays token-arrays.json --key fp16 \
    --out prompts-fp16.json captures/*.json
# score prompts-fp16.json in the reference image (logits.py llamacpp / logits_exl3.py)
tools/m6_equivalence.py judge --token-arrays token-arrays.json --key fp16 \
    --prompts prompts-fp16.json --truth truth-fp16.jsonl \
    --bounds docs/experiments/m6-acceptance/equivalence-bounds.json captures/*.json
tools/m6_equivalence.py repeat --bounds docs/experiments/m6-acceptance/equivalence-bounds.json \
    --request fp16:R captures/o1-switch-*.json
```

`token-arrays.json` is the trace run's (the M0a README's `trace/` directory);
both Qwen2.5 artifacts have the same tokenizer. Truth is scored once per
distinct response, so 72 repetitions that emit the same tokens cost one
document. Scoring both models' documents took 51 s on `spark-b`. The capture
must go through the chat route: literal `/v1/completions` requests never reuse
state.
