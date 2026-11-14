<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# HDraft-b: whole-context history index (M3.5, 2026-11-14)

Drafterless history drafts (`history_rows`) searched only the last 4,096
tokens. `execution::HistoryIndex` (`src/execution/history_drafts.{h,cc}`) now
indexes the whole context: n = 4..8 hash chains, newest first, proposal from
the latest occurrence truncated to the common prefix of the newest 8 matches
(recent-8 unanimity). It is rebuilt from the history at first use after any
replacement (Clear, reset, restore, new conversation, reuse) and extended as
rows commit; it is not carried in spills or checkpoints. Pre-registration:
[prereg.json](prereg.json) (written before any gate run, with two setup
corrections recorded in it). Driver: [replay.py](replay.py). Only derived
counts are in Git; the transcripts (HDraft-a's `conv.jsonl`) stay on the hosts.

**Verdict: speed gate PASSES (rule 3 of the fill-verify amendment, job
hdb-gate-fill3): every transcript cell is within 1.10x of old on decode_tok_s
and prefill_s; one wall_tok_s cell (llama32 C4, 1.117x) differs in total tokens
between arms, so the prereg's wall-seconds bound applies and is 0.978x. The
standard screen (one block) shows no slowdown beyond +4.1% (gemma3 C2 decode).**

**Cause of the first gate's failures (C4 cells over 1.10x).** Verify plan keys
include each request's row count. The whole-context rule's proposal lengths
vary far more than the 4,096-window rule's, so a C4 wave landed on cold plan
compositions far more often (an eager run costs about 23 ms against about 10 ms
replayed); the index itself costs 1.4 us a call (counters). **Fix** (prereg
`amendment_fill_verify`): in a greedy, device-chosen drafterless wave of more
than one live unit, `DecodeWork::fill_verify` pads a unit's verify with filler
rows (the last row repeated; the greedy verdict judges them like drafts; never
counted as drafts or accepted drafts), so compositions repeat. Three rules, each
gated before the next was written:
rule 1 (fill to the full verify rows): gemma3 faster, qwen25 8K C4 0.78x, but
llama32 32K C2 decode 1.63x slower (an anchor-only unit filled from 1 to 8 rows
pays seven rows of 32K attention). Rule 2 (next power of two of the unit's own
rows, none for an anchor-only unit): gemma3, gemma26 within 1.025x, llama32 C4
within the wall-seconds bound, but qwen25 8K C4 decode 1.130x (replies 14/14
equal: the compositions came back). Rule 3 (shipped): full fill where past is at
most 8,192 positions, else the next power of two. An interim threshold, not a
cost model; S1b-2a's total-row plan keys remove the trade.
## Setup

spark-b, `spark-job --gpu`. Old arm: refbuild of main `c048fecb`
(spark-native, `ce0d6130e2d7ded0`); new arm: this tree on it
(spark-native). Per model, ABBA (old r1, new r1, new r2, old r2). Contexts:
llama32 and gemma3 32,768, qwen25 8,192, gemma26 and gemma31 16,384.
Setup corrections (prereg `setup_correction`, `setup_correction_2`): the qwen2
runner admits at most 8,192, so qwen25 ran at 8,192 in both arms (the first
attempt refused 32,768 before any request); replay.py records a request whose
first token ends the turn as `empty` and leaves it out of the cell's metrics
(gemma26: 10 of its 14 requests per run, all of C1 -- so gemma26 has no C1 and
its C2/C4 rest on few live requests; gemma31: 5 of 14), the same requests in
both arms.

## Index cost (state choice)

`llmp_history_index_bench 262144` on spark-b: rebuild median 4.0 ms (min 4.0,
max 11.6), 10 MiB, 92 ns a step. Below the prereg's 50 ms bar, so the index is
rebuilt, never carried.

## Transcript replay, rule 3 (agent transcripts, 256 tokens, greedy)

Old: refbuild of main c048fecb (`ce0d6130e2d7ded0`); new: this tree on it.
Each cell is the mean of an arm's two runs, new/old slowdown (decode_tok_s and
wall_tok_s as old/new rates, prefill_s new/old); above 1.10 fails.

| model | C1 decode | C2 decode | C4 decode | C4 wall | prefill (all cells) |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama32 | 0.59 | 1.02 | 0.99 | 1.117 (see below) | 0.997-1.001 |
| qwen25 (8K) | 0.99 | 0.83 | 0.77 | 0.91 | 0.974-0.998 |
| gemma3 | 0.60 | 0.74 | 1.04 | 1.03 | 0.999-1.004 |
| gemma26 | no C1 | 0.98 | 0.99 | 1.00 | 0.999-1.001 |
| gemma31 | 0.85 | 0.74 | 0.81 | 0.97 | 0.996-0.999 |

Worst cell 1.117x (llama32 C4 wall_tok_s). There the arms generated different
totals (old 1,321 tokens, new 1,151: a reply diverging within the verify's
noise ends at a different length), so the prereg's wall-seconds bound applies:
16.62 s old, 16.26 s new, 0.978x. gemma3's C2 and C4 totals also differ (412/408,
1,139/1,103) and its wall seconds are 0.930x and 0.998x.

Reproducibility (reply SHA-256 across an arm's two runs, 14 requests): llama32,
qwen25, gemma26, gemma31 old and new 14/14; gemma3 old 11/14, new 6/14. The old
arm is not bit-reproducible there either (batch-composition timing, predating
the slice), so it predates the slice; gemma3's new arm differs from itself in more
requests than old, and the cause is not isolated. Between arms, run 1: qwen25
14/14 equal, llama32 and gemma31 13/14, gemma26 11/14, gemma3 9/14.

## Standard workload (speed_gate.py plan, 1 primed ABBA block, families' own cells)

One block is a screen, not the matched 1% protocol (verdicts print INCOMPLETE).
Prefill within 1.0% of old on every model. Decode changes (negative is faster):
llama32 C1/C4 -57.7%/-48.5%, gemma26 -70.0%/-75.3%, gemma31 -83.9%/-84.3%,
qwen25 C1/C4 -38.1%/-38.9% (its C4 cell is INVALID in both arms, "80 tokens,
not 128", a property of its current output; C1 usable), gemma3 C1 +0.0%, C2
+4.1% (C2 wall +1.6%). Peak memory within 0.21 GiB.


## Side measurement (a): DSpark's acceptance where history proposes

DeepSeek with DSpark, transcript replay at 32,768, C1, 4 passes, with
`LLMP_DIAGNOSTIC_HISTORY_PROBE` (388 units): mean accepted (kept-1) is **1.81
over all units** (the 1.82 average) and **2.32 on the 62 units where the history
rule proposes more than 3 tokens**. The bands: >= 2.7 keeps (a) dropped; <= 2.2
builds it. 2.32 is between, so (a) stays undecided and goes to the S1b
acceptance profile. The history proposals themselves were right for a mean 3.74
of 7.9 proposed tokens (61 settled proposals), above DSpark's 2.32 there, which
argues for building (a) for DeepSeek if S1b's profile can pick between them.
The probe was dead as shipped (the policy is built at Configure, before the
log is set, and DSpark has no `branch_depth_` observer); it is fixed here with
a `kept_probe` hook on the policy (`src/engine/decoding.{h,cc}`), installed at
Setup when the log is set.

Under D-092's exact verify (`row_invariant`, VQ's opt-in `exact_verify`) the fill is capped like the real rows: a verify's rows end before a read class (`execution::ReadCellsFor`), and filler rows never extend the composition across it (unit test `ExactVerifyFillStopsAtTheReadClassTheRealRowsStopBefore`), so the real rows read the same cells as their one-row decode steps.

## Not done

The matched 1% gate; a sampled-request check; a cost model for the fill (rule 3's 8,192-position threshold is interim until S1b-2a's total-row plan keys); gemma3's run-to-run reply differences (old arm has them too).
