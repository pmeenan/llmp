<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M6 F62: the DeepSeek V4 frozen pins, re-gated and re-recorded (2026-12-18)

**Question.** `Dsv4EngineTargetGpu.Published{Gguf,Dspark,Iq2xxs}MatchesFrozenHeadsStateAndSpill`
failed on main (`653ddc5ae`, fix batch 9's jobs): every DeepSeek pin
(`dsv4_target`, `dsv4_dspark`, `dsv4_iq2xxs`, recorded 2026-11-30) differs
from `heads.0`, the prompt's prefill head, before any decode. Which commits
moved them, and does quality still hold (rule 11)?

## What moved the pins

All on spark-b (the artifacts' host), each tree built `spark-native` narrowed
to sm_121, the screen run with `LLMP_TEST_V1_RECORD` (jobs `m6-f62-gpu1`,
`-gpu3`, `-gpu4`, `-gpu5`).

- **Not the stack, not the re-import.** The recording tree (`f1495463f`)
  reproduces all three pins bit for bit on today's driver and kernel. That
  holds even though the UD target `a7d4b845` was re-imported on 2026-12-16
  (new `manifest.json` and `spec.json`, same `index.json` and weights). The
  old screen's exact manifest digest refuses that artifact, so the bisect
  trees carried batch 1's size-bounded check instead.
- **Code, continually.** `heads.0` was sampled at 13 of the 565 commits from
  2026-11-30 to main, and on main. Once it moved, the 11-30 head never came back:

| Point (commits after `f1495463f`) | `dsv4_target` `heads.0` | `dsv4_iq2xxs` `heads.0` |
| --- | --- | --- |
| 0 (`f1495463f`, the record) | `907da960` | `e09943ac` |
| 18 (`66599fd47`) | `907da960` | `e09943ac` |
| 36 (`11f859628`), 54 (`9a3b03cd0`), 71 (`e49d8b936`) | `c88ebf79` | `e09943ac` |
| 141 (`55cfc2e43`), 151 (`0b183a2ab`), 152 (`4950c5ff0`) | `01178265` | `e09943ac` |
| 159 (`970863d8a`) | `0e094427` | `8abc5176` |
| 177 (`aa97d95bd`) to 212 (`16402b7ea`) | `3704e6d1` | `9edcae50` |
| 282 (`fd525c0fe`) | `9d48c000` | (no run: an old startup-allowance refusal) |
| main `653ddc5ae` + batch 9 | `114c1236` | `b38467a1` |

  Commits 352 to 494 (2026-12-11 to 12-14) could not run the screen: "a
  verify of 16 rows writes layer 2 state compressed_kv's 8 cells twice",
  fixed later. Six of the twelve windows between samples moved the target's
  head, spread from 2026-12-02 to main. The commits are M3.7, M3.8, M3.10 and GLM-5.3 kernel and
  fusion work, each landed with its own measurements, so a bit-exact pin was
  bound to break.
  The first moves:
  - The target moved between 18 and 36, among M3.7's first GGUF MMQ and
    fusion commits: `e758723b5`, the fused MatMulAdd residual and direct Q8_1
    GLU epilogue; `c026befd2`, the low-bit MoE VecQ and GluPair; the PDL
    prefetch.
  - IQ2_XXS held to 152, then moved by 159 with the target, among
    `d1c68fafe` (ParallelPostNorm MoE prefill fusion), `888bd4588` (GGUF INT8
    MMA prefill: Q8_0 GLU, zero-I2F scales) and their neighbours.
  - `4950c5ff0`, the BF16 HC residual carry for GGUF, did not move either.
  - These windows were not narrowed to single commits: the drift did not
    stop there, so a commit-level attribution would decide nothing. The gate
    below does.

- **The DSpark arm's head now differs from the target's** (`0a2cd452`
  against `114c1236`). They were equal through `16402b7ea` (12-11). Traced
  after review with `llmp-runtime --debug-plans` (job `m6-f62-gpu7`): the
  drafter's three taps read the HC residual `h_out` of their layers, and
  the Sinkhorn branch of `HcBf16ResidualMatch` (`hc_bf16_residual`,
  `18214ff88`, 12-14) refuses an `h_out` with readers other than the next
  corridor. In the 512-row prefill it fires 82 times with the drafter
  attached against 84 alone. Two corridors (components 251 and 257) keep
  their residual in F32 instead of BF16. Otherwise the two plans select the
  same implementations, plus the taps (three add, add, add, scale runs) and
  the drafter's own prefill. The attached head therefore keeps more
  precision, not less. Its quality is gated below as its own arm.

## Quality re-gate ([prereg.json](prereg.json), written before any run)

The gate is G4's teacher-forced gate, run by [gate.sh](gate.sh) over 2,047
targets, depth2k (the corpus's first 2,048 IDs). The truth is llama.cpp b13043,
the current pinned reference, on the same GGUF. Bounds come from its own
five-geometry spread, written before any native run:
[bounds-deepseek.json](bounds-deepseek.json) and
[bounds-deepseek-iq2xxs.json](bounds-deepseek-iq2xxs.json). Arms:
- main: product code `653ddc5ae`;
- nov30: `f1495463f`, the control;
- main-dspark (added after review, job `m6-f62-gpu7`, main `1b1254b58`):
  the target served with the DSpark drafter attached, so the scored prefill
  runs the drafter-attached plan the `dsv4_dspark` pin records. prereg.json
  (unedited) assumed the target-alone arms cover that pin. They do not,
  because the attached plan differs (above). The arm uses the same
  pre-registered bounds. Chunk 1 cannot run it: the runtime refuses a
  drafter whose complete verify exceeds a 1-row stage. In the same job a
  repeat of target-alone c512 reproduced main c512 exactly.

Chunk 512 is the screen's prefill. Chunk 1 puts every row on the decode-row
products. Per-geometry numbers: [results.json](results.json).

| Family | Arm | PPL (truth 512) | mean \|ΔNLL\| | hard | top-1 | vs 8-row truth: PPL Δ, mean, hard |
| --- | --- | --- | --- | --- | --- | --- |
| UD-Q2_K_XL | main c512 | 11.1008 (11.7704) | 0.2382 | 126 | 0.883 | −0.04%, 0.0867, 8 |
| UD-Q2_K_XL | nov30 c512 | 11.1051 | 0.2427 | 124 | 0.884 | +0.00%, 0.0923, 13 |
| UD-Q2_K_XL | main c1 | 11.1265 | 0.2382 | 109 | 0.886 | +0.19%, 0.0893, 8 |
| UD-Q2_K_XL | nov30 c1 | 11.1002 | 0.2409 | 119 | 0.885 | −0.04%, 0.0878, 8 |
| UD-Q2_K_XL | main-dspark c512 | 11.1018 | 0.2388 | 120 | 0.887 | −0.03%, 0.0867, 6 |
| IQ2_XXS | main c512 | 11.6328 (11.6342) | 0.1085 | 13 | 0.945 | +1.30%, 0.0853, 16 |
| IQ2_XXS | nov30 c512 | 11.5726 | 0.1146 | 15 | 0.949 | +0.78%, 0.0831, 10 |
| IQ2_XXS | main c1 | 11.5534 | 0.1092 | 13 | 0.950 | +0.61%, 0.0766, 6 |
| IQ2_XXS | nov30 c1 | 11.6156 | 0.1065 | 10 | 0.953 | +1.15%, 0.0792, 5 |

**Verdict: PASS for both families at both chunks, and for the
DSpark-attached arm at c512.** Every arm is within the bounds:
- UD-Q2_K_XL: hard 384, mean 0.31, PPL 11.98%;
- IQ2_XXS: hard 54, mean 0.148, PPL 2.62%.

Main is no farther from the truth than the control by more than a quarter of
the bound (0.0775 and 0.037). UD-Q2_K_XL: −0.0046 at c512, −0.0027 at c1.
IQ2_XXS: −0.0061 at c512, +0.0028 at c1. DSpark-attached against the
control: −0.0040 at c512.

**The reference splits on UD-Q2_K_XL (b13043).** Its 8-row batches score
PPL 11.105. The 64-, 512- and 2,048-row batches and flash attention off all
score 11.73 to 11.77 (+5.5%), with 122 to 128 hard mismatches and up to
9.9 nats at single positions; the four large-batch geometries agree with
each other within 0.09. The differences spread over every position band, so
no single row causes them. v0.6.0's spread on this GGUF was 0.37%
([D3b bounds](../m35-g4-fa-accumulation/qgate/families/bounds-deepseek-depth2k.json)).
IQ2_XXS shows the same split at 1.3%.

Both llmp trees, and the attached arm, sit with the 8-row cluster: mean 0.087 to 0.092, hard 6 to
13, PPL within 0.2%. Against that cluster they also pass the tight bound
from the four agreeing geometries (hard 27, mean 0.117, PPL 2.0%). The
five-geometry bound is wide because of the split. The decision rests on main
against the control, which holds whichever cluster is taken as truth
(RE-141, [upstream note](../../upstream/ggml.md#deepseek-v4-batch-geometry-split-in-b13043-re-141)).

## Re-record

The pins were re-recorded with `record_to_json.py` on main `1b1254b58`
(fix batches 8 and 9; the screen pins `history_rows = 0` and, for DSpark,
speculative waves), from job `m6-f62-gpu5`, which gave the same digests as
`653ddc5ae` plus batch 9. The check run is `m6-f62-gpu6`.
