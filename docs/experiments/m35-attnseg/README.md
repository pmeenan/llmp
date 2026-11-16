<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AttnSeg: batched decode attention in one launch over every request

Slice AttnSeg of M3.5 (2026-11-16), the lead F11-2d named for Llama 3.3 70B's C4
exception ([F11-2d](../m35-f11-2d/README.md#where-c4s-remaining-time-goes-nsys-awq-new-f112d-e2e1)):
decode attention ran one `flash_attn_ext_vec` launch per request and layer (80 to 320 a
step), +7.8 ms of a C4 step's growth, +9.2 ms with its combine and stores.
Pre-registration: [prereg.json](prereg.json), written before the GB10 table, the unit
runs and the end-to-end runs it governs.

## What changed

The shared engine already had the segment table this needs. The planner's
`owner_attention` pattern (`src/planner/pattern.cc`, `OwnerAttentionMatch`) joins a
decode step's per-request attention of every layer into owner-root nodes: the joined
queries, the requests' masks joined once a step, and each request's own cache by base
address and width (`OwnerRootBases`, bounded roots), up to four requests a node. Its
common MMA recipe (`fattn_owner_common.cu`) has the eight-head decode tile for GQA ratios
that are multiples of 8 at D64/D128, which reads each KV head's cells once for its eight
query heads. It never fired for the dense decoders: `attention.dense` with
`scale_scores` (Llama, Qwen2.5, Nemotron-H, ...) runs attention at the model's score
scale, and every owner recipe required scale 1 (Gemma's, gpt-oss's and Muse's
mappings scale their queries instead).

- **The common owner recipe takes the score scale** (`FlashAttnOwners::scale`, node
  parameter slot 5, zero for 1): the MMA kernel's Q scale and the runtime kernel's score
  scale, finite and positive, and only without a softcap (the MMA kernel's softcap form
  leaves Q unscaled). The qualified Gemma recipe still refuses a scale. Capability,
  lowering and the node checks agree (`capabilities.cc`, `lower.cc` `MakeOwners`,
  `fattn_owner_common.cc`).
- **Speed policy.** This is a speed-only change, so a scaled owner node is admitted only
  where it measured a win (`OwnerCommonScaledPays`, `fattn_owner_common.h`): the grouped
  D128 decode tile (one row, GQA a multiple of 8, no softcap, compiled MMA) while the
  widest request's read is at most 4,096 cells. Everywhere else the planner keeps each
  request's own attention, so Llama 3.2 1B (D64, GQA 4), Qwen2.5 0.5B and 7B (GQA 7),
  Qwen3.8-27B's D256 layers and every long read plan exactly as before. Other D128
  checkpoints whose GQA ratio is a multiple of 8 (e.g. Qwen2.5 3B and 72B, Qwen3 32B and
  30B-A3B, at 2 or 4 KV heads) also take it; only 64 over 8 was measured. Scale-1 owner adopters are
  unchanged. Quantized KV (the opt-in Q8_0 mode) never entered owner attention and
  still does not.
- **The screen** (`benchmarks/attention_precision.cc owners`): each request's own planned
  attention node and the fused owner attention over the same nodes, in one binary,
  scored against FP64 and timed as captured graphs. The fused arm runs at scale 1 with
  the queries pre-scaled in F32 (the same kernel and instruction stream; the served
  node scales its F16 queries in the kernel, which only the unit test covers).

## Verdict (prereg and its 2026-11-16 addendum)

The owner refined the speed-only rule on 2026-11-16 (AGENTS.md rule 11, "paper cuts
count"): a change whose own part measures at least 1.05x faster with disjoint ranges may
land with a smaller end-to-end gain if no end-to-end cell regresses beyond its
run-to-run range; both levels are recorded. The prereg's addendum, written before the
second end-to-end batch was read, adopts it. Both levels:

- **Part (operator):** every admitted cell 1.13x to 4.85x, ranges disjoint (op3 below);
  refused shapes 0.16x to 0.79x, as the pays rule predicts.
- **End to end (4 runs an arm):** C2 and C4 faster than main with disjoint ranges in both
  formats (+0.7% C2, +2.1% / +2.2% C4); the 1.05x end-to-end bar is not met and no
  longer required. C1 cannot take the change (`OwnerCommonScaledPays` needs a cohort of
  2 or more): its ranges overlap main's in both formats. Literally, AWQ C1's new median
  (5.465) sits 0.09% under main's lowest run (5.47), the addendum's statistic, because of
  one low first run (5.42); the plans at C1 are main's, so this is build-to-build noise,
  inside the original C1 bound (main / 1.10). llama32 and qwen25 (plans unchanged) are
  within 1.4% of main on every cell. Greedy passes in every run of both arms.
- F11's C4 exception stands (AWQ 0.90, GPTQ 0.88 of vLLM; needs 20.64 and 20.52).

The raw JSONL (`results/`) is run output and stays out of Git; the tables below are the
aggregates.

## Operator level

GB10 (spark-b `--gpu`, job `attnseg-op2`, the first screen),
Llama 3.3 70B's decode attention (D128, 64 over 8), us a step's layer (median, range of
7 samples), relative RMS against FP64:

| Requests' lengths | Own (kernel) | Fused | Speedup | Own / fused rel. RMS |
| --- | ---: | ---: | ---: | --- |
| 2 x 1,152 | 54.8 (vec) | 13.6 | **4.02** | 2.2e-7 / 2.7e-4 |
| 4 x 1,152 | 109.5 (vec) | 31.7 | **3.45** | 2.1e-7 / 2.7e-4 |
| 1,152, 900, 2,000, 300 | 103.1 (vec) | 34.8 | **2.96** | 2.0e-7 / 2.7e-4 |
| 4 x 4,096 | 318.8 (vec) | 287.7 | **1.11** | 2.2e-7 / 2.8e-4 |
| 8 x 1,152 (two nodes) | 250.1 (vec) | 204.1 | 1.23 | 2.1e-7 / 2.7e-4 |
| 4 x 8,192 | 603.4 (mma_common) | 592.6 | 1.02 | 4.1e-4 / 2.8e-4 |
| 4 x 32,768 | 2,313.2 (mma_common) | 2,302.1 | 1.00 | 4.0e-4 / 2.9e-4 |
| 8,192, 1,024, 1,024, 1,024 | 230.4 (vec) | 226.0 | 1.02 | 8.4e-5 / 2.8e-4 |

Every range is disjoint. Past 4,096 cells the gain is below the 1.05x a speed-only path
must win by (at 8,192 each request's own attention is already the grouped tensor-core
kernel, `PrefersVectorDecode128`), so the rule stops at 4,096. Precision: the fused path
is closer to FP64 than each request's own tensor-core attention (2.8e-4 against 4.1e-4);
the vector kernel keeps Q in F32 (2e-7), reported, not the bound (prereg).

**op3** (job `attnseg-run2`, 20 repeats): the served form, where the node scales its F16
queries in the kernel (`scaled_node`), the 12-request cohort, a 4-KV-head D128 shape
(d128-gqa8-kv4, e.g. Qwen2.5 3B-like), and the refused shapes. us, median (min to max):

| Case | Lengths | Own (kernel) | Fused | Speedup | Admitted | Fused rel. RMS |
| --- | --- | ---: | ---: | ---: | --- | --- |
| l70 64/8 | 2 x 1,152 | 54.9 (54.6-55.3) vec | 13.2 (13.1-14.1) | **4.17** | yes | 4.0e-4 |
| l70 64/8 | 4 x 1,152 | 109.6 (109.6-111.6) vec | 34.8 (34.3-36.1) | **3.15** | yes | 4.1e-4 |
| l70 64/8 | 1,152, 900, 2,000, 300 | 103.4 (102.8-104.4) vec | 32.4 (32.3-33.8) | **3.19** | yes | 4.0e-4 |
| l70 64/8 | 4 x 4,096 | 318.0 (317.1-319.8) vec | 282.7 (281.9-283.6) | **1.13** | yes | 4.1e-4 |
| l70 64/8 | 8 x 1,152 | 252.3 (251.4-254.9) vec | 198.2 (197.4-199.3) | **1.27** | yes | 4.0e-4 |
| l70 64/8 | 12 x 1,152 | 379.3 (378.1-381.1) vec | 290.8 (289.9-292.0) | 1.30 | no (cohort > 8) | 2.8e-4 |
| kv4 32/4 | 2 x 1,152 | 32.3 (31.8-32.6) vec | 9.7 (9.7-10.2) | **3.32** | yes | 4.2e-4 |
| kv4 32/4 | 4 x 1,152 | 63.9 (63.5-64.6) vec | 13.2 (13.1-13.6) | **4.85** | yes | 4.1e-4 |
| kv4 32/4 | 1,152, 900, 2,000, 300 | 57.0 (56.5-57.4) vec | 25.0 (24.9-25.3) | **2.28** | yes | 4.1e-4 |
| kv4 32/4 | 4 x 4,096 | 163.8 (162.7-165.0) vec | 119.6 (118.4-120.7) | **1.37** | yes | 4.0e-4 |
| kv4 32/4 | 8 x 1,152 | 127.4 (127.1-128.9) vec | 38.4 (37.5-38.7) | **3.32** | yes | 4.2e-4 |
| kv4 32/4 | 12 x 1,152 | 211.8 (211.0-213.3) vec | 130.0 (129.9-132.5) | 1.63 | no (cohort > 8) | 2.8e-4 |
| d64 32/8 (GQA 4) | 4 x 1,152 / 4 x 8,192 | 31.4 / 302.9 | 39.6 / 697.3 | 0.79 / 0.43 | no | |
| q25 28/4 (GQA 7) | 4 x 1,152 / 4 x 8,192 | 51.0 / 304.6 | 84.0 / 1,871.9 | 0.61 / 0.16 | no | |
| d128 32/8 (GQA 4) | 4 x 1,152 / 4 x 8,192 | 65.1 / 589.1 | 136.1 / 2,267.8 | 0.48 / 0.26 | no | |

Every admitted cell clears 1.05x with disjoint ranges, so the pays rule stands as
written. Twelve requests (beyond the cohort cap of 8) would also win (1.30x, 1.63x),
a missed gain, not a loss; raising the cap is a follow-up. Precision: the served scaled
node's relative RMS (4.0e-4 to 4.2e-4) is within 1.10x of each request's own tensor-core
attention (4.1e-4 at 4 x 8,192, op2), the prereg's bound; the 2.8e-4 rows pre-scale F32
queries (the screen's form when the node is not admitted).

RTX 3080 Ti (exploration, before the prereg): 2.24x and 2.61x at 2 and 4 x 1,152, 1.08x
at 4 x 8,192; one query head a column loses: D64 32 over 8 (Llama 3.2 1B) 0.30x to 0.61x,
D128 28 over 4 (Qwen2.5 7B) 0.25x to 0.52x. Those shapes keep their own attention.

Unit: `ggml_ext_ops_test` `CommonOwnerAttentionTakesScoreScales` (Llama's shape, equal
and bounded widths, two and four requests, FP64 within the owner tests' 2e-3, captured
replay bit-equal) and `ScaledOwnersRefuseSoftcaps` (the shape check and the pays rule),
with the existing owner tests: 8 of 8 on the GB10 (`attnseg-unit1`), 7 of 7 and one
GB10-only skip on the 3080 Ti.

## End to end: Llama 3.3 70B (spark-b `--gpu`, `attnseg-e2e`)

New (this tree's spark-native runtime, before the cohort cap of 8, which changes no cell
here) against the main refbuild `0b603914`, F11-2d's `run.sh batch` (1,024-token prompts,
128 tokens, 4 slots), runs 1-4 order new, main, main, new (`attnseg-e2e`) and runs 5-8
main, new, new, main (`attnseg-run2`) per format, the page cache of the artifact and both
trees dropped before every server start. Decode tok/s, four runs an arm; every greedy
check passed in both arms. The AWQ C4 debug plans of the new arm (`attnseg-plans`) carry
640 `owner_roots.mma_common` nodes, so the pattern fires in serving.

| Format | Cell | New | Main | New / main (medians) | Ranges | New / vLLM |
| --- | --- | --- | --- | ---: | --- | ---: |
| AWQ | C1 | 5.42, 5.46, 5.47, 5.47 | 5.47, 5.48, 5.48, 5.47 | 0.998 | overlap | 0.92 |
| AWQ | C2 | 10.75, 10.79, 10.77, 10.78 | 10.69, 10.71, 10.69, 10.70 | **1.007** | disjoint | 0.92 |
| AWQ | C4 | 20.36, 20.44, 20.43, 20.40 | 19.98, 19.96, 20.02, 20.00 | **1.021** | disjoint | **0.90** |
| GPTQ | C1 | 5.43, 5.46, 5.43, 5.44 | 5.45, 5.45, 5.43, 5.44 | 0.999 | overlap | 0.92 |
| GPTQ | C2 | 10.61, 10.62, 10.61, 10.60 | 10.57, 10.55, 10.52, 10.51 | **1.007** | disjoint | 0.91 |
| GPTQ | C4 | 19.89, 19.89, 19.64, 19.76 | 19.52, 19.27, 19.43, 19.35 | **1.022** | disjoint | **0.88** |

The attention saving is what the operator table predicts (about 6 ms of a 200 ms step,
3%). C1 cannot take the change (one request) and is main's within its spread. C4 stays
below vLLM / 1.10 (AWQ 20.64, GPTQ 20.52): F11's exception narrows (AWQ 0.90, GPTQ 0.88
of vLLM); the host's step gap (+3.3 ms at C4 in F11-2d's nsys) is the next lever.

## Other families (D-085 neutrality)

`tools/speed_gate.py`, 3 blocks an arm (old = main's refbuild, new = this tree), spark-b
`--gpu` (`attnseg-run2`). Their plans do not take the change (GQA 4 and 7). Change of new
against old (positive = slower; decode in time terms):

| Family | C1 decode | C4 decode | C1 prefill | C4 prefill | Peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama32 | +0.11% | -1.36% | +0.91% | -0.57% | -0.008 GiB |
| qwen25 | +0.31% | -0.82% | -0.98% | -0.92% | -0.008 GiB |

The tool's 1% equivalence verdict says CONTINUE on most cells at 3 blocks; every mean is
within 1.4% and every upper bound within 5.3%, inside D-085's 1.10x. qwen25's C4 rows are
marked invalid in both arms ("80 tokens, not 128", a property of its current output, as
in HDraft-B); its C1 cells are valid.
