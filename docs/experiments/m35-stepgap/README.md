<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# StepGap: host work between batched decode steps

Slice StepGap of M3.5 (2026-11-16), the second lead F11-2d named for Llama 3.3 70B's C4
exception ([F11-2d](../m35-f11-2d/README.md#where-c4s-remaining-time-goes-nsys-awq-new-f112d-e2e1),
[AttnSeg](../m35-attnseg/README.md)): the GPU's idle gap between decode steps grew from
1.1 ms (C1) to 4.4 ms (C4). Pre-registration: [prereg.json](prereg.json), written after the
exploratory counters and before the operator, end-to-end and D-085 runs it governs.

## Where the host time went (counters)

A throwaway instrumented build (scoped timestamps along the serving loop, the step
transaction and `PagedNode::DirectStep`, means of 32-step blocks; never committed) on
spark-b `--gpu`, Llama 3.3 70B AWQ, F11-2d's batch run (`stepgap-trace1` to `-trace4`).
Host time between one step's fence and the next step's launch, us a step:

| Part | C1 | C4 |
| --- | ---: | ---: |
| plan key's shape parameters (`ModelRunner::FillKey`) | 300 | 1,153 |
| cohort free-byte read (`PagedNode::FreeBytes`, multi-request `NextUnit` only) | 0 | 152 |
| everything else (maintain, admission, staging, launch, publish, streaming) | ~110 | ~130 |
| step end to fence seen (wake latency) | 8 to 26 | 8 to 26 |

The step's own wait (launch to fence) is the device's span within 10 to 30 us. Each step
keyed its plan by calling every shaped component instance's `shape_parameters` for every
segment, twice (count, then fill): Llama's 80 attention instances x 4 segments x 2, and
attention's emitter re-read the instance's string-keyed params (`DimsOf`, dozens of
lookups) every call, though it emits nothing for Llama. The cohort's free-byte read is a
round trip to the node's scheduler thread.

## What changed

- **`ComponentDef::shape_geometry`** (`components/component.h`): the position-independent
  facts `shape_parameters` reads, taken once per instance when the step source is built
  (`ComponentStepSource::Shaped`); `shape_parameters` reads only that geometry.
  attention.dense/borrowed (chunked reads, longrope, temperature buckets) and
  attention.mqa (compression ratio, overlap) are converted; the emitted words and their
  specialization intervals are unchanged (the past-dependence sweeps over every catalog
  component, `components_test`, `components_dsv4_test`). Every model whose plan key has
  shape-parameter instances gains it, not only Llama.
- **`NodeBackend::NextUnit`** skips the free-byte read when every candidate's resident
  bytes sum within the raw budget: `SelectCompatibleCohortGroup` compares only sums of
  candidate bytes against the budget, so every group fits whatever the free bytes and the
  selection is identical.

Part level: the two removed costs, 1.3 ms of C4's 1.45 ms host time between steps (0.3 ms
of C1's 0.45 ms), no longer run (their calls are gone; the remaining host time is ~0.13
ms a step).

## End to end: Llama 3.3 70B (spark-b `--gpu`, `stepgap-e2e-a` to `-d`)

New (this tree's spark-native runtime) against the main refbuild `da93ea77`, F11-2d's
`run.sh batch` (1,024-token prompts, 128 tokens, 4 slots), 4 runs an arm per format,
order new, main, main, new then main, new, new, main, the page cache of the artifact and
both trees dropped before every server start. Decode tok/s; every greedy check passed.

| Format | Cell | New | Main | New / main (medians) | New median >= main min | New / vLLM |
| --- | --- | --- | --- | ---: | --- | ---: |
| AWQ | C1 | 5.49, 5.48, 5.48, 5.49 | 5.48, 5.49, 5.46, 5.47 | 1.002 | yes (overlap) | 0.93 |
| AWQ | C2 | 10.87, 10.84, 10.86, 10.85 | 10.74, 10.80, 10.76, 10.79 | **1.007** | yes (disjoint) | 0.93 |
| AWQ | C4 | 20.63, 20.61, 20.66, 20.60 | 20.38, 20.37, 20.41, 20.40 | **1.011** | yes (disjoint) | **0.908** |
| GPTQ | C1 | 5.44, 5.48, 5.45, 5.44 | 5.49, 5.48, 5.42, 5.43 | 0.998 | yes (overlap) | 0.92 |
| GPTQ | C2 | 10.64, 10.70, 10.65, 10.64 | 10.68, 10.66, 10.58, 10.57 | 1.002 | yes (overlap) | 0.92 |
| GPTQ | C4 | 19.93, 19.61, 19.93, 19.94 | 19.91, 19.93, 19.71, 19.64 | 1.006 | yes (overlap) | **0.883** |

No cell regresses beyond main's range; AWQ C2/C4 gain with disjoint ranges, as the
removed host time predicts (about 0.6% of a C4 step). F11's C4 exception stands: AWQ
20.62 against the 20.64 the vLLM / 1.10 bound needs (0.908 of vLLM), GPTQ 19.93 against
20.52 (0.883). The GPU span of a C4 step, not the host, is what remains.

## Other families (D-085 neutrality)

`tools/speed_gate.py`, 3 blocks an arm (old = main's refbuild `da93ea77`, new = this tree),
spark-b `--gpu` (`stepgap-sg-llama32`, `stepgap-sg-qwen25`). Change of new against old
(negative = faster; decode in time terms), the tool's verdict:

| Family | C1 decode | C4 decode | C1 prefill | C4 prefill | Peak | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| llama32 | -0.88% | -4.99% | +0.31% | -1.27% | -0.014 GiB | CONTINUE (every upper bound within 6.1%) |
| qwen25 | -2.02% | **-8.33%** | -1.56% | -2.76% | -0.003 GiB | PASS (every cell faster) |

Small models gain most, as their steps are short: Qwen2.5 C4 decodes 9% faster
(836.6 to 912.5 tok/s), Llama 3.2 1B C4 5% (649.3 to 683.5, within its spread at 3
blocks). Every cell is inside D-085's 1.10x. qwen25's C4 rows carry "80 tokens, not 128"
in both arms, a property of its current output (as in AttnSeg and HDraft-B).

## AttnSeg's cohort cap (not raised)

`llmp_attention_precision owners`, spark-b `--gpu` (`stepgap-op`), 20 repeats, us (median,
min to max), each request's own attention against the fused owner node (pre-scaled
queries, the screen's form for shapes the pays rule does not admit):

| Case | Requests x cells | Own | Fused | Speedup |
| --- | --- | ---: | ---: | ---: |
| l70 64/8 | 9 x 1,152 | 283.4 (282.3-284.9) | 241.7 (240.7-242.0) | 1.17 |
| l70 64/8 | 10 x 1,152 | 315.6 (314.6-317.1) | 262.6 (261.6-262.8) | 1.20 |
| l70 64/8 | 11 x 1,152 | 349.7 (348.4-350.5) | 272.1 (271.9-274.0) | 1.29 |
| l70 64/8 | 12 x 1,152 | 378.2 (377.2-379.6) | 290.7 (289.9-291.7) | 1.30 |
| l70 64/8 | 12 x 4,096 | 952.7 (951.9-954.6) | 925.9 (924.3-927.1) | **1.03** |
| kv4 32/4 | 9 / 10 / 11 / 12 x 1,152 | 144.9 / 165.9 / 186.7 / 212.5 | 72.4 / 86.6 / 125.9 / 130.4 | 2.00 / 1.92 / 1.48 / 1.63 |
| kv4 32/4 | 12 x 4,096 | 508.5 (506.5-510.5) | 474.5 (473.5-476.4) | 1.07 |

Twelve Llama 70B requests at the rule's 4,096-cell bound gain only 1.03x, under the 1.05x
a speed-only path must win by, so by the prereg's rule the cap stays 8. Raising it needs a
cohort-dependent cell bound measured at 9 to 12 x 2,048 to 4,096 (open). AttnSeg measured 8 x
1,152 (1.27x) and 4 x 4,096 (1.13x) but not 8 x 4,096, which its rule admits: also open.
