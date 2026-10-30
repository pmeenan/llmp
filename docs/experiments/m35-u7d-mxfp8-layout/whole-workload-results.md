<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Prospective MXFP8 whole-workload results

Status: **experiment and integrated adoption gate passed.** This is the prospective D-085 product tradeoff registered in
[`whole-workload-protocol.md`](whole-workload-protocol.md) by protocol-only
commit `ed1fad07`, before controls or paid timing. The original operator
transfer and its repairs remain failed under their original test and bound;
these results answer a different question and do not revise that history.

## Result

All 12 per-cell phase bounds passed: for each phase, `ratio = T / ((B+A)/2)`
and `movement = |A-B| / ((B+A)/2)`, where B and A are the before/after Split
medians and T is the Atoms median. The fixed limit for both values was 1.10
and 0.10 respectively. Times are seconds for each complete cohort (not divided
by owner); ratios and movement are percentages. Cells and phases are assessed
individually, with no averaging across them and no win claim within this coarse
screen.

| Cell | Phase | B | T | A | T / M | Bookend movement | Bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Plain C1 | Prefill | 0.121201 | 0.118703 | 0.120985 | 98.03% | 0.18% | Pass |
| Plain C1 | Decode | 1.120363 | 1.106195 | 1.116303 | 98.91% | 0.36% | Pass |
| Plain C2 | Prefill | 0.153566 | 0.152016 | 0.151943 | 99.52% | 1.06% | Pass |
| Plain C2 | Decode | 1.343833 | 1.338873 | 1.341099 | 99.73% | 0.20% | Pass |
| Plain C4 | Prefill | 0.222842 | 0.225886 | 0.222884 | 101.36% | 0.02% | Pass |
| Plain C4 | Decode | 1.783464 | 1.784167 | 1.779920 | 100.14% | 0.20% | Pass |
| MTP C1 | Prefill | 0.123304 | 0.123080 | 0.125133 | 99.08% | 1.47% | Pass |
| MTP C1 | Decode | 1.074647 | 1.066851 | 1.061990 | 99.86% | 1.18% | Pass |
| MTP C2 | Prefill | 0.257304 | 0.253455 | 0.255947 | 98.76% | 0.53% | Pass |
| MTP C2 | Decode | 1.234566 | 1.269012 | 1.248443 | 102.22% | 1.12% | Pass |
| MTP C4 | Prefill | 0.530400 | 0.523855 | 0.532069 | 98.61% | 0.31% | Pass |
| MTP C4 | Decode | 1.284651 | 1.292263 | 1.279738 | 100.79% | 0.38% | Pass |

The six cells each ran one warm and three paid cohorts in each of the three
arms, for 18 paid processes, 18 warm cohorts and 54 paid cohorts. All 18
processes exited successfully; no workload process was retried. All paid
cohort outputs and work counters matched their independent controls and the
corresponding Split work. Plain C2/C4 exercised joined prefill and joined
decode; the executed target plans had at least C segments. MTP prefill remained
production-serial and was included in the prefill clock. MTP C2/C4 did execute
joined adaptive decode: C2 recorded 14 joined waves / 28 joined units and C4
13 waves / 50 units per paid sample. MTP C1 exercised speculative decode
serially. For MTP C1/C2/C4 respectively, paid work was 43/70/97 drafted and
10/27/74 accepted tokens. Per-owner target-step vectors were [21], [21,14],
and [12,13,13,12]; all work matched between arms. These are
MTP-configured/adaptive observations, not joined MTP prefill evidence.

## Semantic and execution evidence

All 12 separate control processes passed. Across 48 control cohorts and 112
owner-cohorts total (56 per layout), Split and Atoms matched full-head/device
token and history digests, initialized states, continuation heads and state,
paid outputs, and work. The actual 47,172-entry MTP vocabulary was used. This establishes
deterministic semantic equivalence against Split for this workload; it is not
an external numerical or model-quality oracle.

Typed target-prefill plans with positive eager execution counts show 384 scale
swizzles in Split and 72 in Atoms: 312 bulk transforms were removed per target
prefill, while the 72 N48 split-tail transforms remain. Control plans had
eager execution counts of 2 and paid plans 4; joined C2/C4 plans cover the
owners' rows in their executed target prefill. Atoms plans bind the
retained encoded scale parts directly to their source records; the logical
selection histograms match. This is execution evidence, not an inference from
cache absence.

## Memory and artifacts

Required and extent-rounded activation values were equal in every arm; pool
values were also equal. The pool value is 8,388,608 bytes in every cell.
Activation values were 35,651,584 bytes at C1, 54,525,952 at C2, and
90,177,536 at C4, identical for plain and MTP. These workspace needs do not
represent physical-residency savings. Deduplicated weight extents and resident
weight bytes were equal between layouts: 75,061,264,384 bytes for the target
and 76,902,563,840 bytes for target plus MTP. No layout-attributable payload,
shard, or resident-weight backing growth was found.

At completed-decode boundaries, catalog physical occupancy was higher for
Atoms by 2,516,876 bytes for plain C1/C2/C4, 8,808,332 bytes for MTP C1/C2,
and 6,711,180 bytes for MTP C4. This catalog observation is not a continuous
high-water measurement. Across all 72 warm and paid cohorts,
the 20 ms sampler reported these raw values and sampled system-availability
drops:

| Phase | Baseline range (bytes) | Sampled low range (bytes) | Drop range (bytes) |
| --- | ---: | ---: | ---: |
| Prefill | 3,082,743,808–3,517,308,928 | 3,082,739,712–3,323,654,144 | 0–341,762,048 |
| Decode | 3,084,840,960–3,323,969,536 | 3,070,210,048–3,323,289,600 | 0–93,212,672 |

All readings were marked valid, but these ranges are observational only: reset and poll have no
sampling barrier, a poll may straddle a phase boundary, short peaks can be
missed, and background drift is included. There is no demonstrated
physical-peak reduction.

Authenticated artifact accounting found unchanged encoded payload and shard
bytes: target payload 103,799,140,484 and shards 103,810,203,648; MTP shards
1,838,751,744. Listed-file totals grew by 12,844,683 bytes for target and
2,642 bytes for MTP. The source receipt attributes the target increase to
four retained author documents (chat template, generation config, tokenizer,
tokenizer config) and the companion increase to metadata/spec. Total disk
usage is therefore not unchanged. The source-backed audit found 195 spec
deltas per artifact pair and confirmed effective equivalence: the projection
scale flags resolve identically through the OR rule, PLE's wildcard extent
resolves to the same bound weight shapes, n-gram width is validation-only,
and explicit greedy request settings override sampling defaults. The receipt
is included in that comparison.

## Scope and provenance

The measured artifact pair is the archived
`Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` revision
`925d7be6c14c6c9442ef83e8f05b5a3c39304f69`, target IDs
`02354af162f30b6ec6a117d5311da7d642c5be3128867750be55eeb7b6cd38b9` (Split)
and `0bab44e2dbf6d8b8456ef0593ff277759ef3683ef22de01b576fe2de2443692b`
(Atoms), with matching MTP companion IDs in the protocol. The run was on
Spark A (`spark-c4e2`), GB10, AArch64, driver `580.178.04`, Linux
`7.0.0-1019-nvidia`. The immutable source-manifest SHA-256 is
`36434f00b6f53293da8f9a2404ff3a30954c69ce1647c152baa1cc009292995c`;
the benchmark SHA-256 is
`c6cb4fa2d7dee2cfaf41b47ae0bcbc948a956b9042a7d82c076aced412166f5b`, and
the build-receipt SHA-256 is
`6b1098c39e36e5f96e2c278b2df1e30dc6335ca053fe945c65b674a1d7b23087`.

The raw receipts, plans, logs and independent audits remain outside Git at
`/tmp/llmp-m35-orchestrator-W5cvJM/whole-controls/`; the aggregate source
audits are `whole-control-audit.json`, `whole-paid-audit.json`,
`root-semantic-audit.json`, `root-plan-audit.json`, and `artifact-audit.json`.
One initial plan-audit attempt failed with a parser SyntaxError before reading
plans. A corrected shared audit completed successfully; no controls or paid
workloads were rerun. Cold import costs remain the previously measured
497.76 seconds for target and 16.03 seconds for MTP, not new adoption-cost
measurements.

The result covers this checkpoint, these shapes and contexts, and this
native workload. It does not qualify other MXFP8 shapes, checkpoints, engines,
all-shape dispatch, external quality, or engine/reference parity.

Main's native builds pass on both Sparks. Integrated shared coverage is
4,060/4,060, including a fixture-only repair and all 22 affected-binary
rechecks; the exact 80 affected-model cases pass without failures or skips
(40 Qwen3.8 on A, 35 DeepSeek/DSpark and five Gemma GGUF on B).
The integrated 54-file source manifest SHA-256 is
`1f9ece2d323df2f58704d84d1a3dd2a6a80887faa44a74d0626845b53cb9526d`;
the exact-80 audit SHA-256 is
`0260ac0f028f192a9aba76703c2b41c9f0fae4c66c7b84d7478af81eb0b7a6e9`.

Independent evidence review recomputed all phase medians/bounds and semantic
work controls. Source review found no material change to timed MX arithmetic
or launches after the later IQ1/HC integration. The importer default is
adopted for whole atoms on this prospective D-085 workload tradeoff: it
removes 312 executed bulk swizzles while every measured product phase stays
within its registered bound. The earlier operator regression remains failed.
Qualification covers the registered product workload; no general speedup or
physical-peak reduction is established.
