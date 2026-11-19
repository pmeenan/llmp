<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM3b: cheaper plan lowering and EXL3 decode capture (2026-11-18)

Plan entry: [XM3](../../plan.md), the step after [XM3's census](../m35-xm3/README.md).
XM3 found that a first-use step shape stalls the host for its plan build
(about 7 ms a plan on Llama 3.2 1B) and its eager run, and that EXL3 decode
never records a graph. This slice profiles the plan build, cuts its two
quadratic spots, and opts EXL3's dense decode calls into capture.

## Profile of one plan build

- **Method.** Temporary scoped timers (never landed; patch kept outside the
  tree) around every stage of `ModelRunner::Planned`,
  `ComponentStepSource::BuildWith`, `planner::Plan`, `ApplyRound`,
  `LowerComponentPlan`, GGML `LowerStep`/`Lowering::Run` and
  `EmitSchedule`. One spark-native runtime on `spark`
  (`spark-job --gpu-functional`, jobs `xm3b-prof1` to `xm3b-prof4`) served
  `stagger.py --cells 2,4 --rounds 4` on Llama 3.2 1B Q4_K_M (speculative,
  4 slots): about 200 builds, a mix of prefill chunks, decode compositions
  and verify widths.
- **Host load matters.** `xm3b-prof1` ran beside three shared builds and
  measured 23 ms a plan; the same tree unloaded (`xm3b-prof2`) measured 8.3.
  The table is the unloaded run.

Per plan build, averages over about 170-200 builds (prefill, decode and
verify mixed), unloaded host, ms:

| Stage | before (`xm3b-prof2`) | after the two fixes (`xm3b-prof3`) |
| --- | --- | --- |
| whole plan (server's "planned in") | 8.3 (213 plans, 1.77 s) | 6.1 (209 plans, 1.27 s) |
| `EmitSchedule` (GGML lowering) | 3.21, of which the dense-pair partner scan ~2.9 | 0.35 |
| `ApplyPatterns` (3 rounds: match 0.38, rebuild 0.49 each) | 2.78 | 2.95 (op-indexed match and round-2 skip not yet in this run) |
| `BuildStep` (component graph) | ~1.2 | 1.22 |
| `Select` / `MakeNode` / digests (2x SHA-256) | 0.38 / 0.37 / 0.53 | same |
| everything else (placement, bind, slots, install) | ~1.4 | same |

Rounds: round 2 of `ApplyPatterns` matched nothing in 197 of 197 builds and
round 1 in 112 of 197 (`xm3b-prof4`).

## Changes

- **Dense-pair partner search indexed** (`kernels/ggml/lower.cc`
  `EmitSchedule`): the search for a prefill `mul_mat_q` partner scanned every
  later plan step for each node of a 512-node window (window x steps). An
  index built once per schedule (node to launch position, node to the steps
  launching only it) gives the same first partner.
- **Pattern matching by anchor** (`planner/pattern.cc` `ApplyRound`): a
  pattern visits only the nodes whose operation it anchors at, in node order
  (sorted when it has several anchors), instead of every node of the graph.
- **No copy for an empty final round**: the final rewrite round's result was
  already dropped when it applied and recorded nothing; it is no longer
  rebuilt first (first attempt only: a retry after a refused rewrite still
  rebuilds and records the drop; review fix, test
  `AFinalRoundsOnlyRefusedMatchIsRecorded`).
- **EXL3 decode capture**: the packed GEMM, GEMV and multi-GEMM declarations,
  the bias add and the F32-input companions of capturable products are
  capturable; the selected launch (`selected_source.cc` `Runtime`) admits
  capture for those call kinds once its lock area was zeroed by an eager run
  and while it is not faulted. Routed, cooperative MoE, grouped and
  reconstruction calls stay uncaptured.
- **Same plans.** `--debug-plans` records of a Llama 1B C1 workload (20 plans,
  40,484 records) are identical between main and this tree apart from the
  registry digest and implementation identities, which hash the registry the
  EXL3 flags changed (`xm3b-smoke`). C1 reply texts identical.

## A/B

Jobs `xm3b-ab-llama`, `xm3b-ab-qwen25` (`spark`) and `xm3b-ab-b` (`spark-b`):
`../m35-xm3/ab.sh`, 3 alternated pairs per model, fresh runtime per run,
artifact pages dropped, 4 slots, 8,192 context, `stagger.py --cells 1,2,4
--rounds 4 --gen 64`. A is the main 9a03813d refbuild (`b30e6ee151f47af3`),
B this tree, both spark-native. Governing bounds: [prereg.json](prereg.json).
Ranges are the three runs; "disjoint" means the arms' ranges do not overlap.

**Plan build (server's `planned in S s` / N plans), ms a plan, per run**

| Model | A | B | median A / B |
| --- | --- | --- | --- |
| Llama 3.2 1B Q4_K_M, speculative | 6.92, 6.87, 7.18 | 4.39, 4.09, 4.20 | 1.65x, disjoint |
| Llama 3.2 1B Q4_K_M, plain | 4.00, 5.89, 4.11 | 4.49, 5.79, 3.26 | 0.92x, ranges overlap (one outlier in each arm) |
| Qwen2.5 0.5B EXL3 4.0 | 18.61, 19.47, 17.73 | 18.58, 18.97, 19.34 | 0.98x, overlap (EXL3 plans are dominated by other stages) |
| Qwen3.8-27B EXL3 3.0 | 81.69, 83.12, 82.63 | 79.35, 81.96, 75.13 | 1.04x |
| Qwen3.8-27B EXL3 4.0 | 80.85, 88.35, 79.14 | 82.00, 80.03, 79.03 | 1.01x |
| Gemma 4 26B-A4B MXFP4 (C4 only) | 32.97, 35.51, 33.10 | 17.71, 17.54, 17.41 | 1.89x, disjoint |
| Mistral Small 4 EXL3 | 49.82, 48.25, 49.84 | 51.27, 49.00, 46.46 | 1.02x |

Plain Llama's plans are cheaper and fewer (110-116 against 208-233), so the
two quadratic spots matter less and the noise (a 5.8 ms plan in each arm) is
as large as the gain: not claimed. The speculative run is the one with
verify widths and compositions that build large graphs.

**EXL3 graph coverage** (server's eager / captured / replayed runs, rep 1)

| Model | A | B |
| --- | --- | --- |
| Qwen2.5 0.5B EXL3 4.0 | 1,394 / 0 / 0 | 111 / 39 / 1,244 |
| Qwen3.8-27B EXL3 3.0 | 1,384 / 0 / 0 | 102 / 40 / 1,242 |
| Qwen3.8-27B EXL3 4.0 | 1,384 / 0 / 0 | 102 / 40 / 1,242 |
| Mistral Small 4 EXL3 | 1,394 / 0 / 0 | unchanged (routed MoE calls stay uncaptured) |

**End to end, B over A (median of 3; x = A / B, so above 1 is faster)**

| Cell | gen_wall | steady1 |
| --- | --- | --- |
| Llama 1B spec C1 / C2 / C4 | 1.003 / 1.029 d / 1.078 d | 0.997 / 1.069 d / 1.045 |
| Llama 1B plain C1 / C2 / C4 | 1.002 / 1.008 / 0.999 | 1.002 / 0.998 / 0.961 (inside A's 0.738-0.755 range) |
| Qwen2.5 0.5B EXL3 C1 / C2 / C4 | 1.088 d / 1.056 d / 1.022 | 1.090 d / 1.092 d / 1.047 |
| Qwen3.8-27B EXL3 3.0 C1 / C2 / C4 | 1.023 d / 1.016 d / 1.009 d | 1.024 d / 1.021 d / 1.011 d |
| Qwen3.8-27B EXL3 4.0 C1 / C2 / C4 | 1.019 d / 1.013 d / 1.009 d | 1.021 d / 1.017 d / 1.013 |
| Mistral Small 4 EXL3 C1 / C2 / C4 | 0.999 / 1.001 / 1.003 d | 0.999 / 1.003 / 1.003 |
| Gemma 4 26B-A4B MXFP4 C4 only | 1.098 d | 1.039 |
(`d` = disjoint ranges.)

**Texts.** Every cell's reply texts are identical across arms and repetitions
except Qwen3.8-27B EXL3 3.0 C4 round 18, request 1: a reply of 11 newlines in
A rep 1 and B reps 2 and 3, against a normal reply in A reps 2 and 3 and B
rep 1. The two outcomes occur within arm A itself (a concurrent-composition
race of the existing engine, not this change); every other text of that cell
matches.

Gemma 4 26B-A4B (job `xm3b-ab-gemma`, `--cells 4`, the synthetic prompts give
degenerate text) is not text-identical: of 28 slot texts, 13 differ among the
six runs, and arm A's own three runs disagree in 5 of them (batched MoE
arithmetic depends on the composition each run happens to form). One slot of
the repeated steady1 round (4 requests, round 6, slot 2) is stable within each
arm (A x3, B x3) and differs between them after the first character. Plans
are not the cause: a `--debug-plans` C4 run of each arm (`xm3b-identg`) has 31
plan shapes in common, whose selection and step records are identical (apart
from digests of the changed registry and completed-plan ids). Gemma's graphs are
not touched by the capture change (GGUF). Recorded as not proven equal, not
as a quality claim: quality for this model is unchanged in the code path and
no reference comparison was run.

**Gate decisions**

- Lowering paper cut: met on Llama 1B speculative (plan 1.65x, disjoint, with
  its C2/C4 end-to-end cells 1.03-1.08x faster); not claimed for plain Llama
  (overlap).
- EXL3 capture: a speed win where the launch stage dominates, Qwen2.5 0.5B
  C1 1.088x and C2 1.056x (disjoint, three runs per arm, at least 1.05x);
  Qwen3.8-27B 1.01-1.02x in every cell (disjoint but for two), a paper cut (1,384 eager
  launches replaced by 102 eager and 1,242 replayed runs per workload) with
  no cell slower. Mistral Small 4 is unchanged. No cell regressed beyond A's
  range, so capture stays on for every call kind it covers.
- Same plans: Llama 1B C1 (20 plans, 40,484 records) and Gemma C4 (31 shared shapes) identical. Same texts: Llama and every EXL3 cell met (the Qwen3.8 3.0 C4 exception is an A-internal race); Gemma C4 not met as described above.
- Gemma 4 26B-A4B C4: plan 1.89x, gen_wall 1.098x, steady1 1.039x: no regression.

**Checks.** `xm3b-final2` (spark, spark-native build of the final tree, SDK
ctest `-LE 'models|timing'`): 5,082 of 5,082 pass, one `Skipped`
(`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`, a full-profile
build test; read with `-V`) and three `Disabled` timing tests. `xm3b-models`
(spark, `--gpu-functional`): 18 of 18 `models`-labelled `Exl3|exl3` tests and
the Llama 3.2 1B GGUF agreement test pass, including
`ComponentRunnerExl3Gpu` and
`Exl3TrellisTest.FixturesDecodeAsUpstreamAndTheirCandidatesComputeTheirProducts`.
The trellis fixture test that failed on the workstation at the store
fixture's `Artifact::Open` is environmental (the workstation lacks the
fixture's store); it passes on the Spark.


## Open

- `ApplyPatterns` still rebuilds the graph after round 1 even when round 2
  finds nothing to do on the next build (0.49 ms a round; 2.8-2.95 ms for the
  stage): an incremental rebuild or a round-1 match that carries over.
- `BuildStep` (the component graph) costs 1.2 ms a plan; with SHA-256 digests
  (0.5) and `Select`/`MakeNode` (0.75) the rest of a plan is about 3 ms that
  this slice did not touch.
- An off-driver plan builder (build a predicted next composition's plan on a
  worker) remains the way to hide the rest; XM3's lookahead attempt showed
  verify widths are the unpredictable part.
- EXL3 capture covers dense GEMM, GEMV, multi-GEMM and bias calls; routed MoE,
  cooperative, grouped and reconstruction calls stay eager (Mistral Small 4
  records no graph).

