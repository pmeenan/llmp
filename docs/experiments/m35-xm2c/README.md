<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM2c: one mask classification a step, shared by its layers (M3.5; 2026-11-20)

Follow-up to [XM2b](../m35-xm2b/README.md) (plan item XM2). Each FA2 prefill node classified its
mask's tiles (hidden / open / band / mixed) in a pre-pass of its own, so every layer on the same
mask repeated it: 4-8% of the attention at 8K on GB10 and 30% on SWA 128. Pre-registration:
[prereg.json](prereg.json), written before any measurement.

## 1. The mechanism

A step-scoped buffer in the executor (`executor.h` `PlanStepScoped`, `LaunchContext::Scoped`;
[engine-components.md](../../engine-components.md), "Step-scoped buffers"), generic over
implementations: steps whose implementations derive the same bytes from the same input (here
`ops_ext.h` `ScopedKey`: the mask's storage root, view offset and row stride, the query rows, the
cells and the FA2 tile) share one buffer for a run. The first writes it; the later ones skip the
pre-pass (`fa2::Args::classes_ready`, which XM2b's bench arm already used). It is planned per
lowered step, with no per-model code:

- only in plans without lane steps (one stream, so in order; second review), outside the prologue (warm runs skip it), within
  one routed segment, and only while no step between writes the mask's storage; anything else
  classifies its own from the pool, as before;
- the buffers sit in the stream's pool above the widest pool scratch of the plan's steps and
  selected-source calls (those are then bound to the pool below them); the program's reported
  pool includes them, and a launch whose pool lacks room binds without them. While such a graph
  runs, a step declaring more stream scratch than their offset is refused instead of
  overwriting them (adversarial review);
- a captured graph holds the buffers' pinned workspace address and the first node's
  classification, so every replay reclassifies (the masks change between steps);
- `LLMP_DIAGNOSTIC_STEP_SCOPED=off` plans none (the A/B arm).

In served plans (a functional trace of the lowered programs at an 8,192-token prompt, both
4,096-row chunks; not kept in the tree), every FA2 node joined a group: gpt-oss-120b 5 masks (the
full mask and the four SWA ring sub-segments) over 89-90 nodes, Gemma 4 26B-A4B 4 local
sub-segment masks over 100 nodes, Llama 3.3 70B NVFP4 1 mask over 79-80 nodes, Qwen3.8-27B 1 mask
over 15-16 nodes. A first version that skipped plans with selected-source calls missed Llama's
second chunk (its three NVFP4 selected calls) and some of gpt-oss's and Gemma's; binding those
calls below the buffers fixed it.

## 2. Quality

The classification is exact, so the output is bit-identical.
`GgmlExtOpsTest.Fa2LayersShareTheirMaskClassification` interleaves two masks as Gemma's local and
global layers do, plus a third mask read once. It compares the shared run, and a captured graph
replayed after both masks changed, byte for byte with each node run alone. The captured graph has
9 kernels (6 attention, 3 classifications), not 12. It also checks that the plan shares nothing
across a write of the mask, a prologue step, a lane step or a routed cut. It passes on GB10 and on
sm_86. `Fa2PrefillMatchesTheReference` is unchanged.

## 3. Operator (prereg "operator")

`benchmarks/prefill_attention_bench.cc` gains a LAYERS column ([shapes.txt](shapes.txt): the
8K prompt's second 4,096-row chunk at served shapes, LAYERS the step's nodes on that mask). It
runs two arms of LAYERS launches, each after its own 512 MiB L2 flush and timed alone, per node:
`fa2-layers` (each classifies: main) and `fa2-shared` (the first classifies). Medians of the
per-node time, ms; 3 runs:

| shape (layers) | GB10 layers / shared (9 samples) | GB10 ratio | sm_86 layers / shared (5 samples) | sm_86 ratio |
| --- | --- | --- | --- | --- |
| Llama 70B D128 by 8 (80) | 10.63-10.67 / 10.40-10.47 | 1.017-1.022, disjoint | 12.37-12.45 / 12.34-12.41 | 1.002-1.006, disjoint |
| gpt-oss full D64 by 8 (18) | 4.83-4.84 / 4.51-4.57 | 1.061-1.074 | 6.08-6.09 / 6.01-6.04 | 1.006-1.011, disjoint |
| gpt-oss SWA 128 (18) | 0.98-1.00 / 0.71-0.72 | 1.36-1.40 | 0.462-0.463 / 0.382-0.383 | 1.21 |
| Qwen3.8-27B D256 by 6 (16) | 8.52-8.59 / 8.25-8.29 | 1.033-1.035, disjoint | 9.91-9.95 / 9.85-9.86 | 1.007-1.010, ranges overlap in 2 of 3 runs |
| Gemma local D256 by 2, window 1,024 (25) | 3.20-3.21 / 2.89-2.91 | 1.10-1.11 | 2.78-2.79 / 2.73-2.74 | 1.017-1.021, disjoint |

On GB10 every shape passes the operator rule (at least 1.05x, or a smaller gain with disjoint
ranges in all 3 runs). On sm_86 every shape but Qwen's D256 by 6 passes. Qwen's sm_86 gain is
within run-to-run noise (0.7-1.0%). The change only removes kernel launches, so it is never
slower there. sm_86 (912 GB/s) has about 3.3x GB10's memory bandwidth (273 GB/s) for the same mask bytes, so the
classification is a smaller share.

## 4. End to end (prereg "end_to_end")

[speed.sh](speed.sh): main's refbuild d9d91f90 against this tree, both spark-native. Each run is
a fresh one-slot server after a dropped page cache. Prompts are 8,192 tokens; the figure is
prefill tok/s, min-max (median), n=9 (3 runs of 3) an arm; [summarize.py](summarize.py). Jobs
`xm2c-gate` on spark (gpt-oss, Gemma, Qwen) and spark-b (Llama; arms main xm2c xm2c main main
xm2c), and `xm2c-gate2` on spark-b (Llama again, the reverse order).

| family | main | this tree | ratio | verdict |
| --- | --- | --- | --- | --- |
| gpt-oss-120b (SWA 128 + full) | 2,627-2,775 (2,748) | 2,764-2,802 (2,779) | 1.011 | paper cut: operator 1.06-1.40x; no regression |
| Gemma 4 26B-A4B | 3,845-3,895 (3,872) | 3,852-3,893 (3,880) | 1.002 | paper cut: operator 1.10x; no regression |
| Qwen3.8-27B | 1,007-1,013 (1,009) | 1,003-1,013 (1,010) | 1.001 | paper cut: operator 1.03x disjoint; no regression |
| Llama 3.3 70B NVFP4, xm2c-gate | 679-708 (704) | 678-711 (690) | 0.980 | inside main's range (see below) |
| Llama 3.3 70B NVFP4, xm2c-gate2 | 680-700 (685) | 679-707 (699) | 1.021 | inside main's range |
| Llama, both gates (n=18) | 679-708 (692) | 678-711 (695) | 1.004 | paper cut: operator 1.02x disjoint; no regression |

The Llama runs are bimodal by server start, not by arm. In xm2c-gate the runs were main 704 and
707, then 679; this tree 690, 679 and 711; each run's three repeats agreed within 1. So each gate's medians
compare one fast run against two slow ones, and they swing either way: 0.980 in xm2c-gate and
1.021 in xm2c-gate2, which ran the reverse arm order (gate2's runs: this tree 699, 679, 707;
main 681, 700, 685). Pooled, the run medians are 679-707 for main and 679-711 for this tree. No family's median is below
main's minimum, the prereg's failure rule.

Llama prompt IDs: the M3 corpus's first 200,000 characters by greedy longest match over the
artifact's tokenizer.json vocabulary (51,572 valid IDs). XM2b's tokenizer-made file had been
cleaned up, and no tokenizer library was on the hosts. Prefill speed of the dense model does not
depend on which IDs are used, and both arms read the same file. gpt-oss reads F4's GGUF-tokenized
`ids2`.

## 5. Check log

- spark-b, job `xm2c-final-tests` (spark-native, final tree): `GgmlExtOpsTest|GgmlLowerTest`, 166
  of 166 passed, none skipped (incl. `Fa2LayersShareTheirMaskClassification`).
- Workstation sm_86 (RTX 3080 Ti, hostlock shared, native, final tree): `-L gpu-discrete -R
  GgmlExtOps`, 93 passed (25 of them skipped as sm_121-only, as in XM2b), 0 failed.
- spark, job `xm2c-shared` (`--shared --mem 48G`, spark-native): `-LE 'models|timing'`, 5,124 of
  5,127 passed; 3 disabled timing tests, 1 skipped (`MediaDecode.CoreProfileRefusesByNameAndKeepsPngAndJpeg`,
  a build-profile skip).
- spark, job `xm2c-models` (`--gpu-functional --mem 100G`): `-L models -LE models-large` for
  GptOss, Gemma, Llama, Qwen, Mistral, Glm, Phi, Muse, 112 of 112 passed, 2 skipped
  (`ImportGemmaTest.SourceGgufGivesTheV1ArtifactsSpec/gemma2|gemma3`: source GGUFs not staged).
  spark, jobs `xm2c-large` and `xm2c-large3` (`--gpu`): the `models-large` ones of those names,
  21 of 21 passed, none skipped (the first job's limit stopped it after 10; the second ran the
  other 11).
- The shared set and the models tests ran on the tree before the second review's last change
  (plans with lane steps share nothing; served prefill plans have none). The targeted tests above
  ran after it.
