<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# QSA indexer shapes: prospective U7a spike

**Status: native focused checks and all nine legacy regression triplets pass;
independent whole-source review is complete.** [Results and provenance](RESULTS.md). This bounded slice
removes the 128-dimension/four-head requirement from QSA's scoring operation.
It does not close the attention, rotation, pooling or component-schema limits.

## Implementation and ownership

A generic CUDA thread scores one (token, block) pair, reading scalar BF16
operands and accumulating dimensions in order, then summing each head's ReLU
in head order. Queries round to BF16 through the existing conversion. No local
array, shared-memory array or launch geometry grows with indexer dimensions.
The existing 128-by-4 vector and MMA score bodies and launches remain preferred
and unchanged. Both paths use the existing deterministic radix selection.

`QsaTopKLayout` funds BF16 queries from the actual dimension and head count,
plus block keys and tile candidates. Positive signed-I32 dimensions and heads,
CUDA grid-x conversion capacity and grid-y token capacity, and the existing
bounded tile/candidate algorithm govern admission. Layout validation precedes
any scratch arithmetic; native selection checks packed strides, alignment,
current contained views, measurable addresses, and output/input disjointness.
The launch rejects a workspace one byte short before submitting work.

The shared `block_sparse_attention` pattern uses these capabilities. Its
prospective per-owner query descriptor now exactly matches the view it emits,
including singleton stride and offset, so a joined parent does not incorrectly
refuse its packed owner view. Lowering's typed owner positions, latest pool or
indexed block store, matching cache stores and causal-mask authentication are
unchanged. Unsupported physical inputs retain the primitive selection path.
There are no new allocations, owners, streams or capture-time host waits.

## Prospective correctness checks

Build the touched targets `ggml_lower_qwen38_test`, `qwen38_fast_test`,
`components_catalog_gpu_test`, `planner_test`, and `llmp_qsa_indexer_bench` on
an assigned Spark through the installed job supervisor. No workstation build
or GPU run. Initially run the following targeted controls:

- `GgmlLowerQwen38Test.QsaIndexerCapabilityChecksShapesStorageAndScratchBounds`
- `Qwen38FastTest.GenericQsaIndexerMatchesReferenceAndChangedInputCapture`
- `ComponentsCatalogGpuTest.GenericQsaIndexerUsesSelectedProductionPlanAndPrimitiveReplay`
- Existing QSA lowering, staging/owner refusal, selection, pool, attention,
  and QSA planner-pattern controls; frozen legacy placement digests.

The direct generic table covers dimensions 1/33/96/160/513/640, heads
1/2/3/5/7, rows 1/2/3/17/20, and one/two tiles. Exact binary finite operands
make the independent FP64 ranking an exact selected-cell oracle. Ties must
keep lower cells; incomplete own blocks are always retained; invisible cells
are excluded. Replays change queries in place, including all-zero tied
queries. Guard bytes, a canonical indexed store, exact and one-byte-short
scratch, packed/noncanonical strides, alignment, aliases, stale views and
short view roots exercise live admission.

The complete `attention.qsa` component runs dimensions/heads 96/3, 160/7 and
640/5 at attention head width 256. It must actually select native QSA in the
production planner/lowering/binding path. One owner at 20 rows and two owners
at unequal 3/5 rows compare against the component scalar reference at the
existing 0.02 scale-normalized error bound. A separately lowered primitive
selection plan (fusion disabled) supplies the replay oracle at the same
bound. Captured candidate execution changes feature values at fixed addresses;
each arm restores identical initial state. A short activation allocation and
foreign owner positions must refuse. The 640-wide indexer exercises primitive
preparation and pooling while still selecting generic native scoring.

Extreme shapes are descriptor-only controls, never allocated or executed.
Main runs the merged shared suite and touched Qwen3.8 model controls before
adoption. No new-shape throughput or whole-model speed claim follows.

## Prospective legacy regression screen

Baseline is committed `21e36ca329b40e9b06ce86228f004fb4144e1a3f` plus the
identical additive collector and CMake target; candidate is this slice on
that base. No unrelated uncommitted work enters either arm. Run only after
this protocol is fixed and the orchestrator authorizes an exclusive host.

`benchmarks/qsa_indexer_bench.cc` calls the complete existing TopK sequence at
128 dimensions, four heads, ratio four and width seven. Tied finite inputs
have the known cell list 0..6 followed by -1. Each process checks a direct
launch, captures 16 selections, poisons output and checks replay, and then
runs four warmups plus seven measured samples of 32 graph replays. Each timed
batch must reproduce the checked output hash. It records device, driver,
runtime, registry identity, fixture and scratch bytes, node counts, and
nanoseconds per complete selection. Provider fences prove retirement before
owners are released.

First screen `(rows, blocks) = (1, 256)` as A/B/A. If valid and passing,
finish three A/B/A triplets for each of `(1, 256)`, `(17, 256)` and
`(3, 8193)` (nine triplets total); the initial triplet counts. These cover
legacy vector and MMA scores, one-tile selection and multi-tile merge. Use
the median of seven samples in each process. For every triplet:

- Candidate / mean(baseline-before, baseline-after) <= 1.10.
- Absolute baseline drift / mean(baseline-before, baseline-after) <= 0.10.
- Every output hash agrees across both arms and all triplets for that case.

Runs use an idle Spark under an exclusive installed `spark-job` job, with no
concurrent builds. Failed completion, mismatches, excess drift or regressions
remain recorded and investigated; no silent retry or threshold change.
Record exact source/binary hashes and positive completion receipts with the
aggregate results. Keep raw samples and logs outside Git.

## Unchanged source provenance

The following regions match the committed baseline byte for byte; SHA-256:

| Region in `src/kernels/ggml/qsa_sparse.cu` | SHA-256 |
| --- | --- |
| Legacy score code, from `// Up to kQsaTopKVecRows tokens:` to selection heading | `0c2a433cd3642f67d4d188b3897601e78cfc38d4eea0cd81ac267b0ab2466aae` |
| Selection heading through attention heading | `0382e67c9828f7c42b70c6f710ade054d5815a80a07bd4878b914436e2225554` |
| Attention heading through `RunQsaPool` declaration | `ff4a5cfc4f551daca19e5d7978b6e566488fbdb1c0374bd767545c5465784f29` |
| Legacy vector launch through the following MMA branch, before `if (tiles == 1)` | `0cb4ada6a91c88eb64ad3d2eebdfffa8295ba3bed394fcbbecdf444430bc1a4c` |

Collector SHA-256:
`a62d3f07bd2c692e16bb3a4f626bc41431a5232eb4637d1cb6a7584a49f83a08`.
No new third-party source, pin or license is introduced.

## Remaining work

Attention still needs 256-wide heads with at most 16 queries per KV head.
Native prep/pool still require whole warps from 64 through 512 dimensions,
64-dimension interleaved rotation and ratio at most 32. The TopK radix
algorithm still bounds tiles/candidates and rows; this slice does not replace
that algorithm. The component schema still bounds indexer heads/dimensions.
Per-shape capability-visible score schedules and broader family/kernel naming
remain separate U7a work. New shapes receive correctness controls only.

Before any execution, the baseline collector build exposed four signed-size
conversion errors. Explicit unsigned byte counts correct both identical arms;
the failed build receipt is retained. No case, threshold or sample count changed.
