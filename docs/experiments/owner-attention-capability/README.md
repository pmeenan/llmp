<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared common-MMA owner attention: prospective U7a spike

**Status: repaired native validation, independent review and final operation
screens pass; integrated shared/model checks pass. Earlier pre-fix
results are retained separately.** Baseline: committed `34f1fe9de68dabcc9a2774cd8ff38b8334a1ec37`.
Do not treat the compiled variant table below as executed qualification. The
remaining arbitrary-runtime-head implementation and broader carrier support are
explicit follow-ups; this slice cannot close all owner-attention work in U7a.

## Implementation and real bounds

The separate `llmp.flash_attn.owner_roots.mma_common` implementation accepts
F32 Q and output, F16 independent cell-major K/V roots and an F16 additive
mask. The existing `llmp.flash_attn.owner_roots` implementation retains higher
ordinary priority, the qualified group-two/group-eight specializations and
its grid, mask prepass, bounded/partial and whole-C12 behavior. Its kernel body
has a compile-time D192 common-variant exemption and a post-MMA-softcap policy,
both false for every existing instantiation. Qualified tile arithmetic and
fixup formulas retain their original branches.

The new implementation instantiates the shared pinned MMA tile at equal K/V
head widths 64/80/96/112/128/192/256/512, with group-one query tiles of 8 or 32
rows. Physical KV heads come from the actual roots; positive integral Q/KV
ratios determine GQA iteration counts in the kernel grid and both fixups.
The D192 exemption matches the existing pinned group-one patch. The shared
kernel supplies softcap specializations only at D128/256/512. Other compiled
heads accept zero softcap. Softcap is carried as F32 through IR lowering and
the custom node, preserving fractional values. Positive caps must be finite. The common-only post-MMA policy converts Q at
scale1 and applies softcap to F32 scores afterward; it does not form a reciprocal
scale or round the temperature through half precision.
There are no sinks, sparse gathers, ALiBi, quantized caches or padded root reads
in this first common recipe.

The ten-source node has room for Q, mask and four independent K/V pairs. Its
new common recipe processes one whole equal-width carrier of one to four
roots. This is a descriptor/compiled-carrier boundary, not a new model slot
policy. The existing split/partial recipe retains supported larger cohorts,
including C12. Broader common carriers require a root table or a grouping
contract that records offsets, per-carrier dependencies and lifetime/funding,
plus corresponding planner/lowering and ownership proofs. Existing IR logical
cohort metadata has a separate 64-owner bound. Neither is silently widened.
Specifically, `src/ir/graph.h::kMaxSources == 10`, the owner entry in
`src/ir/op_traits.inc` (maximum ten sources), `DecomposeOwnerAttention`'s
`owners <= 4` check, `src/planner/pattern.cc::kOwnerGroup == 4`, GGML's
`GGML_MAX_SRC == 10`, `FlashAttnOwners`/`OwnerBases` four-element arrays and
`MakeOwners` all encode the four-root carrier. `src/ir/op.h::kMaxOwnerCohort`
and `DecomposeOwnerAttention` impose the separate logical 64 bound.

Under D-121 these are revisable implementation limits. The follow-on must
choose either dependency-visible root-table operands or an expanded/dynamic
IR source carrier with a corresponding GGML descriptor/source patch, then
update inference/decomposition, serialization/graph identity, placement and
liveness, mask/query grouping, lowering's dependency traversal and address
validation, launch metadata/funding and capture retention. Logical cohort
indexing and segment identity must represent the same admitted count; raising
64 alone is insufficient. Every real root remains a tracked dependency and
none becomes an unaccounted pointer in a hidden table. Limits then follow
actual descriptor/storage/index resources, not a model's slot count.

K/V cells are padded to 256; every actual root matches the mask width. Query
masks pad rows to 32 and all absent query rows/cells are -Inf. Current views
must fit their real parents; parent sizes/depths have no new arbitrary limit.
Cycle detection, checked pointer sums and containment precede execution.
Output overlaps and cross-owner cache aliases are refused; within-owner K/V
read-only aliasing remains legal.

Executed Q/output, each root and the mask fit INT32_MAX bytes, reflecting the
pinned kernel's signed byte/head/output indexing. All actual strides fit signed
32 bits. Checked products determine this bound; dimensions are never multiplied
before their limits are known. The shared stream-K iterator additionally requires
`tiles <= INT32_MAX / 100` and
`kv_tiles <= (INT32_MAX + 1) / (tiles + 1)`, accounting for efficiency and
advance intermediates. Fixup metadata indices fit INT32_MAX float2 elements.
The common planner queries the actual compiled owner's occupancy after setting
its dynamic shared-memory limit. A failed resource query refuses execution.

Workspace is the sum of the separately 256-byte-aligned mask prepass
(`query_tiles * owners * sizeof(int)`) and, when needed, the pinned stream-K
fixup metadata (`blocks * columns * (2 + D/2) * sizeof(float2)`). It is declared
through `PlanScratch` and paid through the existing launch context before any
kernel is submitted. The old hardcoded 256-byte prepass prefix is not reused.

## Frozen correctness and refusal controls

Build only `ggml_ext_ops_test` and `llmp_owner_attention_bench` plus targets
required by the integrated check. Use an assigned Spark through `spark-job
--shared`; do not run locally. The original protocol had no assigned host; spark-b was assigned for execution.

`CommonOwnerAttentionSelectedValuesViewsAndReplay` must execute the actual
registry-selected IR plan through lowering and `BoundGraph::Run`, identifying
the common implementation in both the logical and physical plans. The initial
table covers all eight compiled widths at rows 1/9, H15/KV5 and three owners;
D128/256/512 additionally use fractional cap2.75, H10/KV2 and two owners at
rows 1/9. D80/R513/H1/KV1/C4 exceeds the old fixed prepass prefix. D192/H1/KV1
also covers a one-root descriptor. D256/H8/KV4/C2/cap50 and D512/H32/KV4/C4
confirm that automatic selection still runs the qualified implementation. Each cache is a nonzero-offset prefix view
of a real larger parent. Values use deterministic independent Q/K/V streams,
owner-specific masks, and an FP64 QK/softcap/softmax/AV oracle. All results must
be finite with NMSE <= 5e-4, the preexisting flash-attention tolerance.

Repeat through the same capture with changed Q/K/V and masks, poisoning output
and every funded scratch byte beforehand. Replay must equal eager output
bitwise and independently satisfy the FP64 oracle. Reject a one-byte-short
workspace before submission and leave its context usable. Reject overflowing
extents/addresses, stale/cyclic/short parents, unsupported/nonfinite caps,
mis-pitched operands, output/read overlap and cross-owner cache aliases.
Retain original failures and fix their causes; do not relax these criteria.
Existing owner tests cover qualified numerical, bounded, partial and whole-C12
behavior. Run the shared non-model set and affected Gemma area once on the
integrated source, as required by the repository workflow.

## Frozen coarse legacy screen

`llmp_owner_attention_bench <case>` is a baseline-compatible collector: build
its identical source and CMake target in the baseline and candidate. Cases:

| Case | D/H | Rows | Actual/cohort | Cap | Cells | Special path |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 256/8 | 1 | 2/2 | 0 | 512 | ordinary decode |
| 1 | 256/8 | 1 | 2/2 | 50 | 512 | softcap decode |
| 2 | 512/32 | 1 | 4/4 | 0 | 512 | group-eight decode |
| 3 | 256/8 | 33 | 2/2 | 50 | 1024 | multirow cap |
| 4 | 256/8 | 129 | 2/2 | 0 | 1024 | multirow no cap |
| 5 | 512/16 | 1 | 2/2 | 0 | 512/1024 | bounded roots |
| 6 | 256/8 | 1 | 1/5 | 0 | 512 | partial tail, offset4 |
| 7 | 256/8 | 1 | 4/12 | 0 | 512 | whole-C12 carrier |

The collector checks constant owner-specific V against its independent exact
answer (absolute tolerance 0.002), then exact eager/replay equality after output
and scratch poisoning. It records environment, registry identity, output digest,
fixture/scratch bytes, grid, query tile, group, threads, shared bytes and captured
node count. Baseline and candidate must match output digests, all geometry and
capture node counts for each case.

On one idle Spark, run three A/B/A triplets per case, under the supervisor's
GPU-exclusive lock, each job <=600 seconds. Each process captures eight complete
owner operations, uses 16 replays per sample, discards three warmups and reports
seven samples. Reduce each process to its sample median; divide candidate median
by the mean of its two baseline medians. Pass each case when the median of its
three triplet ratios is <=1.10. A baseline bracket differing by more than 10%
is invalid; keep its record and repeat that triplet once under the same protocol.
A second invalid bracket is a failed screen pending diagnosis. Stop on a wrong
output, geometry mismatch, resource overrun, failed completion or persistent
regression. No nsys, model download, throughput claim or whole-model speed
qualification is part of this screen.

Keep raw samples, native build/test logs, complete host/job receipts and binary
identities outside Git. Add only aggregate results and provenance here after
execution. The prepared protocol and original failures remain unchanged.

## Native failure provenance

Spark B uses SDK `aarch64-8486b6bf58a61039` (NVCC 13.4.92, Clang 22.1.8).
Job `owner-common-build-01` failed in generated host CUDA wrappers; explicit
return types fixed instantiation ordering without changing launches (RE-065).
Build02 compiled the CUDA unit and exposed old test integer-to-float conversions
plus one aggregate initializer warning. Build03 exposed the collector target's
missing CUDA include path. Both were repaired; build04 passed both touched
targets. These failures remain in the supervisor's external job logs.

`owner-common-focused-01` passed 12 legacy CTest identities and failed the new
selected-production identity at its first D64 case before execution: stateless
lowering excluded `fused.owner_attention`. The closed explicit-source operation
now passes that whitelist: `MakeOwners` resolves only tracked Q/mask/K/V sources,
not token segments or synthesized state. Index, placement, liveness and selected
recipe physical validation remain unchanged. Build05 passed this repair.

Focused02 refused the fixture's joined-segment input ports before execution;
the explicit-port fixture now sets its allocation owner to zero. No port guard
changed. Focused03 executed all 26 geometry subcases and their two changed-input
passes: all FP64 comparisons and exact eager/replay comparisons passed. Two
negative fixture assertions mistakenly perturbed an H1 singleton stride; the
negative control now perturbs observable D pitch and explicitly checks that the
singleton stride remains ignored. Numerical and storage bounds did not change.
Build07 passed these fixture corrections.

The final baseline-compatible collector was frozen before timing data with
SHA256 `29a479bb778e1e99e55652b26167c048b38d4948c05b4de9140d63462eb34bde`.
The baseline worktree is exactly the stated base plus this collector and its
CMake target/include setup. Native compile repairs to that setup occurred before
any timing. Run the first case0 A/B/A triplet before expanding the frozen screen.

`owner-common-focused-04` passed all 15 owner/cohort GPU CTest identities in
41.91 seconds: 14 existing controls and
`unit.GgmlExtOpsTest.CommonOwnerAttentionSelectedValuesViewsAndReplay`.
The latter contains 26 geometry subcases, not 26 CTest identities. All listed
compiled D variants executed in the selected common recipe; the two qualified
cases selected the original recipe. Both changed-input passes, FP64 oracle,
exact poisoned replay, one-byte-short funding and malformed metadata controls
passed. Shared non-model and affected model checks remain the integrated gate.

## Separate default-active corridor screen (fixed before execution)

The source audit found that dense Qwen2/Llama mappings set `scale_scores=true`
(`mappings/dense.cc`), so their nonunit attention score scale remains outside
this recipe. Qwen3.8 maps to `attention.qsa`, a separate operation. Gemma2's
cap50 decode with three or four owners becomes eligible for the common recipe;
its existing primitive owner pattern has the required tracked roots and masks.

The initial proposal additionally listed four Gemma4 equal-read C2 prefill
R128/cells1024 rows: D256/H16/KV8, D512/H16/KV2, D256/H32/KV16 and
D512/H32/KV4, all cap0/scale1. Before any corridor execution, the mapping audit
found `prompts_alone=true` in every default Gemma4 policy. Those four rows were
removed from timing before data: they are planner-eligible but not newly emitted
by the default scheduler. No new Gemma4 prefill speed claim follows.

The single retained row is actual Gemma2-2B geometry D256/H8/KV4, C4, R1,
512 padded cells, scale1, cap50. C3 is admitted but not separately speed-qualified.
`llmp_owner_attention_corridor_bench 0 primitive|common <external-output-prefix>`
first constructs the
component's per-owner state-view/MaskBuild/attention/reshape/join pattern under
the actual Gemma2 mapping policy and requires the owner rewrite plus named common
selection. Its execution graph lowers real explicit parent inputs through the
production planner, lowerer and BoundGraph. The baseline executes four individually
selected primitive attention operations plus their output joins; the candidate
executes one selected common owner operation. Complete work is all four owners'
D256*H8 outputs. Mask generation is outside timing in both arms; this is an
attention-operation comparison, not a whole-step or whole-model claim.

Both arms receive identical deterministic nonzero F32 Q and F16 K/V with
owner/head/column-dependent values and a 16-cell period (not constant V), from
nonzero-offset real cell-major parents. Q is packed [D,H,R,C], permuted to
[D,R,H,C]; roots are [D,KV,cells+1] views starting after one cell and permuted to
[D,cells,KV,1]. F16 masks are packed [512,32,1,4], causal with 512 visible cells
on pass0 and 509 on pass1; all padded rows are -Inf. Changed pass1 Q/K/V use a
separate deterministic sequence. The independent FP64 oracle sums equal cell
phases with exact multiplicities, applies QK/cap50/softmax/AV, and requires finite
outputs with NMSE <=5e-4 in both arms. Replay must match its own eager arm exactly;
paired arithmetic differences are recorded from both pass outputs as maximum
absolute difference and NMSE, not treated as bitwise failures.

Both arms fund measured activation placement and exact scratch, reject one-byte
short scratch without poisoning the context, poison scratch/output before replay,
and positively retire a provider fence before reading or freeing results. The
collector records actual logical/physical selection, fixture/output identities,
complete operation counts, capture nodes, workspace funding/peak and completion.
Each sample contains eight complete operations replayed sixteen times, three
warmups discarded and seven samples retained. Three primitive/common/primitive
triplets use process medians, with candidate divided by the mean of its two
bookend medians; the median of the three ratios must be <=1.10. A baseline bracket
above10% is invalid, retained and repeated once only; a second invalid bracket
fails. The first triplet is examined before expansion. No numerical or performance
bound may change after data; all triplets, including failures, are retained.

## Preliminary legacy screen results (before arithmetic repair)

Spark B, driver580.178.04, pinned CUDA13.4 SDK, baseline `34f1fe9d` plus identical
collector against candidate: all eight cases passed the predeclared <=1.10 median
ratio rule. All24 baseline brackets were valid; no retries occurred. Every
output digest, fixture/scratch allocation, grid/columns/group/threads/shared bytes
and capture node count matched. Dynamic-library hashes matched between arms.

| Case | Median ratio | Three triplet ratios |
| --- | --- | --- |
| 0 | 0.992219 | 0.992219, 0.981241, 1.005987 |
| 1 | 1.001741 | 1.001741, 0.984236, 1.006026 |
| 2 | 0.994707 | 0.948321, 1.110753, 0.994707 |
| 3 | 1.031972 | 1.017556, 1.031972, 1.082036 |
| 4 | 0.975578 | 0.975578, 0.946900, 1.062542 |
| 5 | 0.992083 | 0.992083, 1.024736, 0.973528 |
| 6 | 1.001889 | 1.001889, 1.000954, 1.004107 |
| 7 | 1.000014 | 1.000558, 0.999819, 1.000014 |

The case2 individual ratio1.110753 is retained; its case median passed the
unchanged rule. External receipts: spark-b jobs `owner-common-legacy-first`
and `owner-common-legacy-full`; raw triplets, binary/library hashes and snapshots
in `/tmp/llmp-owner-attention-u7a-20261030` on spark-b. Remote checkout Git metadata
belongs to the shared host, not these source arms: arm provenance is the stated
local worktree base plus the recorded exact file hashes and binary identities.

## Arithmetic review repair and fixed follow-up controls

The first arithmetic review found that merely checking an F32 reciprocal was
insufficient: the pinned tile scales Q with its half-rounded value. For cap1e7,
the rounded reciprocal is1.19209289551e-7, changing a unit QK score to1.19209;
cap1e8 rounds it to zero and cap1e-6 overflows it. The original2.75/50 values
and sparse masks did not expose this. This finding remains recorded; previous
build/focused/screen results above describe only the pre-fix source.

Patch0013 adds an explicit default-false template policy. The common capped
variant retains Q scale1 and transforms the F32 MMA score x as cap*tanh(x/cap).
For normal operands IEEE F32 division may produce zero or infinity, handled by
identity or saturation. Subnormal operands use IEEE double division so FTZ
cannot erase an operand. For |x/cap|<=2^-13, the relative correction is bounded
by ratio²/3<5e-9, below half an F32 ulp, and returning x avoids tiny-ratio FTZ.
For |x/cap|>=10, 1-tanh(10)<4.2e-9 similarly rounds to signed cap. Otherwise tanh
receives a normal finite argument; a double product and explicit nearest F32
conversion preserve subnormal results. No half cap whitelist is introduced.
All existing default-false instantiations preserve the original arithmetic.

The original26 cases remain in their original CTest identity. Their six
fractional-cap cases add two changed-input dense passes spanning nonneutral
cells in both256-cell halves. A separate
`CommonOwnerAttentionExtremeSoftcapValuesAndReplay` identity covers42 combinations:
D128/256/512, rows1/9, H10/KV2/C2, and caps1e-6/1e7/1e8/1e38/FLT_MAX/FLT_MIN/
minimum-subnormal. Each first uses an analytic two-cell unit QK control with
V2/0 (nonzero oracle norm even at tiny caps), then normal random Q/K/V, then two
nonneutral dense512-cell passes. All retain finite FP64 NMSE<=5e-4, exact own-arm
poisoned replay, changed-input, exact-funded and refusal controls; cap payload
bits are checked as F32. The source lock records patch and prepared-tree hashes.
The final focused union has16 CTest identities: the prior15 plus the42-case
extreme-cap identity. Final legacy/corridor timing must use the repaired binaries.


The repaired native build `owner-common-softcap-build-01` and focused job
`owner-common-softcap-focused-01` passed on Spark B: 16/16 CTest identities in
50.41 seconds, including 464 eager/replay independent-oracle comparisons in the
two common tests, maximum NMSE 2.64133e-7 against the unchanged 5e-4 bound.
The dense fractional-cap cases exercised real stream-K fixup fragments:

| D / rows | Blocks / tiles / KV tiles | Exact scratch bytes |
| --- | --- | --- |
| 128 / 1 | 80 / 20 / 4 | 338176 |
| 128 / 9 | 96 / 20 / 8 | 1622272 |
| 256 / 1 | 96 / 20 / 8 | 798976 |
| 256 / 9 | 96 / 20 / 16 | 3195136 |
| 512 / 1 | 96 / 20 / 8 | 1585408 |
| 512 / 9 | 48 / 20 / 16 | 3170560 |

Patch0013 SHA256 is
`1013e43f6c941bf3be723a27076b2ed967cdf1976b46a87fc69f76dded692159`;
the canonical prepared GGML tree is
`3f8f575fd0afbe46d8389b17cacb27de7cbc7d900f43b2eae49e69c70079e516`.
The final comment/collector-only rebuild `owner-common-final-build` passed.
Its test executable SHA256 is
`ab906e502ac6316ad966233c2298e8efda413a2bfe2b88cc19c94e5d982a6cdb`;
legacy collector executable is
`1906893af7e9273ba33c27b44f4d8448abc19f5e4599fe9b5c1c4a01dba7a566`;
corridor collector executable is
`2eb9e9c7aec7d1860d636ce3251b6f0b221a27f3f3464e8533b3ada9bc8f7e34`.
Logs and exact source/library manifests are external under
`/tmp/llmp-owner-attention-u7a-20261030` and the named supervised Spark B jobs.
The final repaired-binary timing gates below qualify these binaries; the
preliminary table remains a separate historical result.


## Final repaired-binary operation screens

Spark B, driver580.178.04 and the same pinned SDK, final reviewed production
source: all eight legacy cases passed. All24 brackets were valid, with no retry
and no individual ratio above1.10. Every declared output/fixture/funding/launch
and capture check passed; baseline/final dynamic-library identities matched.

| Case | Median ratio | Three triplet ratios |
| --- | --- | --- |
| 0 | 1.014295 | 1.014295, 1.007068, 1.020438 |
| 1 | 0.994214 | 1.007525, 0.985231, 0.994214 |
| 2 | 0.996566 | 0.992001, 1.023757, 0.996566 |
| 3 | 0.999009 | 0.999009, 0.983626, 0.999714 |
| 4 | 1.011505 | 1.036369, 0.956179, 1.011505 |
| 5 | 1.003945 | 1.014242, 0.979292, 1.003945 |
| 6 | 1.010115 | 1.010115, 1.020016, 0.995132 |
| 7 | 1.000866 | 0.996261, 1.001397, 1.000866 |

The slowest individual legacy ratio was1.036369 (case4, triplet0); its next
ratio0.956179 and case median1.011505 are retained. No invalid or inconclusive
triplet was discarded. Jobs: `owner-common-final-legacy-first` and
`owner-common-final-legacy-full`.

The separate default-active Gemma2 C4 screen passed its unchanged median<=1.10
rule, with all three valid brackets and no retries:

| Triplet | Primitive A / common / primitive A (us) | Ratio |
| --- | --- | --- |
| 0 | 30.467750 / 26.220999 / 31.191500 | 0.850513 |
| 1 | 30.494500 / 26.147500 / 30.466751 | 0.857840 |
| 2 | 30.469500 / 26.365250 / 30.497250 | 0.864906 |

Median ratio0.857840 is an operation result, not a whole-model claim. Actual
baseline selection was four `ggml.flash_attn_ext.vec_d256` operations and three
`ggml.concat` joins; candidate was one
`llmp.flash_attn.owner_roots.mma_common`. Each complete operation produced8192
F32 elements. Primitive/common activation bytes were8634368/8601600; exact
scratch grants16640/798976, observed peaks16512/798976. Eight-operation captures
held112/24 nodes. Both changed passes met independent FP64 NMSE<=5e-4:
maximum primitive2.135243e-13, common1.031125e-7. Paired maximum absolute
difference2.749637e-5 and NMSE1.031693e-7 were recorded without requiring
cross-arm equality. Own-arm eager/replay equality, output/scratch poisoning,
input/output disjointness, one-byte-short refusal, actual default planner
selection, changed inputs and positive fence retirement all passed.

Two collector failures occurred before any corridor timing data and remain in
external logs. `owner-common-final-corridor-first` refused its synthetic planner
fixture: it constructed one-row masks interleaved with owner attention, whereas
production BuildStep constructs padded32-row masks before all attention groups.
The collector now mirrors that order and padding. The next job
`owner-common-final-corridor-first-repaired` passed selection but failed poisoned
replay: staged inputs were legitimately recycled after their last read while the
collector expected repeated operations to reuse them. Both arms now explicitly
Keep their Q/mask/cache-parent roots and assert disjoint input/output spans.
These collector-only repairs changed no production code or comparison bound;
the passed final legacy screen remains valid. Both failed binaries/logs remain
external, with zero numerical/timing qualification claimed from those failures.

The repaired collector source SHA256 is
`3b8de33f63ea2e6d593987ff76f5b884d94bf1d5c8b5180e059e04d9b03a36a6`,
executable SHA256
`153583a73422981cccd5a81b42dd73252a581368c3f9cff6b0d3a8fefcc13f51`.
Passing jobs: `owner-common-final-corridor-first-kept` and
`owner-common-final-corridor-rest`. Raw samples, both-pass F32 output receipts,
fixture/output digests and every triplet remain outside Git under
`/tmp/llmp-owner-attention-u7a-20261030` on Spark B and the workstation.
The reviewed16-test/464-comparison arithmetic evidence remains unchanged;
final integrated shared/model gates pass in the merged verification below.

The merged setup checks exposed two obsolete Gemma4 selection assertions.
The fixtures deliberately enumerate joined C2 equal-row prompts although
default `prompts_alone` scheduling excludes them. They now verify the common
recipe and actual Q/KV/mask geometry for those synthetic prefill shapes,
legacy decode priority, negative forms and unchanged default scheduling.
This correction changes tests only and adds no default speed corridor.

## Merged verification

Both Spark native builds, 4,082 unique shared checks, 168 affected-model checks
and 278 scoped x86 CPU controls pass, with no skips. The shared result combines
the final 3,572 CPU checks with 255 GPU checks per Spark; the two CPU-only
assertion repairs leave each host’s 37 GPU executables byte-identical. This is
not a new GPU rerun or a claim of cross-host binary identity. See the
[merged verification record](../../m35-record.md#memory-modes-and-u1u10).

## Spike 9: U7a Dynamic Carriers and Runtime Head Sizes (2026-10-31)

1. **Dynamic Carriers & Cohorts:**
   - Raised `ir::kMaxOwnerCohort` from 64 to 255 matching segment identity domain `0..254`.
   - `Lowering::MakeOwners` preserves `p.offset` on `llmp.flash_attn.owner_roots.mma_common` for multi-carrier cohorts produced by `OwnerRewrite`.
   - Post-`Bind()` validation in `LowerStep` checks `CheckFlashAttnOwnersCommonNode` and `CheckFlashAttnOwnersNode`.
   - `Bounded` static assertion in `fattn_owner_kernel.cuh` relaxed for `Common` to enable `flash_attn_owner_f16` with `Bounded=true` on compiled MMA heads.
2. **Runtime Head Sizes & Unaligned Cell Counts:**
   - Extended `OwnerCommonShape` and `AcceptsOwnerAttentionCommon` to admit runtime heads (`OwnerHeadDimValid`), bounded roots, and non-256 cells.
   - Compiled MMA heads run `flash_attn_owner_f16`.
   - Non-compiled heads/softcap/unaligned cells run `flash_attn_owner_runtime_f16` with online softmax, warp-coalesced loads, and early mask-infeasible prune.
