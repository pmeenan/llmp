<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared selected-product row layouts

This bounded U7a slice removes logical row/batch stride ordering from the
shared format-decoder products. A single checked span proof sorts live axes
by their physical strides, requires disjoint rows and the float4 alignment
used by `templates.cuh`, and rejects overflowing extents. Singleton axes do
not constrain storage; a one-row launch supplies its canonical unused row
pitch. Capability selection and physical binding use the same proof. Binding
also checks logical/physical dimensions and the complete readable input and
output spans. A reused GLU weight is permitted; an output alias is refused.

The inverse-RoPE grouped-product matcher delegates encoding acceptance to
its candidate capabilities while retaining complete primitive-definition,
closure and ownership authentication. The qualified Q8 output-A kernel,
its launcher, its geometry and its scratch/padded-output contract are
unchanged. This slice broadens selected primitive execution, not that fused
kernel. No checkpoint, new-shape performance or whole-model claim follows.

## Prospective regression screen, 2026-10-30

Fixed before any measurements: baseline `34f1fe9d` and candidate use the
identical `benchmarks/selected_product_rows.cc` collector. On one exclusive
GB10 run three A/B/A triplets for each of rows 8 and 64, K512, N256 and two
weight matrices. These are existing contiguous BF16 selected vector and
matrix paths. Each process warms four calls and reports the median of seven
samples, each 64 uncaptured selected calls timed on the host through stream
completion. This includes the changed per-call validation; capture timing
would conceal it. Every sample overwrites poisoned outputs and must satisfy
the independent constant formula exactly. Calls require zero pool scratch
and report two launches.

Each triplet must have candidate time divided by the mean baseline bookends
at most 1.10, with baseline movement at most 5% (absolute difference divided
by their mean). Report individual failures; do not pool across candidates or
retry until passing. The screen establishes only preservation of these two
old paths. Record source/binary hashes, host, driver, toolkit, all process
medians and completion status with results. The results below follow this
unchanged protocol.

Focused controls cover every physical axis permutation, padding and singleton
axes, overlap/misalignment/overflow refusal, and every decoder's selected
lowering. GPU tests start with primitive graphs, select named production
products over interleaved groups for BF16, Q8_0, split NVFP4 and scale-atom
MXFP8, and compare independent F64 products. They check exact activation
funding and one-byte-short refusal, stale/short/aliased bindings, foreign
source/implementation identity, and capture replay with changed input values
and poisoned output. Existing packed/pitched, mixed GLU and output-A partial
row tests retain their original scope. Native verification passed as recorded
below. The integration tests execute `Plan → LowerStep → SelectedCall::Bind
→ BoundSelectedCall::Run` and replay CUDA graphs; this is not a qualification
of the complete `BoundGraph` lifecycle.

## Results, 2026-10-30

Spark A, NVIDIA GB10, driver 580.178.04; pinned AArch64 SDK
`aarch64-8486b6bf58a61039`, CUDA 13.4.92, Clang 22.1.8, CTest 4.4.3.
The touched native targets built successfully (53 Ninja steps). All 21 focused
tests passed without skips in 5.57 seconds, including selected lowering,
actual production selected-call execution, refusal and poisoned replay, and
the unchanged Q8 output-A partial-row path. Independent whole-change
adversarial review found no actionable defect; a separate small-layout
enumeration checked 13,824 cases, with 3,968 accepted and no span/overlap
mismatch. The shared suite and touched model checks remain the integrating
agent's merged-tree gate.

The representative vector triplet passed before the other five ran. All 18
processes completed successfully under exclusive supervised jobs, with no
source changes or build overlap, zero scratch, two launches per call and
output value 1. All six triplets passed the predeclared limits without retries.
Times below are microseconds per selected call, including host validation
and stream completion.

| Rows | Triplet | A before | Candidate | A after | Candidate / mean A | A drift |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 1 | 12.331953 | 12.333453 | 12.333203 | 1.000071 | 0.0101% |
| 8 | 2 | 12.315203 | 12.326703 | 12.331953 | 1.000254 | 0.1359% |
| 8 | 3 | 12.331953 | 12.332953 | 12.316453 | 1.000710 | 0.1258% |
| 64 | 1 | 32.815125 | 32.790375 | 32.787875 | 0.999661 | 0.0831% |
| 64 | 2 | 32.794375 | 32.794875 | 32.790875 | 1.000069 | 0.0107% |
| 64 | 3 | 32.810625 | 32.812625 | 32.787625 | 1.000412 | 0.0701% |

This is a coarse preservation screen for two existing BF16 paths, not a
new-shape speed claim. The specialized output-A kernel is unchanged.

Provenance (SHA-256):

- Baseline: `34f1fe9de68dabcc9a2774cd8ff38b8334a1ec37` plus only the identical
  collector and its benchmark target registration. Source manifest (3,050
  files): `669fda76a5a1f5ee34b6f43ebe2737da47486da82f5f3eb1a91f743583af2a62`.
- Candidate source manifest (3,052 files):
  `51b8f03c5803fdeade8bbcb2810332f00c31fa0fe322b3e02df8ed588ca6a4b8`.
  This identifies the measured source before these documentation-only results.
- Identical collector:
  `31ef630454af191493c39d2be150f1c8629710e1543f1118e37469c5409589a2`.
- Baseline executable:
  `a57d2da42983ba0190332c7b76383330461884a79ef75a3c031539e1f08ce393`.
- Candidate executable:
  `63bf0031a5440abf029ef999f464e20ee215e740149ab45979cdbffbdb5e9cbb`.

Raw process JSON and source manifests remain outside the repository under
workstation `/tmp/llmp-u7a-rows-w4d4rehb` and Spark A `/tmp/llmp-u7a-rows`.
Supervised job receipts are `u7a-rows-build-01`, `u7a-rows-focused-01`,
`u7a-rows-baseline-build-01`, `u7a-rows-screen-first` and
`u7a-rows-screen-rest`, all positively waited to exit zero. Full local receipt
copies and the focused CTest log are in the workstation scratch `receipts/`.
Sources were checked against their manifests, with the baseline rechecked
after measurement and the candidate rechecked before recording these results.

## Next: whole-weight regrouping with physical-part authority

The actual `attention.mqa` contract declares `out_a` as flat
`[head_dim*heads/groups, output_rank*groups]` (`src/components/mqa.cc`)
and its graph reshapes the weight to `[per,output_rank,groups]`. The
DeepSeek/DSpark mapping imports `attn_output_a.weight` unchanged. The accepted
DeepSeek GGUF checkpoints and Q8_0 drafter therefore cannot be represented by
only a synthetic stacked-leaf test. The current Q8 fast path remains their
qualified specialized implementation; this slice does not extend its scope.

The next shared contract should authenticate an unchanged whole-weight
reshape and carry both the original stored `TensorFormat`/physical parts and
an explicit logical-matrix to original-row-range mapping to the selected
product. The decoder continues to own original matrix/row indexing and tensor
scales. Binding proves every mapped range and physical part, source identity,
shape, alignment and completion lifetime; a logical reshape must never create
fictional physical parts. This supports row-addressable flat split formats
without expanding weights or materializing a grouped copy.

Formats whose physical interpretation changes with the regrouping need
format-owned transformation rules. Scale-atom row padding can differ between
one flat matrix and several smaller ones. A tensor scale shared by the flat
matrix must remain shared unless an explicit lossless transformation duplicates
it. EXL3's input/output sign vectors and rotation/tile geometry cannot be
split by an element-count argument. When an encoding cannot represent the
row mapping directly, the native importer should apply a declarative, lossless
matrix-regroup transform and publish canonical grouped parts; the component's
role contract must accept those groups directly. Regeneration and changed
artifact identities are permitted by D-121. Qualification then uses actual
accepted artifacts and their original encoded values, covering each affected
format separately. Current view APIs are a supporting implementation task,
not a reason to defer that checkpoint coverage.

## Merged verification

Both Spark native builds, 4,082 unique shared checks, 168 affected-model checks
and 278 scoped x86 CPU controls pass, with no skips. The shared result combines
the final 3,572 CPU checks with 255 GPU checks per Spark; the two CPU-only
assertion repairs leave each host’s 37 GPU executables byte-identical. This is
not a new GPU rerun or a claim of cross-host binary identity. See the
[merged verification record](../../m35-record.md#memory-modes-and-u1u10).
