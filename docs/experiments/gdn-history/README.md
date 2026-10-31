<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Shared GDN history: prospective check

Status (2026-10-30): native focused checks and the frozen legacy screen pass on
Spark A, including real U64-tail execution. Independent repair review and
merged-tree gates pass. [Results and provenance](RESULTS.md).
The timing section below was frozen before measurements.

The slice removes the eight-tap software whitelist using the same checked
geometry in capability admission, construction and binding. Positive F32/BF16
rows, U32 taps and signed-byte-representable input/history storage are required;
short chunks require old F32 history. Current parent containment, packed layout,
alignment and output/read disjointness are checked at binding. Qualified geometry
retains the original body and launch; a grid-stride U64 copy handles geometry
outside its signed-int index/launch domain. The production lowerer authenticates the exact selected recipe and its original
and materialized history closure before allowing wide dimensions. A direct
history or independently recognized standalone Commit chain must retain exact
mapped leaf provenance, strides, owner and view extent. Other actual consumers,
including CacheStore, keep their indexing limits. This is not a global widening
of primitive limits, and a U32 tap count alone does not guarantee a complete
state-commit pipeline is supported.

External state addresses remain the caller's ownership contract. This slice
checks per-node output/read aliases and typed owner/view identity; it does not
promise rejection of arbitrary cross-owner external-address aliases. State stores,
completion fences and capture ownership use the existing execution machinery.
The recurrence's 16-token crossover and convolution/norm-gate recipes are unchanged.

## Correctness controls

Five new GoogleTest cases (and the adjusted existing short-history control):

- `GgmlLowerQwen38Test.GdnHistoryCapabilityUsesCheckedGeometry`: 18 logical
  tap/row/encoding combinations (taps 3/9/14, rows 1/taps/taps+3, F32/BF16),
  missing-history/type/zero/overflow refusals, exact signed-byte and U32 bounds,
  signed launch and `rows+j` limits, and cross-owner state/view refusal.
- `GgmlLowerQwen38Test.GdnHistoryWideLoweringAuthenticatesTheSelectedClosure`:
  actual LowerStep metadata for direct and matched Commit histories with rows
  above INT32_MAX, plus malformed map/provenance, source stride/owner/extent,
  mixed-consumer and CacheStore refusals. No giant payload is allocated here.
- `Qwen38FastTest.GdnHistoryChecksGeometryAliasesAndCurrentParentBounds`:
  invalid construction, output aliases with rows/old history, malformed strides,
  insufficient current parent extent, stale parent address and U32 parameter
  encoding without allocating huge payloads.
- `GgmlGdnHistoryGpu.SelectedTwoOwnerCommitsAndPoisonedChangedInputReplay`:
  12 production geometry/encoding combinations (taps 9/14, rows 1/taps/taps+3,
  F32/BF16), each with two owners and three changed-input/state revisions.
  F32 selects the actual standalone Commit pattern; BF16 explicitly exercises
  its physical history input contract. Both use planner selection, production
  lowering, exact/one-byte-short activation funding, separate state stores and
  direct/captured execution against an independent history-tail reference.
  Destinations are poisoned before each revision. These are 12 cases inside
  **one** CTest, not 12 CTests. No whole-component BF16 numerical claim follows.

- `GgmlGdnHistoryGpu.RealWideTailUsesU64AddressingAndPoisonedReplay`:
  separately funded BF16 backing of 4,294,967,326 bytes, with only the consumed
  28-byte tail uploaded. All 14 input element indices exceed INT32_MAX. The
  direct production constructor/checker/recipe, current-parent refusal and two
  poisoned changed-input replays use positively retired ownership. This is an
  additional verification probe, not a wide-throughput measurement.

Build targets: `ggml_lower_test`, `ggml_lower_qwen38_test`,
`qwen38_fast_test`, `ggml_lower_dsv4_gpu_test`, `llmp_gdn_history_bench`.
Preserve actual CTest totals separately from internal geometries. The existing
global-index and hidden-attention-stride controls also remain in the focused set.
Independent review and broader shared/affected-area checks remain required
before landing.

## Frozen legacy regression screen

Compare the candidate with `1153291a1457fe0396f45921d2f28010b5cf03b0`, adding only
the identical `gdn_history_bench.cc` and its CMake target to the baseline.
Use separate build directories, the same pinned sources/toolchain and one Spark;
record source revisions, harness hashes, build receipt and device/driver/runtime.
Run under an exclusive GPU job, with no overlapping build or measurement.

Four cases, each with channels 10240 and taps 3:

| Rows | Input encoding | Old history |
| --- | --- | --- |
| 1 | F32 | supplied |
| 1 | BF16 | supplied |
| 64 | F32 | omitted |
| 64 | BF16 | omitted |

Invoke `llmp_gdn_history_bench <rows> <f32|bf16>`. Each invocation validates an
independent bitwise reference, records an output digest, captures 64 history
launches, checks poisoned-output replay and uses 32 graph replays per event
sample. Three warmups precede seven recorded samples. It checks outputs after
every timed sample and observes a provider completion fence before release.
No checkpoint is needed and the collector never runs under CTest.

For each case run one A/B/A triplet (baseline/candidate/baseline). Compare the
candidate median with the arithmetic mean of the two baseline medians. Pass at
ratio <= 1.10. Baseline bookend drift is `abs(A2/A1 - 1)` and must be <= 0.05;
this fixed coarse threshold keeps baseline movement below half the regression
allowance without adding a calibration protocol. If drift alone exceeds 5%,
allow one complete repeat after checking host contention; retain both triplets.
A ratio failure with acceptable drift fails the screen and needs investigation,
not further repeats. Each of the four cases must pass independently. These
small operator screens establish neither new-shape throughput nor model speed.

Aggregate measurements and provenance are in [RESULTS.md](RESULTS.md); raw logs
stay outside the repository.
