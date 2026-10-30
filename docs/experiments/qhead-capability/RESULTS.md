<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Q-head capability results — 2026-10-30

The bounded shared F32 suffix-RoPE fusion passes nine focused native tests
on Spark B and the six-case legacy regression screen. Four timing cases
passed initially; the two 65-row cases needed the protocol's single unchanged
repeat because their baseline bookends moved more than 5%. A separate two-case
C1 comparison also passes with bitwise native outputs and operation-time ratios
0.795472–0.823284. No general new-shape or whole-model speed is claimed. Main's
integrated native/shared/model checks also pass as recorded below.

## Numerical scope and the retained failure

The first generic kernel used 256 RMS threads at every width. The original
independent scalar-reference test failed its absolute `3e-5` bound at width
1026, suffix 1024, three token rows: maximum error `3.0502677e-5`. Diagnostic
comparison established the **same maximum discrepancy in the existing
unfused CUDA primitives**. That scalar oracle is correct: `ir/op.h` defines a
rounded-F32 ideal and permits CUDA fast-math approximations. The failed
nonzero scalar gate has not been relabeled as passing or raised to `4e-5`.

The same diagnostic found candidate/native differences up to `3.57627869e-7`
at width 1026 because native RMS switches to 1024 threads at width 1024.
The final generic kernel follows native's 256/1024-thread selection. Before
rerunning, independent review accepted a distinct fusion criterion: bitwise
identity to the incumbent CUDA primitives on every original fixture, plus
independent zero-position/RMS scalar controls at the unchanged `3e-5` bound.
All original nonzero positions and inputs were retained. The zero-position
revision includes nonzero values in the minimum-width singleton head.

Final results: candidate/native outputs are bitwise equal for all tested
widths 2, 6, 66, 258, 514 and 1026, with heads 1, 2, 3 and 5; rows include 1,
3, 7 and 21,846 (65,538 flattened heads, crossing the 65,535-block grid).
Independent zero-position maximum error is `2.38418579e-7`. The original
nonzero scalar discrepancy `3.0502677e-5` remains observable and recorded.
All candidate, native and reference values are checked finite. Joined owner
views and changing inputs/positions survive stable-address replay; outputs
are NaN-poisoned after the direct control, then inputs restaged and the
existing captured graph replayed and positively retired before comparison.
A replay that does no work cannot pass.

The remaining focused controls cover concrete geometry/encoding/stride and
alignment admission, bounded parent views and stale addresses, aliases,
selected primitive-to-fusion plans, funded storage and short-allocation
refusal, owner/liveness matching, native long-position bitwise output,
F16 rounding, and the legacy 4096-row serving-plan corridor. All nine tests
passed without skips in 5.84 seconds. The first compile also caught an
expanded 40-byte parameter structure overflowing the common 32-byte payload;
Q-head now uses the available bytes 24..63 with header-protecting static
assertions. No pointer-backed metadata lifetime was introduced.

## Legacy regression screen

The [prospective protocol](README.md#prospective-regression-protocol-before-any-timing)
was frozen before timing. Each arm captures 16 identical legacy kernels,
uses 8 replays/sample, discards 3 warmups, and retains 7 paid samples. The
ratio is candidate median divided by the mean baseline medians. Limits are
ratio <= 1.10 and bookend movement <= 5%; they were never changed. All 24
processes (18 initial plus 6 repeat) exited successfully, with matched output
hashes, finite outputs, exact poisoned capture replay, the expected paid
kernel count and positive fence retirement. Scratch is zero in every arm.

Initial screen, median microseconds per kernel:

| Rows | Output | Before | Candidate | After | Ratio | Bookend movement | Result |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 16 | F32 | 5.251500 | 5.253000 | 5.263250 | 0.999168 | 0.2235% | Pass |
| 65 | F32 | 24.204250 | 25.072251 | 22.660250 | 1.069989 | 6.5892% | Inconclusive: drift |
| 2048 | F32 | 2323.089838 | 2343.758821 | 2317.140818 | 1.010191 | 0.2564% | Pass |
| 8192 | F32 | 9233.646393 | 9221.784592 | 9218.476295 | 0.999536 | 0.1644% | Pass |
| 65 | F16 | 14.475500 | 14.549000 | 15.252500 | 0.978808 | 5.2274% | Inconclusive: drift |
| 2048 | F16 | 1713.725448 | 1720.055461 | 1713.259459 | 1.003830 | 0.0272% | Pass |

The two noisy cases showed different baseline levels between processes and
occasional within-process outliers. No other supervised or unattributed GPU
work was present; post-run counters showed 43 C and the idle 208 MHz clock.
These counters do not establish a cause for the earlier drift. The protocol's
one bounded repeat kept the binaries, inputs, sample counts and limits
unchanged; the initial observations remain above.

| Rows | Output | Before | Candidate | After | Ratio | Bookend movement | Result |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 65 | F32 | 21.726999 | 22.766501 | 20.682000 | 1.073664 | 4.9282% | Pass |
| 65 | F16 | 14.445750 | 14.391000 | 14.432500 | 0.996667 | 0.0918% | Pass |

## Provenance and limits

- Baseline source: `21e36ca329b40e9b06ce86228f004fb4144e1a3f`, with only the
  identical `qhead_bench.cc` collector and its CMake target added. Candidate:
  that same base plus this isolated Q-head change. The warm Spark checkout's
  Git metadata still named `61f8426f`; complete per-file source manifests,
  not that incidental version label, identify the executed source mirrors.
- Host `spark-b` / `spark-56f5`, NVIDIA GB10, AArch64 Linux kernel
  `7.0.0-1019-nvidia`. SDK `aarch64-8486b6bf58a61039`; native
  `spark-native`, core profile, RelWithDebInfo, locked sources without
  overrides. Collector CUDA driver API version 13000, runtime 13040.
- Source-lock SHA-256:
  `aac86cd34c04df6112c5bf60cf0da425e0f363d52277748af3bd23b52bd5a939`.
- Baseline executable SHA-256:
  `539e3ec7418f1c25ab8b645733af2d493ed1f26432c3cadd3ed0fcd753923485`.
  Candidate executable:
  `80b34e718c184c0b40e97c4e4a03a10f5523886ea87dd8e816e2446fdffb18c6`.
- Complete baseline/candidate source-manifest SHA-256:
  `e1e355d48de56a551784120deee3e95f3f6dde82c880aa3ba9fdd3440208e94a` /
  `90423bc31a2ae15baa01bda0c7e5ca9066a09d1ca53f129fd1f50252134d527b`.
  Candidate source guards matched before and after execution. This results
  report and final status documentation were written afterward.
- Original protocol snapshot SHA-256:
  `c226de3d13311c633e65a3d44d1d0d9662c3014e6486bac7a341dcc287afddc3`.
  Separately declared native-equivalence amendment, before verification:
  `091cf8b1e4fd646a61f5440508892f94e8bd1fc009039d839a2d1f37690860be`.
  Their legacy timing sections are byte-identical.
- Qualified CUDA body is byte-identical, SHA-256
  `08f154d5aff3a62cb81d2fbf026ecbff04ada1cb9826599c7dc9a27c5c9bab8a`;
  whitespace-normalized F32/F16 launch calls are identical, SHA-256
  `3b8562f758d1afcfd10820d7da43f032488ef83abd9780692e5e4148f017414e`.

The installed supervisor ran builds/functions as shared jobs and timing as
exclusive jobs, each bounded to 600 seconds and positively waited. Frozen
binaries, their hard-linked cuBLAS libraries and hashes, source manifests,
build receipts, initial failed compile/numerical logs, successful focused
logs, protocol snapshots and every timing sample remain outside the repository
under `/tmp/llmp-qhead-u7a` on Spark B; compact receipts also exist at that
local path. They are temporary milestone evidence. This aggregate does not
depend on keeping those raw files indefinitely.

Output allocation sizes and SHA-256 identities (equal in all compared arms):

| Rows | Output | Total fixture bytes | Output SHA-256 |
| ---: | --- | ---: | --- |
| 16 | F32 | 4194560 | `b243cf8a795a858ebd458fc681806e0c88c0c5bd55abd2190b4a28aefc0e595a` |
| 65 | F32 | 17039872 | `6f20efb553a75ef9140e44673b6716b7885b811c63953580b22cf350b4bba50a` |
| 2048 | F32 | 536879104 | `0646e62e66ca68e67749fbe4b20a1e6da0dd5728e025342a72e2056a05da6f67` |
| 8192 | F32 | 2147516416 | `408397ea43c09b9800bfd54bc07240da82181cc3e606e5f6ac2b7dd9eab52e06` |
| 65 | F16 | 12780032 | `d19e7eabcafb9c774ba0e2e1f940a9f684726c3f3867d5a75184a17c455ea212` |
| 2048 | F16 | 402661376 | `4459bd7a89005ecdd192e8977ba2f7cf6238a978348c7de2330364fdddbd9d62` |

## Integrated verification

Main built the combined mul1, QSA-indexer and Q-head source natively on both
Sparks. All 4,067 unique shared tests and the exact 125-test affected-model
union pass, with no failures, errors, skips, duplicates or omitted cases.
The model union contains 50 EXL3/dense/serving controls, 40 Qwen3.8 controls
and 35 DeepSeek/DSpark controls. Two malformed runner attempts executed zero
tests and are excluded; corrected jobs produced seven fresh, exact XML reports
and positive supervisor completion.

Workstation checks ran under `hostlock shared`: formatting, pinned REUSE,
2,679-file headers, 745-file portability boundaries and 230 freshly rebuilt
focused CPU tests pass. The first CPU configure needed the declared source
preparation task; preparation and the final fresh build/check completed.
The 31-path production/build/test manifest SHA-256 is
`bdbf62a9b142dea7d96b23821191f6eb055d51b01fcc732dd2ca429f920477b1`.
Main independently audited exact shared/model coverage; the final model audit
SHA-256 is `3368abd65725750197193aa7fb477416eb782c2d0c93ab1170e94a1e6a480321`.
These integrated checks supplement the isolated operator measurements;
they add no checkpoint-quality or whole-model speed qualification.

## Additional C1 production-operation screen

The new positive-row admission makes existing DeepSeek C1 queries select the
generic fusion. `components/mqa.cc::Emitter::Query` builds the packed query
heads and emits unweighted RMS plus suffix RoPE; `RmsNormRopeTailMatch` and the
serving policy impose no 16-row minimum. The old capability rejected this
case. This additional prospective screen closes that operation-level gap;
it makes **no whole-model throughput claim** and does not cover all rows below
16. The original legacy results and ideal-scalar failure above are unchanged.

Spark B ran the scratch collector against 48 individually frozen link-library
artifacts from the completed merged native build. It compiled on the first
attempt. Both arms used those same libraries, device, binary and production
component → planner → lowering → bound-recipe path. Primitive selection and
lowering were exactly `ggml.rms_norm` then `ggml.rope.ext`; generic selection
and lowering were exactly `llmp.dsv4.qhead`, F32, with the legacy predicate
false. All recipe arities were one. Both use `[512,64,1]`, suffix 64/offset 448,
epsilon `1e-6F`, position 4096 and the identical deterministic input.

Production parameter provenance: `spec/mappings/dsv4.cc` maps YaRN metadata
only to compressed `c/h` layers; window `w` layers keep MQA's factor-one,
context-zero and zero-beta defaults. The published profile in
`tests/support/families/dsv4.h::Dsv4Flash` supplies the two bases and compressed
factor/context/betas. Production `MakeRopeParams`, with
`inverse_attn_scale=true` as MQA specifies, computes the exact F32 values:

| Case | Base | Scale | Extension | Context | Attention F32 bits | Betas |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Window/plain RoPE | 10000 | 1 | 0 | 0 | 1065353216 (1.0) | 0/0 |
| Compressed/YaRN | 160000 | 1/16 | 1 | 65536 | 1061711329 (`1/(1+0.1F*log(16.0F))`) | 32/1 |

All six processes passed finite, bitwise primitive/generic equality; exact
selected/lowered work; quiet-NaN poison followed by replay of the actual
capture; unchanged input/position checks; and positive provider completion
and retirement. Captures contain 16 complete operations: 32 primitive kernels
versus 16 fused kernels. Allocation extents are 393472 and 262400 bytes,
respectively, with zero launch scratch. Each sample executes eight replays,
with three warmups and seven paid samples. Every stderr file is empty.

| Case | Primitive before ns/op | Generic ns/op | Primitive after ns/op | Ratio | Bookend drift | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Window/plain RoPE | 2337.000100 | 1923.499978 | 2335.750032 | 0.823284 | 0.0535% | Pass |
| Compressed/YaRN | 2403.500024 | 1923.750038 | 2433.249960 | 0.795472 | 1.2302% | Pass |

Both pass the separately frozen ratio ≤1.10 and drift ≤5% bounds on the first
A/B/A round; no repeat was needed. These are complete-operation medians,
not per-kernel medians. The result qualifies this C1 operation comparison only.

Compact provenance:

- Host `spark-b` / NVIDIA GB10; driver API 13000, CUDA runtime 13040.
- Collector SHA-256:
  `3fabfb37f9a6c41adf4b809c86c632501e71be9c38aaa009d162824b7add3084`.
- Frozen prospective protocol SHA-256:
  `16f3ab6bc7a13ebcc55ca61ebff416bf3c8a688b5c5c35f057ef84c348fdbac5`.
- Executable SHA-256:
  `a2ea1a8ff7095a56067b50addfa7a90846489285e290fd93fa5ac7e0a3571684`.
- Collector build receipt, including exact compile/link commands and all frozen
  library/source identities, SHA-256:
  `7514703b90ec8fdb185d873c8c844e8c5c51733bb08c7fa975f324df18310bf6`.
- Completed native build receipt SHA-256:
  `8e7d2aee119042d45716a71234c076a16027cbfd312147156888f54aa81a3f68`.
- Merged 31-file source guard SHA-256:
  `bdbf62a9b142dea7d96b23821191f6eb055d51b01fcc732dd2ca429f920477b1`;
  all entries matched before work, after linking and after the screen. No
  source-tree or build-target changes, synchronization or baseline rebuild.
- Registry digest:
  `b07066c37db5dea9accd49612dbadf7fec91d445dcb90da447a135bc6647e217`.
- Input SHA-256:
  `ed287637f859d5a78ca05eb840dee4bd16eb7240d0ffb5dcb269babf4453d7de`.
- Window output SHA-256:
  `c2792033520578a68a88043ccd5c4a18be47e2cdd4cfb755f101244ea2803a31`.
- Compressed output SHA-256:
  `c437635141cc5954cf4759775af72b9c272063d37d9b73eaefec1140dcc46cd2`.

The installed supervisor jobs `qhead-c1-build1` (shared) and
`qhead-c1-screen1` (exclusive) were each bounded to 600 seconds, positively
waited and completed rc 0. Scratch evidence is
`/tmp/llmp-qhead-u7a/c1/` locally and on Spark B: `PROTOCOL.md`, collector,
`build-receipt.json`, `native-build-receipt.json`, `initial/summary.json`, all
six `initial/*.{jsonl,stderr,receipt.json}` files, source guards, and local
`build-supervisor.log` / `screen-supervisor.log`. Frozen libraries and executable
remain on Spark B. This temporary evidence follows the milestone retention
policy. Spark B was explicitly released after its final source guard and idle
check; subsequent work there does not affect the frozen artifacts.

Main independently recomputed all six C1 receipts; the audit SHA-256 is
`4989abefc675ba388b7a83e52cd52c93d09f045a6c7561c78c1a035935011d1f`.
