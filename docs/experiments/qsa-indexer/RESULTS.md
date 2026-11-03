<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# QSA indexer capability results

The bounded indexer slice passes native correctness and all nine prospective
legacy regression triplets. Dimensions and head counts now follow checked
storage and launch capabilities; qualified 128-by-4 scoring and selection
remain unchanged. This does not qualify new-shape throughput or whole-model
speed, or close the attention/preparation/pooling/schema limits listed in the
[protocol](README.md#remaining-work).

## Source and environment

Both arms start at `21e36ca329b40e9b06ce86228f004fb4144e1a3f`. The baseline
adds only the identical collector and its CMake target; the candidate adds the
bounded implementation and controls. No other in-flight slice enters either
arm. Native `spark-native` builds and all execution used Spark A (`spark`),
NVIDIA GB10, driver 580.178.04 (CUDA driver API 13000), CUDA runtime 13040,
Linux 7.0.0-1019-nvidia. Both timing arms load the same warm build's `cublas`
directory through explicit `LD_LIBRARY_PATH`. Builds and functional checks
used supervised shared jobs; timing used exclusive jobs, with no build overlap.

SHA-256 identities:

| Receipt | SHA-256 |
| --- | --- |
| Prospective protocol frozen before execution | `1a009b3ec6a72ba315a11a87fb84a506aa40daf44bd7c56fecda28e50baeb2cc` |
| Baseline full source manifest (3,040 files) | `9f6614e76764ed64abab83601e3653c4480d1c1564e01137470f905b752b3c3a` |
| Candidate verified source manifest, final code (3,041 files) | `adc0ae8e2f400982bb163df56126f8dbca508892cd3808743cd2bc78dc899bf3` |
| Baseline collector executable | `c55ee4cd615a53e3e9eb2ae237da0032cb4322fcdbf28e5bf83cf5afd4640597` |
| Candidate collector executable | `81c294ff478087c86dd25298ece6322c384bdd4ac8ce1b119fd40c879a2bbd57` |
| Build receipt, identical SDK/source-lock receipt in both arms | `6b1098c39e36e5f96e2c278b2df1e30dc6335ca053fe945c65b674a1d7b23087` |

The source manifest separately identifies the working source; the build
receipt does not identify an uncommitted patch. The collector and all four
preserved legacy-region hashes are in the protocol and were independently
checked. This report and final status-only documentation updates follow the
code manifest above. No implementation changed after the final focused run.

## Correctness and retained failures

All five touched targets built natively: `llmp_qsa_indexer_bench`,
`ggml_lower_qwen38_test`, `qwen38_fast_test`, `components_catalog_gpu_test`
and `planner_test`. The final focused job passed **22/22**, no skips:
capability/layout bounds; direct generic selection and changed-input capture;
selected complete-component execution and primitive replay equivalence;
existing QSA lowering, owner/staging refusals, pool/attention controls;
and frozen legacy placement digests. The protocol records the varied
non-reference shapes and exact-ranking oracles. Complete-component checks use
256-cell capacity to meet the primitive causal mask's existing contract;
direct controls retain their own smaller storage geometries.

Failures are retained rather than discarded:

- The first baseline collector build rejected four signed byte-count
  conversions. Explicit unsigned counts repaired both identical collectors.
- The first candidate build rejected a test reference to a private capability
  constant. The test now looks up its registered implementation name.
- The first focused run passed 21/22. The new component test mutated a joined
  positions descriptor to its existing value, and its 64-cell capacity could
  not bind the existing primitive causal mask (capacity must be divisible by
  256). A diagnostic run retained the exact mask refusal. The fixture now
  asserts joined ownership before applying a contradictory owner, and uses
  256-cell capacity/read length. All six dimension/head/owner cases and the
  existing 0.02 comparison bound remain. No production mask change or
  tolerance weakening was needed. The repaired target passed alone, then
  the complete 22-control set passed.

Independent whole-source adversarial review found no actionable production
defect; its final pass also inspected the fixture repair and passing receipt.
Main's merged native/shared and touched-model checks pass as recorded below;
they are separate from this isolated slice's measurements.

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

## Legacy regression screen

The [prospective protocol](README.md#prospective-legacy-regression-screen)
was frozen before any collector execution. Each entry is one A/B/A triplet;
process values are medians of seven measured batches, in microseconds per
complete selection. Each batch captures 16 selections and replays that graph
32 times; four warmups are excluded. The first row screened the candidate
before the remaining eight triplets. Fixed limits were candidate/bookend mean
<=1.10 and absolute bookend drift/mean <=10%; neither changed.

| Rows / blocks | Repeat | Baseline before (µs) | Candidate (µs) | Baseline after (µs) | Ratio | Bookend drift |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / 256 | 1 | 29.1275 | 29.1485 | 29.1617 | 1.000134 | 0.1173% |
| 1 / 256 | 2 | 29.1364 | 29.1121 | 29.1533 | 0.998876 | 0.0579% |
| 1 / 256 | 3 | 29.1449 | 29.1128 | 29.1209 | 0.999310 | 0.0826% |
| 17 / 256 | 1 | 25.0795 | 25.0782 | 25.0796 | 0.999946 | 0.0003% |
| 17 / 256 | 2 | 25.0799 | 25.0788 | 25.0794 | 0.999968 | 0.0020% |
| 17 / 256 | 3 | 25.0781 | 25.0793 | 25.0793 | 1.000022 | 0.0050% |
| 3 / 8193 | 1 | 43.8696 | 43.8340 | 43.8708 | 0.999175 | 0.0029% |
| 3 / 8193 | 2 | 43.8229 | 43.8548 | 43.8872 | 0.999993 | 0.1465% |
| 3 / 8193 | 3 | 43.8908 | 43.8937 | 43.8664 | 1.000344 | 0.0557% |

All nine pass. The worst ratio is 1.000344; maximum bookend drift is
0.1465%. These are bounded operator regressions, not a speedup claim.

| Rows / blocks | Fixture bytes | Scratch bytes | Exact output SHA-256, all arms/repeats |
| --- | --- | --- | --- |
| 1 / 256 | 72,960 | 2,048 | `04e7383f0bf8e2096819b79729860c2ceb1b82fb4792567b46d009196fe78f4c` |
| 17 / 256 | 139,776 | 34,816 | `b319ddabfa96bd6d5781a1994d07010479884a71453cb17cd91a6143dce5dc05` |
| 3 / 8193 | 2,209,024 | 102,144 | `c8c6665eb6612766814301029a69463f15bc9f105e87bc68320e64256ae0a03e` |

Successful jobs were positively waited: `u7a-qsa-baseline-build2`,
`u7a-qsa-candidate-build2`, `u7a-qsa-component-repair-build`,
`u7a-qsa-component-repaired`, `u7a-qsa-focused-final`, `u7a-qsa-screen`,
`u7a-qsa-screen-rest`. Failure receipts retain the original names
`u7a-qsa-baseline-build`, `u7a-qsa-candidate-build`, `u7a-qsa-focused`,
`u7a-qsa-component-diagnostic`. Raw JSONL, source manifests, saved binaries,
protocol snapshot and build receipts remain outside Git at
`/home/pmeenan/scratch/u7a-qsa` on Spark A; supervised logs remain in
`~/.local/share/llmp/jobs`. Local aggregate inputs and final focused logs remain
outside Git in workstation scratch storage. Milestone cleanup follows workflow.md.
