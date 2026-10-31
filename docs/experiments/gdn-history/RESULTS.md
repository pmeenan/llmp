<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GDN history results

2026-10-30, Spark A (`spark-c4e2`), NVIDIA GB10, driver 580.178.04, CUDA driver API 13000/runtime 13040. Nine distinct focused CTests and the four legacy screens pass; the ancestry review repair has fresh native/focused evidence, with independent repair review closed. Final merged gates pass. No new-shape throughput or whole-model speed claim.

## Frozen legacy screen

The [prospective protocol](README.md#frozen-legacy-regression-screen) used channels 10240, taps 3, 64 captured nodes, 32 replays, three warmups and seven samples. Each invocation checked independent bitwise output, output digests, poisoned replay and positive completion. Each accepted triplet meets ratio <= 1.10 and baseline drift <= 5%; all output digests matched within each case.

| Case | A1 median ns | B median ns | A2 median ns | Ratio | Drift | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1-f32 | 1344.296848 | 1152.062556 | 1184.249995 | 0.911245 | 11.90562% | drift refused; retained |
| 1-f32-repeat | 1152.343699 | 1152.093755 | 1152.093755 | 0.999892 | 0.02169% | pass |
| 1-bf16 | 1191.374962 | 1184.062450 | 1180.312480 | 0.998498 | 0.92855% | pass |
| 64-f32 | 1248.031273 | 1216.140576 | 1216.187491 | 0.987039 | 2.55152% | pass |
| 64-bf16 | 1218.968770 | 1229.218789 | 1216.156292 | 1.009573 | 0.23073% | pass |

The first representative failed only the frozen drift criterion. A supervisor/GPU process check found no other running or waiting work. The sole permitted complete repeat passed before the remaining cases ran. No other repeats were made.

## Source and binary provenance

- Baseline: `1153291a1457fe0396f45921d2f28010b5cf03b0`, with only the identical collector and its CMake target added.
- Candidate: `codex/u7a-gdn-history` from that baseline, including the authenticated wide-index exception. The later wide-tail addition changes tests only; the review repair changes the wide-index ancestry checker and its tests, as recorded below.
- Both built natively in the same owned warm source path using `aarch64-8486b6bf58a61039`, `spark-native`, locked sources. Source sync excluded `.git`, build directories and secret files; the warm checkout receipt’s Git field is therefore stale (`61f8426f…`) and is **not** the synced source identity.
- Source lock SHA-256: `6d0af59acbb2577570db999aded0c8ad759e9fb1cba9746a4373737b520e7cf9`; GGML prepared tree `77e2273cefc7338244f3d30e519dd340b09ac999f3e758cecd8309c7e9838ada`.
- Collector SHA-256: `96e1cea4890eaf5af379261fb10c132e39b8f622912f4e7ee14e699a6416f2a7`.
- Pre-measurement protocol SHA-256: `c3c5a4d917313557cec760a0cae2074c8b2370262385b0c2b386b8e5769256d3`.
- Baseline executable SHA-256: `54062ecfa31972be1e0d7e9a1c854a2253eeae76651f6540d8aeaf583245c1b0`.
- Candidate executable SHA-256: `08522c7bd1920fedeaf22f978ae8bee9236037f5ca3a752c00c2b37eb136cd34`.
- Baseline registry digest: `b07066c37db5dea9accd49612dbadf7fec91d445dcb90da447a135bc6647e217`.
- Candidate registry digest: `7c2bed0d6ff471f807d32ddb7ca81b7677df149ec9526fdf95afb780299d1e90`.

Candidate production-file hashes at measurement:

| File under `src/kernels/ggml/` | SHA-256 |
| --- | --- |
| `CMakeLists.txt` | `0608480c8d08a0943bd9b4e3f18e270921d9825ebeba89fddfc721799c809866` |
| `capabilities.cc` | `208cd0fa00843e742389a85b10151850ee097a5c769d4113ed27de23799530dc` |
| `history_bounds.cc` | `a3128c75481e604a0e48dc2c6b98330611b5d7aeaf490115494a78337f0e1193` |
| `llmp_fused.cu` | `ec24a916e78d91abbe8960412460a7ed8d91e768dabf61cf5f210d19f9bc7928` |
| `llmp_ops.cc` | `dccd892171f124868dbce498d592f8ebca9ed56b4f178bbf6ac2aff092918192` |
| `llmp_ops.h` | `92ccb0b6edc27f60b9a7d64c0e54dadf177f2f629770bab67a3db35e42e0a338` |
| `lower.cc` | `d6ed6ad1c94ee4007786cc7b13d55e9a09d5b524bcecde4646ca28cca7d65d74` |
| `lower.h` | `f6a11bcf953c163184c20b8e6c449f2c0b7c62740e0cf4817ef99f6cdb182617` |

## Verification and retained failures

`gdn-history-native-4` built the five touched native targets. `gdn-history-focused-2` passed 7/7 CTests (3 GPU and 4 unit): the history capability, wide metadata, alias/parent and two-owner replay controls plus existing short-history, global-index and hidden-attention bounds controls. Internal counts are 18 logical geometry/encoding combinations and 12 selected production combinations, each with two owners and three revisions; these are not CTest counts. `gdn-history-wide-build` rebuilt the production GPU test after adding the verification-only wide probe; `gdn-history-wide-proof` passed its one new CTest. The union is **8 distinct CTests**, not eight new tests. The U64 branch executed on real BF16 backing of 4,294,967,326 bytes with first consumed element 2,147,483,648, nonzero values, a short-current-parent refusal and two changed-tail poisoned replays. Only 28 input bytes were uploaded; there was no input-sized host vector. Before the job, Spark A reported 126,184,865,792 available host bytes; inside the test both host and CUDA free-memory admission checks passed, every exact requested backing allocation succeeded, and the whole owner retired after a positive completion fence. Long chunks do not read old history; short-history semantics are covered by the selected taps9/14 controls. This executes the BF16 U64 specialization; the selected wide LowerStep checks are metadata-only, and no giant F32 execution or wide-throughput claim follows.

The whole-change review found a provenance gap beneath View/Reshape operands: the first checker authenticated their descriptors but did not reach the actual Input/State leaf. The repair now iteratively checks every paired ancestor's tensor map, descriptor, binding/segment, node key, parameters and `plan.from`, bounded by graph node counts. Nested row and optional old-history ancestry, short rows with wide old history, and an actual Commit rewrite exercise missing/forged maps and provenance, changed parameters and root descriptors/bindings. Existing mixed-consumer and hidden-stride refusals remain covered. `gdn-history-ancestry-build-1` rebuilt all five targets successfully; `gdn-history-ancestry-focused-1` passed the fresh **9/9 CTest union (4 GPU, 5 unit), with no skips**, including the real U64-tail allocation, changed-input poisoned replay and positive retirement. Both supervisor waits returned rc 0.

Final repaired `history_bounds.cc` SHA-256 is `fbde85af10e1fc12b884cc0b98c1176e76c168197dc16ee55a4699d0dbd10a04`. `repair-source.json` records every changed production/test/collector file and was verified against the Spark source; SHA-256 `8d35a63f01c7d5b6741919216728cf2e53186b166ab19b4dd543ca7861d0665d`. `repair-receipt.json` records the five fresh executable hashes and successful jobs; `ancestry-proof.xml` is the exact nine-test receipt (SHA-256 `cd8d70f3cd79ae60117febd292ab84b2880e0e5806385b11c5e2df59ae87379e`). These are retained in the same remote/local evidence directories below. Every measured production-file hash above except `history_bounds.cc` is unchanged, as are the collector and benchmark CMake file. The benchmark directly constructs the history operation and never invokes the ancestry checker; its original frozen binaries and timing results remain the applicable operator comparison, not measurements of the rebuilt binaries.

Earlier build logs remain retained: `gdn-history-native-1` found two signed-conversion diagnostics; `gdn-history-native-2` found a designated-initializer order error. Both were corrected before successful native/focused jobs. No failed execution result was discarded.

Timing jobs `gdn-history-legacy-representative`, `gdn-history-legacy-representative-repeat` and `gdn-history-legacy-remaining` ran exclusively and all have positive supervisor completion. Raw JSONL, identities and frozen binaries are outside Git at `spark:/tmp/llmp-gdn-history-proof-20261030`; local receipts and summaries are in `/tmp/llmp-gdn-history-proof-local-20261030`. The collector-only baseline worktree is `/tmp/llmp-gdn-history-baseline-20261030`. Retain them through review; remove raw evidence at milestone closeout.

The external state-address ownership contract is unchanged. Per-node output/read aliases, typed owner/view identity and actual two-owner stores/replay are tested; arbitrary cross-owner external-address alias rejection is not claimed. Convolution/norm-gate generalization, truthful SsmConv/GatedDelta primitive admission, K=1 policy fallback and the recurrence crossover remain separate work.

The merged portable/shared checks initially found an obsolete count in the
Qwen3.8 Commit fixture: PLE’s F32 convolution history has nine taps and now
legitimately uses the same tail-copy recipe. Its repaired assertion checks
each original state, owner, saved-row source, encoding, tap count, old-state
dependency and selected recipe, separately requiring 36 GDN histories and one
PLE history per owner. No production code changed for this correction.

## Merged verification

Both Spark native builds, 4,082 unique shared checks, 168 affected-model checks
and 278 scoped x86 CPU controls pass, with no skips. The shared result combines
the final 3,572 CPU checks with 255 GPU checks per Spark; the two CPU-only
assertion repairs leave each host’s 37 GPU executables byte-identical. This is
not a new GPU rerun or a claim of cross-host binary identity. See the
[merged verification record](../../m35-record.md#memory-modes-and-u1u10).
