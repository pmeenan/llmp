<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ordered reduction and sigmoid HC: U7a bounded result

The ordered reduction accepts positive canonical F32 width, slot and row
extents whose complete byte products fit signed 64-bit indexing. CUDA uses
a direct grid with U32 indices when the complete input element range and
physical grid bounds prove it safe; larger tensors use bounded physical grids
and wide grid-stride indices. Every contribution
remains in original order: an initial rounded multiply, then separately
rounded multiply/adds without contraction. It has no scratch allocation.
A bounded small-slot schedule instantiates every slot count from one through
eight; the same arithmetic has a dynamic loop for every larger count. Width
and row count remain runtime parameters in every instance.

Sigmoid HC folding accepts I32 stream counts of two or more within checked
vector, grid and storage bounds. Prepared MXFP8 and BF16 outputs retain their
encoding/layout bounds, shared by capability, constructor and bound checking.
Scaled SiLU carries the original finite F32 scale from IR through lowering
and launch, without reconstructing a stream count. Existing integer-stream
callers compute the same reciprocal once in their convenience wrapper.

HC preparation, F32 norm/fold, Sinkhorn HC, family-named operation identities,
and other U7a kernels remain open. Other U7 slices are separate work. This does not claim that every HC path
now supports arbitrary streams or widths.

## Rejected first schedule

The first fully dynamic slot loop failed the prospectively fixed 1.10 speed
ceiling. All three A/B/A triplets completed with identical hashes and stable
baseline bookends. Median candidate/bookend ratios were **1.6345** for the
one-row reduction and **1.3522** for 64 rows. Individual ratios were
1.6344/1.6345/1.6443 and 1.3653/1.3522/1.3357 respectively. HC fold and activation
ratios were near 1.00. These results were retained rather than retried or
pooled with the revised candidate. The revised schedule restores compile-time
slot counts throughout the small-slot class so loads can be scheduled
independently; no width or checkpoint-specific count selects eligibility.

First screen: exclusive `spark` job `u7a-hc-screen`, 45 completed processes,
2026-10-30 16:28:11–16:28:50 UTC. Initial candidate executable SHA-256
`b7c4909925d3b3893e979dd94206faeda8ce30a5201d7d7166721c17b5cec65e`.

The intermediate unrolled schedule recovered the 64-row reduction to a median
ratio of 1.0042, but the one-row ratio of 1.1345 still failed. Its per-triplet
ratios were 1.1341/1.1351/1.1345 and 0.9997/1.0042/1.0419. Those results are also
retained separately. The next schedule selects direct-grid U32 indexing only
when the entire input element range fits U32 and both physical grid axes fit;
otherwise it keeps wide grid-stride indexing. Both call the same ordered
arithmetic helper. Intermediate executable SHA-256:
`3856bbbe6debba90d00a4c5c1853c847a0d7e018a1c4559e9cdc766286762b49`.

## Accepted direct-grid schedule

All three A/B/A triplets pass in every case. The table reports the median
ratio across triplets, its complete range, and the maximum baseline bookend
movement. Each process median uses seven samples after four warmups.

| Operator | Rows | A bookends median ns | B median ns | Median B / mean A | Triplet ratio range | Max A movement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reduce | 1 | 831.714 | 831.703 | 0.999981 | 0.999920–1.002351 | 0.471% |
| reduce | 64 | 3949.690 | 3950.070 | 0.998430 | 0.993433–1.002793 | 2.108% |
| fold | 1 | 1727.573 | 1724.609 | 0.997710 | 0.992836–0.999955 | 1.073% |
| fold | 21 | 1872.639 | 1887.211 | 1.005037 | 0.998812–1.014079 | 1.288% |
| lo | 1 | 738.785 | 741.447 | 1.002943 | 0.996263–1.004250 | 0.811% |

The final one-row reduction ratio is 0.999981 and the 64-row ratio is 0.998430:
competitive speed is retained for the previously admitted shape. Forty-five
processes complete successfully with identical output hashes across arms and
triplets. This qualifies the registered captured-kernel screen only. Other
shapes have correctness coverage, not a newly measured throughput claim.
Real model quality, whole-model latency and memory-pressure behavior are not
measured by this collector.

## Correctness and limits

Twelve focused Spark tests pass without skips, covering the existing HC prep
control, sigmoid HC formulas, explicit finite scale preservation through IR
lowering and GPU execution, capability/storage refusal and the DeepSeek
post/norm/expert-sum controls. The two ordered-reduction tests then pass again
on the final expanded boundary table. Every small-slot instance 1–8 and the
dynamic nine-slot path compare bit-for-bit with ordinary GGML MUL followed by
ascending ADD. Cases include widths 257/513, signed zero in a single-slot row,
subnormals/cancellation, rows 65536 with two and nine slots, and width 16776961
(one column beyond the capped physical grid). Output canaries remain intact.
Negative cases cover invalid/overflowed dimensions, short supplied bounds,
wrapped addresses, aliases, misalignment, noncanonical strides and extra
operands. The independently fixed six-slot HC post/expert fusion still refuses
a different slot count.

Sigmoid HC formula controls include width 384 / streams 9, width 128 / streams 17 and
width 8192 / streams 3, each with ordinary F32 mixed output, its MXFP8 encoding and
BF16 rounding. Their NMSE bounds remain the existing 1e-11 for mixed values and
2e-5 for BF16 activation. Arbitrary scale controls include 0.3, negative one,
positive/negative zero and 1/17 in lowering. Prepared-width overflow agrees
between capability, constructor and native checking; plain rows can remain
admitted when only the prepared encoding exceeds its bounds.

These changes preserve the fixed-shape reduction arithmetic and HC device
arithmetic. The integration owner still runs the shared suite and affected
DeepSeek/Qwen3.8 model controls once on the merged tree. No full shared suite,
workstation GPU tests or nsys run was performed for this builder spike.

## Provenance

Both arms use `spark` / NVIDIA GB10, driver 580.178.04, CUDA runtime 13040,
`spark-native` RelWithDebInfo with SDK `aarch64-8486b6bf58a61039`, explicit
sm_121 and the same prepared sources. Baseline source is
`53cdafb3faf1927cb092e27fd047ec922f4f2d88` plus this collector/build target.
Checksum dry-run before baseline synchronization found only documentation and
permission differences from the local base; those remote documents were saved
outside the source tree. The warm remote Git HEAD is not a source identity.

Baseline and candidate collectors use identical timed logic. Candidate source
also has clang-format changes, a corrected comment and removal of a constant
`if (true)` wrapper; no fixture, timing or validation behavior changed.
Collector SHA-256 before/after those cosmetic edits:
`4281ae53a7c4d5fdaf5bcac24ab56cb5967ee9c7769156029b86efd4766efdd1` /
`cc8318126f41c6f12691a0ef89ee90b2ad469fde4a65ebe9073c9f0158f4ec67`.

Baseline executable SHA-256:
`f0a3ccfc37f5f1d250c411131d37454f766e5ac5d7359e22f0efe35cb1b466f9`.
Final executable SHA-256:
`abf68c01528935fcce4084a4e431d70accd8818611670bf5033e72503ab561b7`.
Final compiler-owned GGML module digest:
`f8e5b8f8b9ca8fb8f5ae413a5ce09cfb207ee68cda5491f31cd98230a6d7e73d`.
Historical measurement/rank identities remain historical; none is refreshed by
this operator screen.

Final exclusive job `u7a-hc-screen-direct`, 2026-10-30
16:37:20–16:38:14 UTC, completed 45/45 steps. Final focused checks are recorded
by jobs `u7a-hc-direct-build` and `u7a-hc-wide-bounds`. All jobs were positively
waited through the installed supervisor. Raw outputs and job receipts remain
outside Git in `/tmp/llmp-u7a-hc` and `~/.local/share/llmp/jobs` on Spark; local
copies are in `/tmp/llmp-u7a-hc/{initial,unrolled,direct}`. No raw bundle is needed
to interpret the aggregates above.

Supervisor display times use `America/New_York` (UTC−04:00 on this date);
the job intervals above are converted to UTC. Final receipt epoch end
1793378294.844 confirms 16:38:14 UTC.
