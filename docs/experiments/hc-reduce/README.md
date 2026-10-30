<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ordered reduction and sigmoid HC capability spike

This bounded U7a spike removes the weighted reduction's 4096-wide, six-slot
and 4096-row whitelist, and the sigmoid HC activation/fold's eight-stream cap.
HC preparation and Sinkhorn HC remain separate work.

## Prospective screen, 2026-10-30

Before timing the candidate, fix an operator regression ceiling of 1.10 times
the mean baseline bookends, with bookend movement at most 10%. Run three
A/B/A triplets on `spark`, in one exclusive supervised job, for each case:
ordered reduction at width4096/slots6/rows1 and 64; sigmoid BF16 fold at
width2560/streams4/rows1 and 21; scaled SiLU at rank320/streams4/rows1.
Do not retry a failing triplet or pool a changed candidate with the first one.
A failure requires reporting the first result and diagnosing the affected
kernel before a newly identified candidate is screened.

The same `llmp_hc_reduce_bench` collector logic is built against baseline and
candidate source. Each process validates a finite constant fixture against
its formula, captures 128 real kernel nodes, verifies captured output after
poisoning it, and times 128 replays per sample with CUDA events. Four warmups
precede seven samples; report each process median. All output hashes must
match across arms. This is a captured-kernel regression screen, not a
whole-model speed or quality claim. Allocation, metadata construction and
launch checking are outside the timer. No profiler is required.

Baseline starts at `codex/m35-u7a-hc`'s base, with only this new collector and
its build target added. The warm remote Git HEAD is stale; source checksums,
compiled module identities and binary hashes identify the arms. Preserve the
baseline executable outside the build tree before rebuilding the candidate.


Run the selected arguments (`reduce 1`, `reduce 64`, `fold 1`, `fold 21`,
`lo 1`) against each arm's saved executable. The benchmark emits identity,
sample and completion JSON lines; keep those raw lines outside Git. The
accepted and rejected schedules, correctness coverage and source/binary
identities are recorded in [RESULTS.md](RESULTS.md).
