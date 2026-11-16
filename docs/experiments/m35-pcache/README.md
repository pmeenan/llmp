<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 PCache: a page cache filled after a dedicated start (RE-057)

Question (prereg.json, written before the runs): once a dedicated-mode
runtime has started on a clean cache, does a page cache filled by another
process stall its later allocations (graph instantiation, plan lowering,
state growth, pinned buffers) or its decode?

Setup: spark-b, one `--gpu` spark-job per probe, a spark-native build of
this tree, `probe.py` (speed_gate's qwen38 family: Qwen3.8 Flash Next NVFP4
with its MTP drafter, `[memory] mode = "dedicated"`, the default budget).
Each run: `POSIX_FADV_DONTNEED` over the share directory and source trees,
a fresh runtime, phase A (C1 8K-class twice), then the fill (filled runs:
buffered reads of artifacts the configuration does not use until MemFree <
3 GiB or 110 GiB read) or 25 s idle (clean runs), then phase B (first use of
C2 and C4, then C1 and C2 replays). Raw JSON and logs stayed on spark-b and
were deleted after this write-up.

## Results

Probe 1 (jobs `pcache-probe1`, order clean, filled, filled, clean):

| Run | MemFree / Cached before B (GiB) | B instantiation (s) | C2 first prefill (s) | C4 first prefill (s) | C1 / C2 replay decode (tok/s) | B stalls |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 0 clean | 9.8 / 4.1 | 4.03 | 31.41 | 41.46 | 54.9 / 38.0 | 782k pages in, 434k out, 46,780 compaction, 23,539 reclaim |
| 1 filled | 2.0 / 5.4 | 1.28 | 7.86 | 13.17 | 61.1 / 70.6 | 6,384 pages in |
| 2 filled | 1.7 / 5.5 | 1.29 | 7.88 | 13.31 | 61.3 / 70.0 | 1,023 pages in |
| 3 clean | 3.2 / 4.5 | 1.29 | 7.84 | 13.21 | 62.4 / 70.3 | 185 pages in |

The fill could not take hold: the start and first turn leave MemFree at 2
to 3 GiB (the pool takes the budget's headroom, the turn the rest), so each
fill stopped at its first check after 1.08 GB and Cached grew by about
1 GiB. Against run 3 (run 0 is the outlier below, and the prereg's clean
mean would flatter the filled runs), the filled runs match on every
metric: no stall by the prereg's rule. Decision tree: "no metric stalls":
no startup preallocation; telemetry, warning and operator guidance only.
The honest reading is that after a dedicated start the cache cannot grow,
not that a large cache is harmless (RE-057's 7-12 s stalls were a cache
filled before the start).

Run 0 is a start-condition outlier, not the cache. Cached read 0.14 GB
before the launch and 4.5 GiB at the node's start (every start reads 4 to
5 GiB there even after the drop: the runtime's own files and mappings, not
leftover cache), 4.1 GiB before B; but
MemAvailable before its start was 104.0 GiB against 107.3-107.8 for the
later starts, and the run swapped and compacted throughout (A's decode 7.4
and 9.1 tok/s against 56 to 61). Its cause was not traced.

Probe 2 (`pcache-probe2`: a `--fresh` spark-native build, its 47 GB of
cache dropped by `POSIX_FADV_DONTNEED`, then two clean runs): the first
start's first-use prefill was 13.5 s (A) and 10.27 s (C2) against 9.77 and
7.88 s for the second, B's instantiation 1.97 against 1.28 s, one sample,
with no reclaim or compaction stall counted. A first-start penalty after a
build (+30%, past D-085's 10%) that is unexplained and not the cache.

Probe 3 (`pcache-probe3`, the final tree, right after an incremental
build step: clean then filled) exercises the shipped log lines. Its clean
run reproduced run 0's outlier (MemAvailable 113 GiB and 0.8 GiB cached
before the start): A decoded at 7.2 and 9.1 tok/s, B instantiated in
5.55 s and replayed C2 at 20.0 tok/s, with 874 reclaim and 1,738
compaction stalls and 56,138 pages swapped in across B's recordings, and
the runtime warned 20 times naming RE-057. The filled run after it was
normal (B instantiation 1.27 s, C2 first prefill 7.89 s, replays 62.8 and
70.3 tok/s, 16 pages swapped in, no warning). So the first start in a job
that has just built (probes 1 and 3; probe 2's `--fresh` build gave a
milder penalty) swaps and compacts even with the cache dropped: a start
condition the replays suffer too, so the prereg's tree sends it to
documentation, not to a startup reservation (nothing allocated in a
replay). The new stall warning identifies it; the cache-bound one would
not have (MemFree 5.6 GiB before B).

Probes 1 and 2 ran an earlier build of this slice whose per-recording
warning used a cache-bound test (MemFree below the recording plus a 2 GiB
margin, Cached >= 4 GiB). It fired on runs 1 and 2 with no stall, so the
shipped per-recording warning keys on measured direct-reclaim or compaction
stalls instead, and the cache-bound test is kept for the start alone.
