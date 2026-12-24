<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M4 Wave 6 exit verification

Base `1714691d358d9c717bdbb0e6aeb52e9160250e24`, 2026-12-24.
The two Spark hosts use `spark-local`, rank 0 on spark (10.100.208.2)
and rank 1 on spark-b (10.100.208.1). [Wave 5E](m4-wave5e-roofline-media.md)
records the GLM artifacts and the scope of the earlier DeepSeek reader.

## Flexible DeepSeek input

Apparent sizes on spark, measured with `du -sb` on the mounted archive.

| Source | Bytes |
| --- | ---: |
| `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw@deadcf390b3057d7d4b359ba26dc42fb9a071635` | 212951293388 |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`, shard 47 | 101535150936 |
| Same revision, shard 48 | 101537926640 |
| Total including both Engram source files | 416024370964 |

The default full G=2 import on spark used `--engram` pointing to the
second revision, `--no-archive-event` and the store
`~/.local/share/llmp/m4-pair-store`. No topology or rank argument.
The text mapping excluded vision, aligner and MTP. The ordinary v2
reader consumed the published cells.

- Artifact ID `1b5de67db2bc125edca235ba08d6443db029793966b393515a31553b785cadb7`
- Content receipt `cd6de94b1afda92e96cc2421359e52262c9900f7ed1eeeb2333b8c7ed1444ea4`
- Import 62m28.487s. Directory 205,287,175,814 apparent bytes, allocated
  205,287,952,384 on spark and 205,287,907,328 on spark-b.
- The two full external tables added 203,073,077,576 apparent bytes,
  for 408,360,253,390 total (98.16% of the input including both shards).
  The import referenced their full source digests. Copying from the NAS
  into spark's `shared-tables` and verifying both SHA-256 values against
  the index took another 30m42.866s.
- spark-b pulled from 10.100.208.2 with `rsync -rlpc --whole-file`.
  The first invocation took 9m11.492s including a failed lookup of the
  still-staging tables (code 23). It transferred all 292 artifact files.
  The table-only retry took 10m50.983s.

Both hosts passed `llmp verify` with the expected ID, expected content
and store as external-table root. Each verified 282 shards, 120,059 chunks,
six metadata files and two external tables, 408,346,864,426 checked bytes,
zero unverified. Verification took 13m20.131s and 11m49.949s respectively.

## Swap protocol

The goal is about 10 s, with a 20 s bound for a prepared swap and 40 s
for first use. The endpoint runs from request to first generated
token. The
creator-reported Mia GLM cold baseline of 65–70 s comes from the
[plan](../plan.md#m4--two-spark-fast-full-swap--in-progress).
It is not a matched interleaved comparator.

Each case started fresh paired runtimes under exclusive `spark-job --gpu`
holds with page cache dropped at job entry. Both aliases used TP2,
context 9,216, one slot, chunk 256 and no speculation. Requests used
streaming loopback chat at temperature zero. The zero-context arm disables
spill and makes short requests with no saved conversation to restore.
The 8K arm starts with 8,192 rendered tokens, switches to a short request
on the other model, then appends a user turn asking for an essay to the
original conversation. Temporary probes in the Spark copies timestamped
the first sampled token, readiness and state operations. The measured
8K rows include the state digest probes. No probes ship in the runtime.

G = GLM EXL3 4 bpw, D = DeepSeek EXL3 2.9 bpw. Paired values are
spark / spark-b. Read bytes are whole-device NVMe sector deltas sampled
every 50 ms around request to first token. GB/s divides by that interval,
including non-I/O work. Peak GiB is MemTotal less MemAvailable over the
same sampled window. Host clocks and sample alignment limit accuracy.
Skew is the absolute interval between rank 0 observing its local ready
result and processing its peer's report. A queued peer report can make
this shorter than the difference between local load durations.

| Saved | Leg | First token s | NVMe bytes | GB/s | Peak GiB | Ready skew ms |
| --- | --- | ---: | --- | --- | --- | ---: |
| 0 | G → D | 11.050 | 103807401984 / 103618326528 | 9.394 / 9.377 | 121.726 / 121.672 | 0.011 |
| 0 | D → G return | 8.378 | 80981078016 / 80947916800 | 9.666 / 9.662 | 121.769 / 121.734 | 0.017 |
| 0 | D → G | 9.238 | 80973217792 / 80972922880 | 8.765 / 8.765 | 121.553 / 121.489 | 0.012 |
| 0 | G → D return | 9.816 | 103583784960 / 103583789056 | 10.552 / 10.552 | 121.791 / 121.759 | 0.020 |
| 8K | G → D | 11.382 | 103617708032 / 103617630208 | 9.103 / 9.103 | 121.946 / 121.938 | 0.013 |
| 8K | D → G return | 9.766 | 81459068928 / 81455702016 | 8.341 / 8.341 | 121.967 / 121.893 | 0.011 |
| 8K | D → G | 9.324 | 80973045760 / 80972984320 | 8.685 / 8.685 | 121.244 / 121.256 | 0.008 |
| 8K | G → D return | 10.907 | 103700639744 / 103700541440 | 9.507 / 9.507 | 121.497 / 121.511 | 0.007 |

The worst measured swap (thinking disabled, no speculation, one slot) was
11.382 s, above the 10 s goal and within 20 s; peak RAM reached 121.967 GiB
of 123.19 GiB `MemTotal` (~1.2 GiB headroom). With DeepSeek default thinking
enabled, the 8K return missed reuse (0 cached tokens) and took **28.939 s**,
exceeding the 20 s bound (tracked open below). Short first use took 7.621 s
for G and 9.771 s for D, both within 40 s. Initial long-prompt creation took
19.572 s and 46.095 s respectively. The latter exceeds 40 s when including
the entire fresh 8K prefill. These are single observations without D-142
qualification.

## Restore and controls

Both ranks confirmed spill and restore. The probes copied each stage's
used live ranges in 1 MiB pieces before release and after restore,
hashing stage, offset, length and bytes together with SHA-256. This covers
the model's populated KV and recurrent or indexer ranges collectively.
The full digest matched within each rank. The table shows prefixes.
No separate per-component byte diff was taken. The driver compared all
64 generated IDs directly to an uninterrupted run with the same seed turn.

| Model | Cached tokens | State bytes per rank | Matching digest prefixes, ranks 0 / 1 | Different IDs |
| --- | ---: | ---: | --- | ---: |
| G | 8255 | 280887296 | `df33be22c588` / `8adf37036e1c` | 0/64 |
| D | 8193 | 58064896 | `ed5017f85300` / `e677495715ae` | 0/64 |

DeepSeek used `enable_thinking=false` for both turns and the control.
With default thinking, the next rendered prompt had 8,213 tokens, fewer
than the 8,215 saved positions. That run spilled but reused zero tokens
and took 28.939 s to return. This remains an open default-mode miss.
A second D return without digest probes reused 8,193 tokens
and matched all 64 IDs. A separate G run produced a different seed reply
(49 versus 64 tokens), restored 8,240 positions and returned in 9.464 s.
Its continuation differed in 48 IDs against the 64-token-seed control,
so it cannot establish repeatability. Earlier mismatched harness jobs
were discarded. Subsequent cases checked matching run names at rendezvous.

## Coordinated readiness

A diagnostic build injected a one-shot refusal before the second load
batch or immediately before acquiring the activation lease after loading
DeepSeek. These exercise error handling on real weights without exhausting
physical RAM or damaging an artifact. Each case began with G active.
Both ranks measured all 49,463 owned extents nonresident on abort, no
lease, claim, registration or alias place, no commit and no execution
step for failed D. Admission uses a catalog lease, with no separate
persistent capacity grant in this path. Each HTTP 503 reported
`coordinated activation refused`. The next D request generated four
tokens and switching back to G succeeded in the same processes.

| Refusal | Rank | HTTP 503 s | Prepare to abort s, ranks 0 / 1 | Retry first visible delta s |
| --- | ---: | ---: | --- | ---: |
| Load | 0 | 1.566 | 1.356 / 1.467 | 9.596 |
| Admission | 0 | 11.395 | 11.162 / 11.300 | 8.423 |
| Load | 1 | 1.587 | 1.492 / 1.417 | 8.520 |
| Admission | 1 | 11.437 | 11.316 / 11.339 | 8.432 |

All rollbacks completed within the 120 s configured timeout. The probe
counted paired execution-step entries, with no independent transport
trace. It did not inject a hung peer or a transport fault.

## Closeout checks

All three fresh checkouts encountered [RE-160](../rough-edges.md) when
Clang reused precompiled headers from deleted trees. Regenerate the local
headers with `CCACHE_DISABLE=1` before continuing the build.

The full Spark build exposed stale Qwen3.8 fixture accounting
(`qwen38_engine_serving_gpu_test` is labelled `models`, so it compiled in
the full build but was not executed in the `-LE 'models|timing'` sweep). The
AArch64 compiler reported 152 bytes for a slab page, 392 for a page source,
and 72,192 for `rt::Llm` (72,168 on x86-64). The fixture charges `sizeof(...)`
and uses portable upper bounds (`<= 160`, `<= 400`, `<= 72704`).

The first CPU sweep on each host found three failures. The native source
audit now recognizes the system libibverbs development package's verbs
headers and shared interface. Settings report the requested placement.
The four-row Engram test now supplies two complete head ranges for G=2.
All three passed targeted reruns on both hosts.

The initial GPU sweep on each host found four failures. The two
`PreparedGroupedGpu` cases in `grouped_prepared_gpu_test.cc` now check the
v2 artifact key including the index and placement.
The routed fixture measured 557,852,335 fixed bytes on spark-b before
workspace and execution. Its 576 MiB domain now prepays 376 MiB of
metadata, down from 384 MiB, with the compiler and two-recording
inventory still checked. On both hosts `cudaFuncGetAttributes` reported
126 registers for K=4/8 FP16 shape 1 and 255 for K=4/5 FP16 shape 4.
These replace 128 and 166/170 respectively in the exact register test.
The higher counts warrant profiling before making a performance claim.

Workstation CPU build and focused CTest passed (source closure, settings
listing, Engram round trip and `smoke.boundaries`, 4/4). The standalone
boundary check reported 1,296 files and zero problems.

| Host | Shared CPU, excluding gpu/models/timing | GPU functional, excluding models/timing |
| --- | --- | --- |
| spark | 6169 passed, 3 skipped | 1169 passed after targeted reruns, 2 skipped, 6 disabled |
| spark-b | 6169 passed, 3 skipped | 1169 passed after targeted reruns, 2 skipped, 6 disabled |

The corrected CPU sweep ran in full. The 1,177 GPU registrations included
six disabled timing or crossover benchmarks. The four failed GPU tests
passed on each host after rebuilding their three executables. Verbose
reruns on both hosts explained all five skips. The media build excludes
the core-only refusal case, the Qwen-Image composition was absent, two
NVFP4 cases require BF16 MMA without hardware FP4, and the FP8 crossover
requires hardware FP8 without TMA.


After deep verification and live runs, cleanup removed four W5A/W5D
rank directories per host and both temporary checkouts. It retained the
flexible artifacts, vision and draft components and shared table store.
The cleanup jobs removed 49 prior job records on spark and 48 on spark-b.
Root filesystem trim reported 508.1 GiB and 514.6 GiB respectively.
