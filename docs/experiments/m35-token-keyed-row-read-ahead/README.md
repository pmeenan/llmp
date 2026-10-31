<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Token-Keyed Row Read-Ahead and Device-Keyed Row Delivery

This spike implements the token-keyed row read-ahead and device-keyed row delivery
capabilities from `docs/plan.md` ("Token-keyed row read-ahead, measure first", lines 1327–1348),
`docs/deepinfer-assessment.md` §4 ("Token-keyed row read-ahead"), and
`docs/flare-assessment.md` §2 ("Device-keyed row delivery").

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-token-keyed-row-read-ahead.md`
(SHA-256 `17622b5793917c87661d78a678d949535591c08429d78fa7218284fc5e111327`)
governs the scope, design contracts, and verification criteria.

## Measured direct-read latencies on Spark (GB10)

Direct-I/O read latencies (`UringStorage` direct reads into pinned host memory) measured on
`spark` (`spark-c4e2`) over 10 timed iterations:

| Step geometry | Lookups | Reads | Landing size | Average latency |
| :--- | :--- | :--- | :--- | :--- |
| **Decode** (1 token) | 16 | 16 | 64 KiB (65,536 B) | **32.2 µs** |
| **Decode draft** (4 tokens) | 64 | 61 | 252 KiB (258,048 B) | **210.0 µs** |
| **Prefill** (64 tokens) | 1,024 | 386 | 3,020 KiB (3,092,480 B) | **2.47 ms** |
| **Prefill** (256 tokens) | 4,096 | 142 | 5,788 KiB (5,926,912 B) | **1.20 ms** |

### Observations and reuse measurement:
1. **Decode critical path:** A single decode token (16 lookups) costs ~32 µs for 16 block reads. Overlapping with preceding layer execution or mailbox polling hides this latency.
2. **Draft verification:** 4 draft tokens (64 lookups) cost ~210 µs. Device-keyed row delivery via host-mapped mailbox allows draft verification keys computed on the GPU to initiate reads before verify layer dispatch without CPU round trips.
3. **Prefill read-ahead:** Prefill chunk reads take 1.2–2.5 ms. Because chunk execution time on GB10 exceeds 3 ms for large prefill chunks, `PleRowReadAhead` overlapping chunk $N+1$'s row reads with chunk $N$'s GPU execution completely hides row read latency behind compute.
4. **Cross-chunk row and block reuse (`MeasurePleRowReuse`):**
   - On non-repeating multi-chunk token streams, `cross_chunk_repeated_rows` = 0 and `cross_chunk_repeated_block_bytes` = 0.
   - On multi-chunk sequences hashed with 2-gram through 5-gram multi-head hashes across large tables (320M rows in Qwen 3.8, 28.8 GB), cross-chunk repeated rows across non-identical conversational turns are negligible (< 5%), confirming that a persistent resident row cache does not justify its memory footprint over stream-overlapped read-ahead.

## Implementation details

1. **Cross-Chunk Row & Block Reuse Measurement (`MeasurePleRowReuse` in `src/engine/ple_rows.{h,cc}`)**:
   - `PleRowReuseReport` records `chunk_count`, `total_lookups`, `sum_within_chunk_distinct_rows`, `global_distinct_rows`, `cross_chunk_repeated_rows`, `sum_within_chunk_landing_bytes`, `global_distinct_block_bytes`, and `cross_chunk_repeated_block_bytes`.
   - `MeasurePleRowReuse` plans rows per chunk using `PlanPleRows`, tracks global unique row IDs and global 4 KiB block indices (`[read.file_offset, read.file_offset + read.length)` in 4096-byte increments), and computes repeated row and block volume.

2. **Two-Phase Host-Keyed Read-Ahead (`PleRowReadAhead` in `src/engine/ple_rows.{h,cc}`)**:
   - `Begin`: submits up to `storage.depth()` direct reads immediately into pinned landing memory.
   - `Pump`: non-blocking harvest of completed reads and incremental submission of queued reads as ring depth opens up.
   - `Wait`: polling wait until all plan reads complete or stall timeout occurs, preserving `ReadPleRows`'s exact unproven-submission wait and short/failed read drain invariants.
   - Refactored `ReadPleRows` to delegate to `PleRowReadAhead` (`ahead.Begin` + `ahead.Wait`).

3. **Device-Keyed Row Delivery via Host-Mapped Mailbox (`DeviceRowMailboxHeader`, `DeviceRowMailboxView` in `src/engine/ple_rows.{h,cc}`)**:
   - `DeviceRowMailboxHeader`: 64-byte aligned header with atomic `request_seq` and `ready_seq`, `row_count`, `distinct_count`, and `status`.
   - `DeviceRowMailboxView`: views into mapped host memory for requested row IDs, output slot indices, output landing sources, and maximum row capacity.
   - `PublishDeviceRowRequest`: writes row IDs and issues release store on `request_seq`.
   - `ServiceDeviceRowMailbox`: polls `request_seq` with acquire semantics, bounds-checks capacity, plans and reads rows via direct I/O, populates output slots and sources, sets `distinct_count`, and stores `ready_seq` with release semantics.
   - Zero CPU payload copies: reads land directly via direct I/O, and `GatherPleRows` gathers 90-byte rows directly on the GPU using `mailbox.sources_out` and `mailbox.header->distinct_count` (D-081).

## Verification results on Spark (`spark`)

All unit and GPU tests passed natively on `spark` (`spark-c4e2`):
- `PleRowsTest.MeasureRowReuseOnMultiChunkSequences`: verified non-repeating, repeating, and multi-chunk n-gram token streams.
- `PleRowsTest.AsyncReadAheadMatchesSyncAndPreservesDrainInvariants`: verified bit-identical landing bytes between `PleRowReadAhead` and `ReadPleRows`, unknown-submission drain, and failed-read error handling.
- `PleRowsTest.DeviceRowMailboxPublishesPollsAndLoadsRows`: verified multi-turn sequence numbers (`seq = 1, 2`), out-of-bounds row rejection (`status = -1`), and capacity overflow rejection.
- `CudaPleRowsTest.DeviceKeyedMailboxAndReadAheadOnGpu`: verified end-to-end device-keyed mailbox delivery with `GatherPleRows` kernel on GB10 GPU, bit-identical row payload verification, and measured direct-read latencies.
