<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Checkpoints Off the Turn Path: Mutable Byte Ranges, Double-Buffered Pipelined Restore, and Write-Behind Staging

This experiment implements the checkpoints-off-turn-path spike from `docs/plan.md`
("Checkpoints off the turn path, measure first", lines 1313–1324; `docs/flare-assessment.md` §9):
1. **Mutable byte ranges instead of whole 2 MiB extents**: evaluates model state contract
   `writes` (`CellRule::kPerRow`, `CellRule::kPerBlock`, `Rollback::kSnapshot`) against used extents,
   clipping and coalescing only the mutated intervals.
2. **Measurement of mutable vs whole-page checkpoint bytes**: quantified across Qwen3.8 Flash
   and DeepSeek V4 Flash (`kFull` and `kRing` attention windows) at positions 64, 256, 1024, and 4096.
3. **Double-buffered pipelined restore**: overlaps direct-I/O disk reads and inline XXH3-128 integrity
   verification of range $i+1$ with device copy retirement of range $i$ using alternating staging windows.
4. **Write-behind staging capture**: captures subranges through up to 2 staging buffers with inline
   XXH3-128 hashing, falling back cleanly under memory capacity pressure and quarantining only
   unproven staging buffers on failure.

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-checkpoints-off-turn-path.md`
(SHA-256 `a479f0621e1d7b5f2f14dd25035e35e53cdf23200de85023cedb404514d3d4aa`)
governed the implementation and verification criteria.

## Measured Checkpoint Byte Reduction

Measured via `StateContractTest.MeasureMutableVsWholePageCheckpointBytesOnQwen38AndDeepSeek`
with 4 KiB direct-I/O block alignment (`platform::kDirectIoAlignment`):

| Model | Context Position | Whole-Page Logical | Whole-Page File (4 KiB aligned) | Mutable Logical | Mutable File (4 KiB aligned) | Mutable Ranges | Byte Reduction (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.8-Flash** | 64 | 199,827,456 (190.6 MiB) | 199,827,456 (190.6 MiB) | 197,812,224 (188.6 MiB) | 197,812,224 (188.6 MiB) | 144 | 1.01% |
| **Qwen3.8-Flash** | 256 | 199,827,456 (190.6 MiB) | 199,827,456 (190.6 MiB) | 191,766,528 (182.9 MiB) | 191,766,528 (182.9 MiB) | 144 | 4.03% |
| **Qwen3.8-Flash** | 1024 | 224,993,280 (214.6 MiB) | 224,993,280 (214.6 MiB) | 192,749,568 (183.8 MiB) | 192,749,568 (183.8 MiB) | 144 | 14.33% |
| **Qwen3.8-Flash** | 4096 | 275,324,928 (262.6 MiB) | 275,324,928 (262.6 MiB) | 196,681,728 (187.6 MiB) | 196,681,728 (187.6 MiB) | 144 | **28.56%** |
| **DSv4-Flash (Full)** | 64 | 211,435,520 (201.6 MiB) | 211,435,520 (201.6 MiB) | 208,187,392 (198.5 MiB) | 208,187,392 (198.5 MiB) | 181 | 1.54% |
| **DSv4-Flash (Full)** | 256 | 211,435,520 (201.6 MiB) | 211,435,520 (201.6 MiB) | 198,402,048 (189.2 MiB) | 198,443,008 (189.3 MiB) | 199 | 6.14% |
| **DSv4-Flash (Full)** | 1024 | 247,087,104 (235.6 MiB) | 247,087,104 (235.6 MiB) | 194,953,216 (185.9 MiB) | 194,953,216 (185.9 MiB) | 198 | 21.10% |
| **DSv4-Flash (Full)** | 4096 | 305,807,360 (291.6 MiB) | 305,807,360 (291.6 MiB) | 193,740,800 (184.8 MiB) | 193,740,800 (184.8 MiB) | 195 | **36.65%** |
| **DSv4-Flash (Ring)** | 64 | 220,610,560 (210.4 MiB) | 220,610,560 (210.4 MiB) | 220,180,480 (209.9 MiB) | 220,180,480 (209.9 MiB) | 147 | 0.19% |
| **DSv4-Flash (Ring)** | 256 | 220,610,560 (210.4 MiB) | 220,610,560 (210.4 MiB) | 218,849,280 (208.7 MiB) | 218,890,240 (208.7 MiB) | 167 | 0.78% |
| **DSv4-Flash (Ring)** | 1024 | 220,610,560 (210.4 MiB) | 220,610,560 (210.4 MiB) | 213,565,440 (203.7 MiB) | 213,565,440 (203.7 MiB) | 164 | 3.19% |
| **DSv4-Flash (Ring)** | 4096 | 237,387,776 (226.4 MiB) | 237,387,776 (226.4 MiB) | 209,207,296 (199.5 MiB) | 209,207,296 (199.5 MiB) | 163 | **11.87%** |

### Key Findings

- For DeepSeek V4 Flash (`kFull`) at context position 4096, mutable range checkpointing reduces
  checkpoint size from 305.8 MiB down to 193.7 MiB, saving **112.1 MiB (36.65%)** on every checkpoint
  capture and restore.
- For Qwen3.8 Flash at position 4096, checkpoint size drops from 275.3 MiB down to 196.7 MiB, saving
  **78.6 MiB (28.56%)**.
- In microbenchmarks with sparse mutations (e.g. `LiveStateTest.CheckpointMutableRangesCapturesOnlyMutableSubrangesAndRestores`),
  capturing only mutable subranges transfers 12 KiB instead of 2 MiB, achieving a **99.4% byte reduction**.

## Implementation Details

1. **`CheckpointMutableRanges` & `MeasureMutableVsWholePageBytes` (`src/engine/checkpoint_file.h`, `src/engine/checkpoint_file.cc`)**:
   - `CheckpointMutableRanges(used, writes)`:
     - Validates input ranges for overflow, zero bytes, and 2 MiB extent bounds.
     - Iterates through each used extent and intersects with write ranges falling within its interval.
     - Sorts and coalesces overlapping or contiguous subranges.
     - Computes sequential file offsets matching the cumulative size of preceding ranges, guaranteeing
       that each range satisfies $0 < \text{range.bytes} \le \text{kPagedExtent}$.
   - `MeasureMutableVsWholePageBytes`:
     - Compares logical and 4 KiB-aligned disk bytes between whole-page extents (`CheckpointPages`)
       and mutable subranges (`CheckpointMutableRanges`).

2. **Double-Buffered Pipelined Restore (`CheckpointFile::Restore`, `RestorePipelined`)**:
   - Acquires up to 2 direct-I/O staging buffers ($W = 2$) from `scheduler::LandingZone`. If capacity
     refuses window 1, falls back gracefully to single-buffering ($W = 1$).
   - Pre-reads range 0 and verifies its XXH3-128 checksum before calling `prepare()`, ensuring that
     disk corruption in page 0 leaves `mutated == false` (branch untouched).
   - Loops over ranges $i = 0 \dots N-1$:
     - While range $i$ in window $i \pmod W$ is retiring to device memory, range $i+1$ is read from disk
       into window $(i+1) \pmod W$ and verified against its XXH3-128 digest.
     - If copy retirement returns `kUnproven`, isolates quarantine strictly to the active staging buffer.
     - If verification of range $i+1$ fails, range $i$ was already committed, correctly reporting `mutated == true`
       and `copied > 0`.

3. **Write-Behind Staging Capture (`CheckpointFile::CaptureWriteBehind`)**:
   - Captures arbitrary mutable subranges using double-buffered staging windows ($W \le 2$).
   - Computes XXH3-128 digests inline with direct-I/O file writes.
   - Preserves memory isolation by only quarantining the active staging window on unproven copy retirement.

## Remote Verification on Spark-B

All unit tests compiled and passed natively on `spark-b`:
- `live_state_test`:
  - `LiveStateTest.CheckpointMutableRangesCapturesOnlyMutableSubrangesAndRestores`: verifies subrange capture
    (12 KiB logical vs 2 MiB whole page), double-buffered `CaptureWriteBehind` reporting 2 active windows,
    double-buffered `RestorePipelined` reporting 2 active windows, and bit-exact memory integrity via H2D and D2H copies.
  - All existing `LiveStateTest` tests pass unchanged, including single-buffer fallback and corrupt-page error isolation.
- `state_contract_test`:
  - `StateContractTest.MeasureMutableVsWholePageCheckpointBytesOnQwen38AndDeepSeek`: verifies byte reductions
    across all tested model configurations.
