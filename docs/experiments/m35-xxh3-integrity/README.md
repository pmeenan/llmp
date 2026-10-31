<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fast Inline XXH3 Integrity Hashing in Spill and Checkpoint Paths

This spike implements inline XXH3-128 integrity hashing in conversation spill and
checkpoint paths from `docs/plan.md` ("XXH3 (BSD-2) inline in the spill and checkpoint paths
for integrity hashing (src/engine/checkpoint_file.cc), keeping SHA-256 on artifact manifests
and shards (D-054)", `docs/flare-assessment.md` §11, amending D-105's record format).

## Prospective protocol

Prospective protocol `/tmp/protocol-m35-xxh3-integrity.md`
(SHA-256 `a8e2e2aca6aaa158d1a6df3e696bba9bcd0d8c42e26bfb6c2231f6a21382c873`)
governs the scope, design contracts, and verification criteria.

## Implementation details

1. **XXH3 64-bit and 128-bit Implementation (`src/base/xxh3.h`, `src/base/xxh3.cc`, `src/base/CMakeLists.txt`)**:
   - Added pure C++23 implementation of `XXH3_64bits` and `XXH3_128bits` (`seed = 0`):
     - `Xxh3Digest` represents the canonical 16-byte big-endian format of 128-bit hashes (`high64` followed by `low64`, matching `xxhsum -H2` and `ToHex` producing 32 lowercase hex characters).
     - One-shot functions `Xxh3_64` and `Xxh3_128` over `std::span<const std::byte>` and `std::string_view`.
     - Streaming hasher `class Xxh3` supporting chunked `Update()` calls and non-destructive `Finish64()` / `Finish()` matching one-shot output across all chunk boundaries.
   - Verified against official xxHash test vectors across all length tiers (`0`, `1..3`, `4..8`, `9..16`, `17..128`, `129..240`, `>240`, up to 4096 bytes) in `tests/unit/base_test.cc`.

2. **Inline Turn Checkpoint Hashing and Verification (`src/engine/checkpoint_file.h`, `src/engine/checkpoint_file.cc`, `src/runtime/llm.cc`)**:
   - `CheckpointFile::Capture`: computes the XXH3-128 digest inline over the 4 KiB-aligned page staging buffer before writing each page to disk, appending to `CheckpointFile::digests()`.
   - `CheckpointFile::Restore`: checks each page's XXH3-128 digest against `digests_` immediately after reading from disk and *before* invoking `prepare()` or copying to device memory. Corrupt page 0 fails cleanly with `mutated == false` (`invalid_state == false`, branch untouched); a corrupt page $i > 0$ fails with `mutated == true` (`invalid_state == true`).
   - `CheckpointFile::Adopt`: takes optional `std::vector<base::Xxh3Digest> digests`, verifying that `digests.size() == ranges.size()` when provided.
   - `Llm::KeepBranch` / `Llm::Adopt`: records `c.file.digests()` into `kept::Record` checkpoints and passes them to `engine::CheckpointFile::Adopt`.

3. **Kept Records and State Keeper (`src/runtime/kept_record.h`, `src/runtime/kept_record.cc`, `src/runtime/state_keeper.h`, `src/runtime/state_keeper.cc`)**:
   - Switched `kept::Digest` from `base::Sha256Digest` to `base::Xxh3Digest` (16 bytes, 32 hex characters).
   - Updated `kept::Encode` and `kept::Decode` for 32-character hexadecimal digests.
   - `HashPlaces` uses `base::Xxh3_128(bytes)` for direct-I/O extent hashing.
   - `StateKeeper::Hash`: when a checkpoint has non-empty inline digests matching its ranges, verifies the file identity and size, syncs file data, and adopts the inline digests into `checkpoint_digests_` directly without re-reading the checkpoint pages from disk.

## Verification results on Spark (`spark`)

All unit and GPU tests compiled and passed natively on `spark` (`spark-c4e2`):
- `base_test`: `Xxh3.MatchesOfficialTestVectorsAcrossAllLengthTiers` and `Xxh3.StreamingMatchesOneShotAcrossChunkBoundaries` pass across all lengths (`0..4096`) and chunk sizes (`1..1024`).
- `live_state_test`: `LiveStateTest.CheckpointCaptureHashesInlineAndRestoreRefusesCorruptPages` verifies inline page hashing, failure with `invalid_state == false` on page 0 corruption, failure with `invalid_state == true` on page 1 corruption, and successful restoration upon repair.
- `kept_state_test`: all record encoding, decoding, craft refusal, and `StateKeeper` tests pass using 128-bit XXH3 digests (32 hex characters).
- `runtime_test` and `llm_scores_test`: verified end-to-end serving and scoring.
