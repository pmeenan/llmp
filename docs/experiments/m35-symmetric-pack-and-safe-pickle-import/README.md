<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 37: Symmetric `compressed-tensors` `pack-quantized`, Real Archive Verification & Safe PyTorch Zip/Pickle Reader (`m35-symmetric-pack-and-safe-pickle-import`)

This experiment implements native import normalization for symmetric `compressed-tensors` `pack-quantized` checkpoints, companion tensor handling (`.weight_g_idx`, `.weight_shape`), GPTQ disk-level static `g_idx` verification, and a safe, non-executing PyTorch `.pth`/`.pt` ZIP and restricted-pickle archive reader adhering to D-009.

## Prospective Protocol

Prospective protocol `/tmp/protocol-m35-symmetric-pack-and-safe-pickle-import.md`
(SHA-256 `c4e4d3dc26a2a2bf45d462db1e5fdf3f4b79344559bfa492543b23571ac45158`)
governed the implementation and verification criteria.

## Implementation Details

1. **Symmetric Midpoint Zeros & Transforms (`src/import/checkpoint.h`, `src/import/checkpoint.cc`, `src/import/transforms.h`, `src/import/transforms.cc`, `src/import/route.cc`)**:
   - Added `AffinePackKind::kSymmetricMidpointZeros` to `AffinePackKind`.
   - Updated `SourcePartBytes` to return `(k / group) * n * scale_bytes` for `kSymmetricMidpointZeros`.
   - Implemented `RepackAffinePart` in `transforms.cc`: handles `kSymmetricMidpointZeros`, validates source and destination byte buffers, and fills destination with midpoint bias byte `0x88` (for 4-bit) or `0x80` (for 8-bit).
   - Handled `kSymmetricMidpointZeros` in `PartRoutePlan::AffineUnpack` and `PartRouteExecution`: dynamically emits rows filled with midpoint bias values without requiring unquantized physical zeros on disk.

2. **Quantization Recognition, Disambiguation & Companion Tensors (`src/import/readers/hf_quant.h`, `src/import/readers/hf_quant.cc`, `src/import/readers/safetensors.cc`, `src/import/normalize.cc`)**:
   - Recognized `"symmetric": true` in `compressed-tensors` `pack-quantized` configs (`config_groups.<group>.weights.symmetric`).
   - Disambiguated `kCompressedPack` dimensions when `w.dims[0] == s.dims[0] && w.dims[1] == s.dims[1] * ratio` (`kRowPackedCodes`, row-packed) vs `w.dims[1] == s.dims[1] && w.dims[0] == s.dims[0] * ratio` (`kGptqCodes`, column-packed) cleanly even when $N \le G$.
   - Synthesized `module + ".weight_zero"` tensor with `kSymmetricMidpointZeros` when in symmetric mode without a `.weight_zero_point` tensor, referencing `s.extent`.
   - Recognized `.weight_g_idx` alongside `.g_idx` and `.weight_shape` (`[2]` `I64` or `I32`) companion tensors, ignoring them as companions in `normalize.cc`.
   - Allowed `"desc_act": true` in `gptq` config, requiring `.g_idx` / `.weight_g_idx` to be present on quantized modules.
   - Implemented `ValidateStaticGidx` in `safetensors.cc`: inspects actual `.g_idx` / `.weight_g_idx` bytes on disk (or in-memory shard) during `ReadSafetensors` / `ParseSafetensors`, verifying `g_vals[k] == k / group` and refusing non-static actorder permutations with `Rule::kUnsupported` (`"GPTQ g_idx is not static group order"`).

3. **Safe Non-Executing PyTorch Zip & Restricted Pickle Reader (`src/import/readers/pytorch_zip.h`, `src/import/readers/pytorch_zip.cc`, `src/import/reader.cc`, `src/import/CMakeLists.txt`)**:
   - Implemented `ParsePytorchZip`, `ReadPytorchZipFile`, and `ReadKokoroDirectory` adhering strictly to D-009 ("Checkpoints are untrusted input... Import validates lengths, paths, hashes, and metadata and never executes checkpoint code").
   - Zip container parsing: parses End of Central Directory (Zip32 and Zip64) and Central Directory records, enforcing uncompressed storage (`compression_method == 0`), rejecting compressed entries (`Rule::kUnsupported`), path traversal (`..` or `/`, `Rule::kContainer`), and out-of-bounds extents.
   - Restricted pickle state machine (protocols 2 to 5):
     - Restricts opcodes to allowlisted subset (`PROTO`, `STOP`, `MARK`, `EMPTY_DICT`, `EMPTY_TUPLE`, `DICT`, `SETITEM`, `SETITEMS`, `TUPLE`, `TUPLE1`, `TUPLE2`, `TUPLE3`, `BININT`, `BININT1`, `BININT2`, `LONG1`, `NEWFALSE`, `NEWTRUE`, `NONE`, `SHORT_BINUNICODE`, `BINUNICODE`, `SHORT_BINSTRING`, `BINSTRING`, `BINPUT`, `LONG_BINPUT`, `MEMOIZE`, `BINGET`, `LONG_BINGET`, `GLOBAL`, `STACK_GLOBAL`, `BINPERSID`, `REDUCE`, `BUILD`). Refuses any other opcode with `Rule::kUnsupported`.
     - Strictly allowlists globals to `collections OrderedDict`, `torch._utils _rebuild_tensor{_v2}`, and `torch {Float,Half,BFloat16,Double,Long,Int,Short,Char,Byte,Bool}Storage`. Refuses any other module or class with `Rule::kUnsupported`.
     - Resolves persistent storage references (`BINPERSID` opcode `'Q'`) to payload file entries `<prefix>data/<key>`.
     - Rebuilds tensors with row-major contiguous stride checks, bounds checks, geometry validation, and maps 0-D scalar tensors (`size_tuple == ()`) to 1-D `[1]` (`dims = {1}`).
     - Flattens nested `OrderedDict`s with `.` separators, and treats a single root tensor as `"weight"`.
   - `ReadKokoroDirectory`: reads `config.json` + `kokoro-v1_0.pth` + all `voices/*.pt` into a single checkpoint with `architecture = "kokoro"`, naming voice weights `voices.<name>.weight`.

## Verification Evidence

All local test suites compiled and executed cleanly in `/home/pmeenan/src/llmp-iq1-packed`:

1. `tests/unit/transforms_test` (14/14 tests passed):
   - Verified `RepackAffinePart` with `kSymmetricMidpointZeros` filling `0x88` and `0x80`.

2. `tests/unit/import_route_test` (16/16 tests passed):
   - Verified route execution and decode parity across all unpack and transform paths.

3. `tests/unit/import_test` (69/69 tests passed):
   - `ImportQuantizationTest.PairsCompressedTensorsSymmetricPackQuantizedWithShape`:
     - Verified symmetric `compressed-tensors` `pack-quantized` with `.weight_shape` and synthesized `.weight_zero` for $N \le G$ ($N=2, G=2$) row-packed and column-packed, and $N > G$ ($N=16, G=2$).
   - `PytorchZipTest.ParsesSyntheticTensorAndScalar`:
     - Verified 2D tensor parsing and 0-D scalar normalization (`() -> [1]`) from synthetic ZIP and pickle bytecode.
   - `PytorchZipTest.RefusesMaliciousAndUnsupportedInputs`:
     - Verified refusal of `GLOBAL` `os.system` and `builtins.eval` with `Rule::kUnsupported`.
     - Verified refusal of unknown pickle opcode with `Rule::kUnsupported`.
     - Verified refusal of compressed ZIP entries with `Rule::kUnsupported`.
     - Verified refusal of path traversal (`..` and leading `/`) with `Rule::kContainer`.
   - `ImportRealArchivesTest.ValidatesRealCheckpointsIfMounted` (tested against live checkpoints in `/mnt/llm/checkpoints/hf`):
     - `google/gemma-4-12B-it-qat-w4a16-ct@1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee`: `ReadSafetensors` succeeded.
     - `casperhansen/llama-3.3-70b-instruct-awq@64d255621f40b42adaf6d1f32a47e1d4534c0f14`: `ReadSafetensors` succeeded.
     - `RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812`: `ReadSafetensors` validated non-static `weight_g_idx` and refused with `Rule::kUnsupported` (`"GPTQ g_idx is not static group order"`).
     - `shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8`: `ReadSafetensors` validated non-static `g_idx` and refused with `Rule::kUnsupported` (`"GPTQ g_idx is not static group order"`).
     - `hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987`: `ReadPytorchZipFile` succeeded on `voices/af_heart.pt` (1 tensor) and `kokoro-v1_0.pth` (548 tensors); `ReadKokoroDirectory` and `ReadSafetensors` succeeded on the full directory (602 tensors total).

4. Header and boundary checks:
   - `python3 tools/llmp_headers.py`: 0 errors.
   - `python3 tools/llmp_boundaries.py`: 767 files, 0 problems.
