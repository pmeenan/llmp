<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 NVFP4 and MXFP4 Scale Compression (CSF) in the Importer (`m35-nvfp4-csf-decoder`)

This experiment implements scale compression (CSF) streaming decoding in `src/import/` for NVFP4 and MXFP4 checkpoints (`docs/plan.md` lines 1250–1295):
1. **Relative `"tensors/<filename>.safetensors"` Shard Paths**:
   - `src/import/readers/safetensors.cc`, `src/import/archive_input.cc`, `src/artifact/artifact.cc`, and `src/import/writer.cc`: allow `"tensors/<shard>.safetensors"` relative shard paths under `artifact::schema::IsKeptName` and `ShardName`.
   - Records source provenance for split-directory checkpoints (`Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD`, `GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD`, `DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`).
2. **ModelOpt CSF Quantization Configuration & Pairing**:
   - `src/import/readers/hf_quant.cc`: recognizes `"weight_scale_encoding": "csf"` in `quantization_config` for NVFP4, MXFP4, and MXFP8.
   - Pairs `<module>.weight_scale.{nvfp4,mxfp4}_csf_fixed` with companion `<module>.weight_scale.{nvfp4,mxfp4}_csf_exceptions` (which may be in `skipped_tensors` or in a shard).
   - Validates that non-csf or unknown `weight_scale_encoding` values are refused with `Rule::kUnsupported`.
3. **CSF Streaming Tile Decoders in Import Route**:
   - `src/import/route.h` & `src/import/route.cc`: streaming tile decoders for `CsfCodec::kNvfp4Csf` (`byte-window4-fixed-stream-u24-exceptions/1`) and `CsfCodec::kMxfp4Csf` (`row-base-offset1-u24-exceptions/1`).
   - Supports arbitrary read chunk boundaries, arbitrary tile dimensions (`rows % 16 == 0`, `cols % 2 == 0` for NVFP4; `cols % 8 == 0` for MXFP4), and `(val << 24) | idx` exception patching.
   - Supports both `kSplit` layout (standard row-major `rows x cols`) and `kScaleAtoms` layout (128-row swizzled layout matching CUTLASS / hardware scale layout).
   - Validates decoded scale codes against undefined values (`0x7F` for `UE4M3`, `0xFF` for `E8M0`) and rejects out-of-range exception indices (`idx >= rows * cols`).
   - Keeps runtime state allocated in `struct CsfExecution` behind a pointer in `PartRouteExecution`, preserving `sizeof(PartRouteExecution) == 184` and `sizeof(Copy) <= 256` bytes.

## Prospective Protocol

Prospective protocol `/tmp/protocol-m35-nvfp4-csf-decoder.md`
(SHA-256 `fbd36819470428daec7264231ff8bb4d3f01d8e69ab563aa3158106982093e8b`)
governed the implementation and verification criteria.

## Bit-Exact Real Checkpoint Verification

Decoded scales were verified bit-for-bit against real checkpoint tensors:
- **DeepSeek-V4-Flash-Vision-Exp-lossless-CSF** (`layers.0.ffn.experts.0.w1.scale`, MXFP4 CSF):
  - Fixed stream offset `11748152` (34,816 bytes), exceptions stream offset `11782968` (1,108 bytes).
  - Target shape: `[2048, 128]` (`E8M0`).
  - Decoded SHA-256: `f6d1dded5050229778c779005661fabd9db83ff6b78ea0c1ea488aa41d57ff5c` (bit-exact match to reference receipt).
- **Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD** (`model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale`, NVFP4 CSF):
  - Fixed stream offset `2864687024` (53,760 bytes), exceptions stream offset `1150860` (904 bytes).
  - Target shape: `[2560, 40]` (`UE4M3`).
  - Decoded SHA-256: `e7a16aa0efb0bebaf528eb5053d011875e12ed7b06e183ecebd07ff14ea99220` (bit-exact match to reference receipt).

## Verification

- `tests/unit/import_route_test.cc`:
  - `ImportRouteTest.CsfNvfp4DecodesSplitAndScaleAtoms`: verifies NVFP4 CSF stream decoding to `kSplit` and `kScaleAtoms` with both zero and non-zero exceptions.
  - `ImportRouteTest.CsfMxfp4DecodesSplitAndScaleAtoms`: verifies MXFP4 CSF stream decoding to `kSplit` and `kScaleAtoms` with both zero and non-zero exceptions.
  - `ImportRouteTest.CsfRefusesInvalidGeometryExceptionsAndUndefinedCodes`: verifies geometry checks, out-of-range exception index rejection, and undefined scale code rejection.
  - `ImportRouteTest.CsfRealCheckpointBitExact`: verified bit-exact SHA-256 against DeepSeek-V4 and Qwen3.8 real checkpoint tensors.
- `tests/unit/import_test.cc`:
  - `ImportSafetensorsFilesTest.ReadsShardsWithRelativeTensorsPrefix`: verifies `"tensors/<shard>.safetensors"` parsing and provenance recording.
  - `ImportQuantizationTest.PairsModelOptNvfp4AndMxfp4Csf`: verifies pairing of fixed and exceptions streams, rejection of missing exceptions, and rejection of unknown encodings.
- Full import CTest suite (142 tests) passed on both `native` (workstation) and `spark-native` (`spark-b`).
