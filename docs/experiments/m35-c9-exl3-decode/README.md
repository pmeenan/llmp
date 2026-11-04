<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# C9 decode goldens (`m35-c9-exl3-decode`, `-affine-decode`, `-ct-decode`, `-pq2-decode`)

Real archived tensors dequantized by upstream code in pinned reference images, compared with our
CPU decoders by `M35RealWeightsTest` (`tests/unit/m35_format_and_kernel_qualification_test.cc`,
label `models`). Goldens are small JSON (all four together 1.3 MB; no binary file is stored). The
bit-exact comparisons (affine, ct, pq2) keep, per case, the SHA-256 of upstream's exact F32 output
bytes plus 16 sampled values (positions from the seeded rule in `tools/reference/decode_golden_json.py`,
recorded in each golden); the test hashes our decode of the same rows and requires equality (which
subsumes the 0 / 1e-5 bounds in their `bounds.json`). The tolerance comparison (exl3) keeps upstream's
F16 values as hex (lossless: upstream reconstructs in F16), 16 rows per case. Each `golden/` directory
holds the golden (`*.json`), `provenance.json` (generator, command, image, source pin,
checkpoint files with sizes and SHA-256) and `bounds.json`, registered before the generating job
ran (the job's log printed `sha256sum` of the bounds files first: `c9-gen2` and
`c9-exl3gen3` on `spark-b`, and `c9-rv-ctgen` for `-ct-decode`, bounds `9aac3a77…`).

| Experiment | Generator | Reference | Cases | Measured (job `c9-t3`, 128 rows per EXL3 case before the storage cut; `c9-regen` regenerated the goldens, same bounds hashes) |
| --- | --- | --- | --- | --- |
| `m35-c9-exl3-decode` | `tools/reference/exl3_decode_golden.sh` | ExLlamaV3 1.6.6 `LinearEXL3.get_weight_tensor()` | mcg K=2,3,4,5,6,8; mul1 K=2,2.5,3,4,5,6; 16 output features each (rms/rms and max/rms are over those 16 rows) | rms/rms 4.6e-4 to 4.7e-4; max/rms 3.4e-3 to 1.6e-2 (mul1 K=6); bounds 4e-3 and 2e-2: F16 rounding upstream, no layout or codebook difference |
| `m35-c9-affine-decode` | `tools/reference/quant_decode_golden.sh` | AutoAWQ 0.2.9 `dequantize_gemm`; MLX 0.32.4 `mx.dequantize` | AWQ q_proj and down_proj; MLX 4-bit g64 down_proj and 8-bit g64 router gate; 64 rows each | 0 (bit-equal); scales widened to F32 before the upstream call |
| `m35-c9-ct-decode` | `tools/reference/ct_decode_golden.sh` | compressed-tensors 0.20.1 `PackedQuantizationCompressor.decompress` | Gemma 4 E2B QAT W4A16 q_proj and down_proj, 12B down_proj (symmetric int4, g32, actorder null); 32 rows each | 0 (bit-equal, job `c9-rv-test`); BF16 scales widened to F32 before the upstream call |
| `m35-c9-pq2-decode` | `tools/reference/pq2_decode_golden.sh` | PrismML llama.cpp `prism-b12128-d7b2896` gguf reader and `to_float` | 5 Ternary-Bonsai-27B-PQ2_0 tensors, 64 rows each | 0 (bit-equal) |

Not covered, and why: EXL3 3inst (no archived linear is 3inst); GPTQ and actorder = group
compressed-tensors (the archived shuyuej GPTQ and RedHatAI w4a16 checkpoints carry non-static
`g_idx`, which the importer refuses, asserted by
`ArchivedGptqAndCompressedTensorsDescActCheckpointsAreRefused`); ggml Q2_0 (the archived
Ternary-Bonsai "Q2_0" file holds PQ2_0 blocks under type 42); GGML Q5_0, Q8_1, Q8_K, IQ1_S, IQ1_M,
TQ1_0 and NVFP4 (no archived tensor; synthetic full-range comparison with ggml only).
