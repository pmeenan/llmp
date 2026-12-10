<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.8 Record — Qwen4-35B-A3B Support & Hardware-Roofline Optimization

Ran 2026-12-07 to 2026-12-09 and exited `done` on `main` at `353c8063` on the
owner's approval. M3.8 delivered first-class native support, multimodal ViT
vision, speculative drafters (native `1207` MTP and external DFlash2), GB10
hardware-roofline optimization across 5 waves (jointly `nsys` signed off at
`52d11ae8`), and full post-review correctness hardening (`b1cdb5f8..353c8063`)
for **Qwen4-35B-A3B** (`Qwen/Qwen4-35B-A3B`, Apache-2.0) across every archived
checkpoint format, with all optimizations landed in shared components, patterns,
and kernels (D-107).

---

## Completed Scope

### 1. Core `qwen4_moe` / `qwen4_moe_text` Mapping, 128-Part `0 B`-VRAM PLE & Formats (`ace5971f`, `e04735e3`)
- Mapped `qwen4_moe` / `qwen4_moe_text` (`Qwen4MoeForConditionalGeneration`) onto
  shared `qwen4exp`, normalized 1-based `ple_layer_ids: [2]` → 0-based
  `layers.1.ple.*`, and added 128-part split n-gram PLE (`0 B` VRAM
  SSD/page-cache + resident, BF16 / scalar-scale FP8 / GGUF
  `per_layer_token_embd`).
- Added native Qwen4 `tiktoken.model` / `tokenizer-compat/` discovery, GGUF
  `"qwen4"` pre-tokenizer preset (with whole-piece `ignore_merges = true` in
  both GGUF preset and `ReadHfTiktokenTokenizer`, `b1cdb5f8`), and all 3
  archived chat template SHA-256 hashes.
- Imported and verified end-to-end on GB10 with zero overrides:
  - `Qwen/Qwen4-35B-A3B-FP8@aeea6b31` (official block-FP8)
  - `RadixArk/Qwen4-35B-A3B-NVFP4@b5e5f103` (`modelopt` NVFP4 + FP8 PLE)
  - `kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn@629eca16` (`compressed-tensors`
    NVFP4 experts + block-FP8 dense/attn)
  - `ggml-org/Qwen4-35B-A3B-GGUF@a13293c9` (`Q4_K_M`, `Q8_0`)
  - `unsloth/Qwen4-35B-A3B-GGUF@252c8a4e` (`UD-Q4_K_XL`)
  - `turboderp/Qwen4-35B-A3B-exl3@e13beea6` (`2.65`/`4.17`/`6.08` bpw)
  - `unsloth/Qwen4-35B-A3B-MLX-4bit@ee9d2107`

### 2. Native `1207` MTP, External DFlash2 (`K=7`/`B=8`) & QSA Ring (`53ecb2e5`, `e71a56ac`, `ecf2f050`)
- Native 1-layer hybrid `full_attention` `1207` MTP across safetensors (fused
  BF16 & split FP8), GGUF (standalone `mtp-*.gguf` & unsloth `blk.40`), EXL3
  (`mtp{2,4,6}.safetensors`), and MLX (`model-mtp.safetensors`), with
  `kMtpFolds` / `kMtpNativeFolds` verified on GB10.
- External **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55`, Apache-2.0,
  `block_size=8`, `selector_top_k=16`) generalized to `qwen4exp` with
  `TapPoint::kLayerMixed` (`attn_mix` output at `tap_layer + 1`, lifting code
  greedy AL `2.54 → 4.506`) and shared `VerifyWidthSelector` adaptive verify
  trimming (`+23.9%` C1 prose vs fixed `K=7`).
- Power-of-2 QSA indexer ring alignment (`QsaCellAlign(ratio)`) plus
  non-power-of-two `read_block` rounding, large-ratio (`512`) lowering,
  multimodal M-RoPE per-axis block positions, `O(chunk)` step-windowed staging
  (`16 B` C1 / `64 B` C4 at any context length), and mixed fused/unfused QSA
  support (`c4860f84`, `b5e0ad40`, `6ade94fa`).

### 3. EXL3, MLX-4bit & ViT Vision Tower (`qwen4_moe_vision` / `qwen3vl_merger`)
- **EXL3 (`9239f132`..`c9f674a7`):** `exl3_ngram_trellis` 128-shard PLE
  (`Exl3RingRowsKernel`), standalone `mtp{2,4,6}.safetensors`, `4.17 bpw` on
  GB10 **formally D-142 `QUALIFIED`** (`n=3` ABBA `tools/parity_gate.py
  --equiv-bound 0.01`, `rc=0` vs `ExLlamaV3 v1.7.1`: `prefill_8k_warm` `1.0359×`,
  `decode_c1_vs_ctx0` `1.0250×`, `decode_c1_vs_ctx256` `1.0238×` at `b4f21648`;
  lifted in `c9f674a7` to `63.17 tok/s` C1 ABBA and `172.92 tok/s` C4 Agg ABBA /
  `176.17` decode-only, `190/190` 8-bit projections on `exl3_gemv_128_pdl`).
  `2.65 bpw` verified on `wsl` RTX 4080 Super (`sm_89`, 16 GB, `budget_gib=0`,
  `0 B` VRAM PLE: `5,486.2 tok/s` 4K pf, `96.6–98.0 tok/s` C1, `Setup()` passing
  at all chunks `4096/2048/1024`, `max_slots=4`).
- **MLX-4bit (`9239f132`..`52d11ae8`):** General `{4,5,6,8}`-bit
  `AffineGroupedPipe` + L2-tiled HC corridor `DequantAffineToHalfKernel<HalfT>`
  + zero-SMEM streaming warp & intra-CTA Warp-K-Reduce 8-bit affine decode
  `M=1..8` + `kWidth=8` 5-bit MoE, 128-shard affine PLE, `qwen4_moe`
  zero-centered norm fold, `model-mtp`: `4,278.7 tok/s` warm 8K pf (`7,904`-tok
  ABBA) / `4,451.4 tok/s` (`8,108`-tok bench), `58.98 tok/s` plain C1 (`+31.1%`),
  `135.9` cold / `144.41 tok/s` warm C4 Agg (`+39.0%`), `+MTP` `75.21 tok/s`
  code (`+19.4%`).
- **ViT vision tower (`4228be55`, `d334f38e`, `71a528f2`, `6ade94fa`):** Wired
  across Safetensors, GGUF `mmproj`, MLX, and EXL3; processor resize bounds
  derived from `preprocessor_config.json` (`64–16,384` cells, retaining `50×50`
  grid on `1600×1600` images and adapting `kNSide` to `[min_pixels, max_pixels]`);
  end-to-end GB10 GPU multimodal parity verified against
  `llmp-llamacpp-reference:20261207` across GGUF (`mmproj`), Official FP8, and
  EXL3 Trellis.

### 4. Shared Lossless Optimization Waves (Waves 1–5)
- **Wave 1 (`ace5971f..30887869`):** `0 B`-VRAM 128-part n-gram PLE; exact FP32
  2×16 Schur-complement WY `GdnChunkedKernel` + 4-way `QsaAttnPrefill4Kernel` +
  `QsaSelectStreamKernel` (`ef984238`); fused BF16/F16 HC corridor (`5ba9a132`,
  `30887869`); Block-FP8 MoE W8A8 TC prefill & streaming GEMV decode
  (`96cc2e25`); `M=1..8` BF16 streaming GEMV/siblings + NVFP4 batch crossover
  (`019d81be`); shared `VerifyWidthSelector` (`ecf2f050`).
- **Wave 2 (`03b885a3..ba7746a5`):** Overlapped paged-PLE prefetch + discrete
  `StartupBudgetCap` (`03b885a3`); L2-resident HC corridor strip-mining + 8-wide
  `MoeCombineSortedHcPrepFast8` (`52a7eca6`, `e2211b60`, `d52ce415`); Block-FP8
  MoE 2-CTA/SM pipelining + sorted inline-quant corridor + `bf16_moe_down`
  (`a51d2214`, `cb3a5e64`); EXL3 L2 sub-chunking & high-bit decode tuning
  (`97f33fcd`, `02acbd19`); GDN chunked SMEM staging (`1.16×`) + capability-gated
  2-CTA cluster split (`608eb073`); NVFP4 `BM=64` fused GLU+quant with
  CUTLASS-swizzled scales (`d230aea0`); MLX `{4,5,6,8}`-bit `AffineGroupedPipe`
  (`e2b41a29`, `730b3468`); mixed-quant `hc_attn` fusion (`-339 ms`) +
  `Q80Int8MmaKernel` tuning + `kPreparedI16ProductGlu` (`ba7746a5`).
- **Wave 3 (`2a74b3cc..1eb8c5e1`):** `compact_expert_min_rows` `2048 → 256` +
  `Q5_K` `bf16_moe_down` (`2a74b3cc`); separate discrete-GPU `"host"` catalog
  domain + Ada `sm_89` FP8 corridor tolerance (`3781a01b`); 4-deep HC decode
  prefetch (`233.4 GB/s` = `99.3%` ceiling) + 128-thread `GemvBf16HcFoldKernel`
  (`235.8 GB/s`) (`82a878ae`); non-coop PDL `exl3_gemv_128_pdl` + `CTA_WK=4`
  `exl3_moe_coop` (`b4f21648`); zero-SMEM streaming warp + Warp-K-Reduce 8-bit
  affine decode (`1eb8c5e1`).
- **Wave 4 (`43c47ef6..603c9c27`):** Pre-draft `VerifyWidthSelector` + separate
  `plain_ms` cost model (`43c47ef6`, `Kenwaylabs +DFlash2` warm C4 Agg
  `100.4 → 130.46 tok/s`); PDL on all 5 grouped routing kernels + fused
  `down_proj` descriptor emission eliminating 40 `RouteDescriptorsOnly`
  launches/tok (`7c418142`); capability-gated `PairListJ = 128` for custom INT8
  MMA MoE GLU (`c1dfea09`); zero-SMEM 8-bit affine `M=2..8` + `kWidth=8` 5-bit
  MoE (`ba8b9dae`); `exl3_gemv_128_pdl` `K=6/8` & `M=1..8` + 3× faster partial
  `rotate_chunk` (`603c9c27`).
- **Wave 5 (`c9f674a7..52d11ae8`):** EXL3 partial-K slice rotation in
  `exl3_gemv_128_pdl` + full `M<=8` gate (`c9f674a7`); `PerDeviceMaxSmem`
  memoization of `cudaFuncSetAttribute` across 23 kernel & CUTLASS 3.x sites
  (`fd525c0f`); L2-tiled HC corridor prefill for quantized GGUF and affine
  weights (`52d11ae8`, lifting `UD-Q4_K_XL` warm 8K pf `+22.2%` ABBA / `4,039.3`
  final run and `Q4_K_M` `+11.7%` ABBA / `4,336.7` final run).

### 5. Post-Review Correctness Hardening (`b1cdb5f8..353c8063`)
- Whole-piece `ignore_merges = true` for Qwen4 GGUF preset & `ReadHfTiktokenTokenizer` (`b1cdb5f8`).
- Native Qwen4 vision resize bounds from `preprocessor_config.json` & pixel-bounded `kNSide` (`71a528f2`, `6ade94fa`).
- Top-1 FP8 sorted down eligibility, per-weight `params.fp8_inputs` on all grouped FP8 W8A8 selectors, and `cudaFuncGetAttributes` `ptxVersion/binaryVersion >= 90` guard on `GdnChunkedClusterKernel` (`6def527a`).
- QSA logical cache offsets vs image M-RoPE per-axis block positions (both unfused & fused), large pooling ratio `cell_pad`, non-power-of-two `read_block`, `O(chunk)` `16 B` decode staging window, mixed fused/unfused QSA support, and `qsa_indexer_bench` fixes (`c4860f84`, `4e659322`, `82585ce2`, `b5e0ad40`, `5317c172`, `6ade94fa`, `98b68fc6`, `ab00f12b`).
- IR-proven `SelectedOperand::sole_consumer` + `ir::TensorId` + per-graph `TensorRef::handle()` matching and preserved `pair_out` across `InvalidateScratchCache()` for FP8 sorted handoff (`effed3f7`, `ab00f12b`, `404f41f2`, `353c8063`).

---

## Verification & Qualification Evidence

- **Full shared `-LE 'models|timing'` suite (`spark-b`, `82585ce2`):**
  `5,880` passed (`4,907` CPU + `973` GPU), `0` failed, `5` verified skips.
- **Targeted GPU/CPU re-verification at `353c8063` (`spark-b`):**
  `fp8_moe_gpu_test` `11/11` (Cases A–H), `decode_selected_grouped_test` `14/14`,
  `ggml_lower_qwen38_test` `60/60`, `qwen38_fast_test` QSA `13/13`,
  `image_preprocess_test` `21/21`, `vision_mapping_test` `15/15`,
  `llmp_qsa_indexer_bench` (`1 256`, `17 256`, `3 8193` all rc 0); Official FP8
  warm 8K PF `5,420.6–5,520.0 tok/s` (`404f41f2`).
- **Binary-wide PDL audit (`llmp-runtime`, `-arch sm_121a`):** `14,783–14,973`
  functions audited, `0` violations.
- **Boundary & header checks:** `1,002` files, `0` problems.
- **Joint final `nsys` roofline sign-off (`52d11ae8`):** Fresh traces across all
  6 formats on both Sparks (`0` `*Synchronize`, `0` `cudaFuncSetAttribute`, `0`
  `RouteDescriptorsOnlyKernel`, `0` standalone `op_silu`, `0`
  `exl3_mgemm<8>`/`exl3_gemm<8>` on decode). Full numbers in
  [optimization-inventory.md](optimization-inventory.md#m38-qwen4-35b-a3b-roofline--shared-kernel-summary-2026-12-09-head-52d11ae8).
- **Formal D-142 `n=3` ABBA qualifications (`--equiv-bound 0.01`, `rc=0`):**
  - `ggml-org` GGUF `Q4_K_M` vs `llama.cpp b13043` (`QUALIFIED`)
  - `turboderp` `EXL3 4.17 bpw` vs `ExLlamaV3 v1.7.1` (`QUALIFIED`)

## Retained Open Items (Handed to M3.10)
- Standing v1 store publication (`selfart-v1-artifacts` / `v1-ids.json`),
  `src/runtime/approvals.cc` registration for Qwen4-35B-A3B rows, and formal
  `n >= 3` ABBA runs for remaining Qwen4 formats (tracked in M3.10).
- Opt-in `nvfp4` QSA KV cache mode (`7.1 GiB` for 1M ctx) and full-model GB10
  BF16 truth run.
