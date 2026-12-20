<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 record — Hardware-roofline optimizations

**Closed:** 2026-12-04 (`main` `6a670582`; measurements at `b55b3c84`,
approval-table correction at `cd8448f3`). Moved from `docs/plan.md` to keep the
active plan concise. Full roofline, cross-GPU (`sm_121a`, `sm_86`, `sm_89`),
capability-gated dispatch, and self-tuning tables live in
[optimization-inventory.md](optimization-inventory.md#m37-final-roofline--self-tuning-summary-2026-12-04)
and [experiments/m37-roofline/](experiments/m37-roofline/).

## Summary & D-142 qualification

- **100 / 101** approved entries `kQualified`, **1** `kUnresolved`
  (`mtp-gemma-4-26b-a4b-it`, passed `prefill_8k 1.5387×` and `decode_8k 1.2759×`,
  remained `kUnresolved` on `c1/c2/c4_decode`), **0** `kSlower`, **0**
  `kUnmeasured` across all four tables in `src/runtime/approvals.cc` (up from
  M3.5 exit's 87/101 with 9 `kSlower` and 5 `kUnmeasured`).
- **3 NVIDIA targets audited to ≥ 90% roofline (or verified physical floor):**
  - GB10 (`sm_121a`): `234.99 GB/s` pure read / `215.29 GB/s` R+W copy,
    `85.4 TFLOPS` BF16-F32 cuBLAS (`90–98.8%` across major decode formats).
  - RTX 3080 Ti (`sm_86`): `849.74 GB/s` pure read / `801.7 GB/s` copy (6-model
    fitting-format scorecard).
  - RTX 4080 Super (`sm_89`): `714.29 GB/s` pure read (Blind Step 1 → Step 2 →
    Step 3 6-model scorecard).
  - Round 16 audit confirmed genuine diminishing returns (`< ~1–2%` remaining
    recoverable headroom).

## Workstreams (W1–W7)

- **W1 (MoE prefill across formats):** GGUF `MXFP4`/`NVFP4` MoE compact/pair/`GluPair` + F8 `occ=2` (`3f2b6d74`), low-bit MoE `GluPair`/`Prequant` up to `E=1024` (`c026befd`) and all 9 remaining MMQ types (`0abdf4af`), custom Blackwell `cp.async` INT8 MMA for `Q4_K`/`Q8_0` (`b30c60c0`), EXL3 MoE MCG `M32/64` & `128×128×32` 3-stage GEMM (`acbc8c8b`) + 2-CTA/SM `FSTAGE_1BAR` prefill (`a8e24ad3`), fused MXFP8 MoE + `kGateUp` scale-atoms relayout (`3f65dfa5`), NVFP4 MoE `QuantizeRows`/`GluQuantizeRows` vectorization (`c30ad441`), uniform W8A8 FP8 `ScaleGranularityN=16` (`27d32518`), Gemma-4 `prefill_chunk` cap lift (`31d30871`), Inkling-2-Mini 8K chunk + tiled `DualGate` (`e4bad1ec`), MLX `kStages=2` (`a38d7df8`), `GdnChunkedKernel` & `SsmChunkedKernel` zero-spill `TileMt`/`TileNp` (`18c89dcc`, `644b4da0`), `FA2 K128w` + analytical position masks + half-width `F16 Q`/`BF16 O` (`5b5fe680`), `qwen4exp` 8K prefill chunk + rounded-only `HcMixBf16` (`02e9bb27`) + state-aware PLE residency (`d05af4b7`), `max_prefill_capture_rows=512` (`569a9b8a`), and `qwen3.8-flash-next-mlx` `QUALIFIED`.
- **W2 (EXL3 MoE & low-bpw decode):** EXL3 PDL decode chain + Blackwell 0-SMEM 2/3-bit wide-GEMV fallback (`acbc8c8b`), fused gate+up coop decode and `HALF=true` wide GEMV (`a8e24ad3`), lifting EXL3 decode to `93.3–98.6%` of measured GB10 pure-read BW.
- **W3 (Ultra-low-bit & C4+ decode scaling):** Sparse NVFP4 MoE C4 scaling (`75de59bf`), shared Mamba-2 `q16_0` `ssm_state` (`d26015f3`: `nemotron-3-super-120b-a12b-nvfp4` `QUALIFIED`), cooperative HTTP micro-batch coalescing + balanced Mamba-2 joined-prefill + fused NVFP4 MoE GEMV `prequant` (`5d7df2d1`), batched-MTP C2/C4 fixes (`e3cce838`: `mtp-gemma-4-31b-it` `QUALIFIED`; `2254cef1`: `qwen3.8-flash-next-modelopt-mtp-mia47172` `QUALIFIED`), `Q1_0`/`PQ2_0` multi-row `uint4` & INT8 MMA (`98b587b6`), `kPleOwnersMax` `3 -> 4` (`31d30871`), GGUF `VecQ` `P=4` (`c026befd`), and Tensor-Core split-KV absorbed MLA decode (`7205c0db`).
- **W4 (Dense NVFP4 & GGUF prefill):** Persistent FP4 `Residual` + BF16 `ElementC` + lowered `MatMulAdd` bounds (`798a8bd5`), uniform W8A8 FP8 `ScaleGranularityN=16` (`27d32518`), GGUF MMQ `MatMulAdd` + direct `Q8_1` GLU epilogue (`e758723b`), custom `cp.async` INT8 MMA (`b30c60c0`), fused MXFP8 MoE (`3f65dfa5`), fused `llmp.mla.kv_prep` (`7205c0db`), and `kHwFp8` non-TMA FP8 `m16n8k32` (`+29.0%` PF2048 on `sm_89`).
- **W5 (MLX/affine polish & `ncu` audits):** MLX/affine `M=1` 32B decode + `AffineGroupedVector256Kernel` (`66599fd4`), `GdnChunkedKernel`/`HcMixBf16` (`7fc8fe00`), GB10 `ncu` SM pipe-overlap audit ([audit](experiments/m37-roofline/ncu-sm-pipe-overlap-audit.md)), and cross-GPU roofline sweeps.
- **W6 (Byte-reduction, opt-in modes & self-tuning):** Opt-in quantized KV cache (`q8_0`, `q4_0`, `fp8`) with on-chip MMA prefill/decode and warp stores (`606e41e8`, `20c7f8d0`, `5c850211`, `644b4da0`), lossless `AdaptiveDraftController` (overshoot probing beyond `K=5`, `4.500×` code/JSON speedup, `0.0%` prose overhead), unified live self-tuning (`RuntimeTuningStore` + expanded `kernel_autotune`), cooperative HTTP micro-batch coalescing (`5d7df2d1`), and stage-local `RunChainedDraft` + state-aware PLE residency (`d05af4b7`).
- **W7 (M3.5 review carry-overs & verification):** Speech HTTP micro-batch coalesce (`d2a3e3c2`, `qwen3-tts-12hz-1.7b-base` `QUALIFIED`), Humming Cases 2a/2b/3 native baselines (`d2a3e3c2`, `75de59bf`), all 5 `kUnmeasured` encoders qualified (`gemma-4` QAT × 4; `inkling2-mini-vision-bf16` `c6fad5d2`), capability-gated dispatch (`execution::Feature`, `(rung, priority)` monotonicity test, `ARCH_GATING` lint in `tools/llmp_boundaries.py`), `pdl_audit.py` **`0`** production violations across `13,617` functions, **`0`** ASan/UBSan/LSan/TSan bugs, `q16_0` GDN truth quality gate PASS, and all test suites green across `native`, `native-gpu`, `cpu`, `spark-native`, `cross-asan`, and `cross-tsan`.
