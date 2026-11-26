<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: Shared NVFP4 W4A16 Prefill & 8K Decode Optimization (`qwen3.5-4b-nvfp4-gguf` D-142 Qualification)

Date: 2026-11-26  
Branch: `t3/optimize-nvfp4-8k-prefill-decode` (base `1f82b043`)  
Hosts: `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs), `spark` (`spark-c4e2`, NVIDIA GB10, `sm_121`, 48 SMs), workstation (`cross` build + `qemu-aarch64` unit tests)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` Phase 1 `speed`, `-np 4` Phase 2 `batch`)  
Artifact: `qwen3.5-4b-nvfp4-gguf` (`d73a66cd906c35d80bbb634ffa8a29b4e0b7f9e7c8f7ef8a2b42ece63162a519`, 426 tensors, context `10,240`, `batch_context = 4,096`, `slots = 4`)

## 1. Starting Baseline & Root-Cause Diagnosis

Starting from `track2-small-prefill-qualify.md` (`track2-sprefill-abba1`, `n=5` on `spark-b`):
- `prefill_8k`: `7,187.24 ± 14.10` vs `7,400.96 ± 101.80 tok/s` (`0.9712×` `[0.9645, 0.9780]`, `slower`)
- `decode_8k`: `68.58 ± 0.36` vs `68.95 ± 0.67 tok/s` (`0.9946×` `[0.9898, 0.9995]`, `slower`)
- `c1_decode` / `c2_decode` / `c4_decode`: `1.0478×` / `1.0540×` / `1.1145×` (`faster`)

An `nsys` (`--cuda-graph-trace=node`) breakdown of 8K prefill + 8K decode pinpointed four shared-path bottlenecks (all D-107 generic, zero per-model branches, D-130 W4A16 BF16 activations preserved):

1. **GDN BF16 intermediates (`bf16_rows`) disabled for `Encoding::kNvfp4` (`src/components/gdn.cc`, `src/planner/fusions.cc`, `src/runtime/numerical_evidence.cc`):**
   - `kBf16Fp8ResultWeights` in `src/components/gdn.cc` omitted `Encoding::kNvfp4`, forcing GDN `in_proj_qkv` and `in_proj_z` GEMMs to emit F32 instead of BF16 and preventing Round-2 `bf16_rows` from rewriting `Op::kMatMul` nodes already sealed with `kBf16F32` by Round-1 `bf16_inputs`.
2. **Gated `llmp.gdn.chunk` emitted F32 into `ConvertInputKernel<__nv_bfloat16>` (`src/kernels/ggml/{gdn_chunked.cu,llmp_ops.{h,cc},capabilities.cc,lower.cc}`, `src/planner/{fusions.{h,cc},pattern.cc}`):**
   - Every GDN layer's gated `llmp.gdn.chunk` wrote F32 output (`21.7 ms/run`) only to be cast immediately to BF16 by `ConvertInputKernel` before `out_proj`.
   - Adding `out_bf16` support to gated `GdnChunkedKernel` (staging `v` in the dead `state_out` buffer during chunks and writing exact `__float2bfloat16_rn` in the gated norm epilogue) plus round-3 planner pattern `gdn_chunk_bf16_out` eliminated **100% of `ConvertInputKernel` launches** (`-22 ms/run`) and sped up `GdnChunkedKernel<8, 2, 2, true>` by **-14.9%** (`332.9 ms -> 282.6 ms` across 3 runs).
3. **Generic `DequantRowsKernel` on GGML `block_nvfp4` (`src/kernels/decode/decode_affine.cu`):**
   - `DequantRowsKernel` decoded 16 weights per thread with per-subblock scale loads (`322.7 ms` across 3 runs).
   - Adding a specialized 2D-grid `DequantNvfp4GgmlBlocksKernel` (1 thread per 64-weight `block_nvfp4`, single 32-bit load for all 4 UE4M3 scales, hardware `__nv_cvt_fp8x2_to_halfraw2` + `E2m1x2` + vectorized `PackBf16x2` writes) cut dequant time by **-20.7%** (`322.7 ms -> 250.4 ms`, `-22 ms/run`).
4. **Unpipelined, non-PDL 1–2 row GEMV for GGML `block_nvfp4` (`src/kernels/decode/{decoders.cuh,decode_nvfp4.cu}`):**
   - `VectorKernel<Nvfp4GgmlBlocks, 1>` consumed **74% of `decode_8k`** (`1,356 ms` / 127 tokens = `10.68 ms/tok`), lacked hardware FP8→FP16 scale decode (`__nv_cvt_fp8_to_halfraw`), was unpipelined for `K < 8192`, and did not use Blackwell PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`), leaving inter-kernel tail-wave bubbles across 248 NVFP4 GEMVs/token even though upstream `AddRmsNormMul`, `GdnNormGate`, and `SwiGlu` kernels already signaled `cudaTriggerProgrammaticLaunchCompletion()`.
   - Adding hardware `__nv_cvt_fp8_to_halfraw` in `Nvfp4GgmlBlocks::Load` plus `Nvfp4GgmlVectorKernel<1|2>` (4-stage raw-compressed prefetch in 12 `uint32_t` registers + Blackwell PDL weight prefetch before `cudaGridDependencySynchronize()` + `cudaTriggerProgrammaticLaunchCompletion()` before epilogue, bit-identical to `VectorKernel<Nvfp4GgmlBlocks>`) lifted `decode_8k` from `0.9946×` (`slower`) to **`1.0216×` (`faster`)** while also lifting C1/C2/C4 decode.

## 2. Shared Code Changes (D-107, Zero Model-Specific Logic)

1. **`src/components/gdn.cc`, `src/planner/fusions.cc`, `src/runtime/numerical_evidence.cc`:** Enabled `gdn.product_bf16_intermediates` (`bf16_rows`) for `Encoding::kNvfp4` on `sm_121` (backed by D-126 evidence pointing to this report), and extended `Building::Finish` with `allow_bf16_seal` / `in_place` so Round-2 `bf16_rows` operates on `kBf16F32`-sealed `Op::kMatMul` nodes.
2. **`src/kernels/ggml/{llmp_ops.h,llmp_ops.cc,gdn_chunked.cu,capabilities.cc,lower.cc}` & `src/planner/{fusions.h,fusions.cc,pattern.cc}`:** Added bit-exact BF16 output (`out_bf16`) for gated `llmp.gdn.chunk` on `sm_121` and round-3 fusion `gdn_chunk_bf16_out`.
3. **`src/kernels/decode/decode_affine.cu`:** Added `DequantNvfp4GgmlBlocksKernel` for `DecoderId::kNvfp4GgmlBlocks` BF16 dequantization.
4. **`src/kernels/decode/{decoders.cuh,decode_nvfp4.cu}`:** Added hardware `__nv_cvt_fp8_to_halfraw` in `Nvfp4GgmlBlocks::Load` and 4-stage raw-compressed pipelined PDL `Nvfp4GgmlVectorKernel<1|2>` (`LaunchNvPdl`), preserving bit-for-bit equivalence with `VectorKernel<Nvfp4GgmlBlocks>`.
5. **Regression tests:** Added `PlannerPatternCoverageTest.GdnChunkBf16OutFusesGatedOutputIntoBf16MatMul` (`tests/unit/planner_test.cc`) and bit-exact BF16 gated output + state checks in `Qwen38FusedTest.GdnChunkIsTheConvolutionAndChunkedRecurrence` (`tests/unit/qwen38_fused_test.cc`).

## 3. D-126 Quality Gate for `gdn.product_bf16_intermediates` on `Encoding::kNvfp4` (`spark-b`, `--gpu-functional --mem 16G`)

- **Job ID:** `track2-nvfp4-qgate9` (`spark-b` / `spark-56f5`, ticket `4508`, `rc 0`)
- **Raw log:** `/home/pmeenan/.local/share/llmp/jobs/track2-nvfp4-qgate9/log`
- **Plan check (`--debug-plans`):** Verified `bf16_rows` (`gdn.product_bf16_intermediates`, `bf16_product_input_and_result`, `nvfp4` / `ggml_nvfp4_blocks`, `k=2560, n=8192/4096`, `qualified_envelope: [1, 4096, 2560, 8192/4096]`) active on every GDN layer during the quality-gate run.
- **Protocol:** Pre-registered F17 corpus (`prompts-short.json` `sha256: e563211f54151852903addd4812ff6054fab8845e95ba1b0e47c41f14fa33479`, 1,023 targets; `prompts-depth.json` `sha256: b718d77cba36c52e27d24e022b2325e91ac0ec461f4678fd140607fe305dfe37`, 9,215 targets), compared via `tools/reference/logits.py compare` against PyTorch `transformers` BF16 truth (`Qwen/Qwen3.5-4B@851bf6e8`: `truth-Qwen3.5-4B-short.jsonl` `sha256: 14ffce7dce8d63af0f5b845577ac1545578fb47463a2d68e7b3de0c8b5fba9f3`, `truth-Qwen3.5-4B-depth.jsonl` `sha256: 02ec2f897045145544b416b5b2c43735275abc767f13736aa409eae2b72d543f`) under F17's truth-closeness rule (`native <= llama.cpp` reference distance to BF16 truth on every metric, `near_tie = 0.5`).
- **Verdict:** **PASS** — strictly closer to BF16 truth than `llama.cpp` on every metric across both `short` (`1,023` targets) and `depth` (`9,215` targets) at both `chunk = 4096` (production prefill chunk) and `chunk = 512`.

| Phase / Run | Targets | Hard mismatches (`near_tie = 0.5`) | Top-1 agreement | Mean `\|dNLL\|` | `\|PPL delta\|` vs BF16 truth | Top-20 overlap | Bound (`<= llama.cpp` vs BF16 truth) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `short` `llama.cpp` ref | `1,023` | `115` (`73` near-tie) | `81.623%` | `0.36238` | `+11.3779%` (`14.2316` vs `12.7777`) | `0.7829` | Reference distance | — |
| `short` `llmp` (`c4096`) | `1,023` | **`89`** (`51` near-tie) | **`86.315%`** | **`0.29970`** | **`+7.0610%`** (`13.6800` vs `12.7777`) | **`0.8190`** | `hard <= 115`, `mean <= 0.36238`, `\|PPL\| <= 11.3779%` | **PASS** |
| `short` `llmp` (`c512`) | `1,023` | **`90`** (`52` near-tie) | **`86.119%`** | **`0.29997`** | **`+7.0175%`** (`13.6744` vs `12.7777`) | **`0.8190`** | `hard <= 115`, `mean <= 0.36238`, `\|PPL\| <= 11.3779%` | **PASS** |
| `depth` `llama.cpp` ref | `9,215` | `1,333` (`573` near-tie) | `79.316%` | `0.43967` | `+15.0449%` (`20.1012` vs `17.4725`) | `0.7776` | Reference distance | — |
| `depth` `llmp` (`c4096`) | `9,215` | **`960`** (`573` near-tie) | **`83.364%`** | **`0.35498`** | **`+8.4687%`** (`18.9522` vs `17.4725`) | **`0.8122`** | `hard <= 1,333`, `mean <= 0.43967`, `\|PPL\| <= 15.0449%` | **PASS** |
| `depth` `llmp` (`c512`) | `9,215` | **`953`** (`578` near-tie) | **`83.386%`** | **`0.35483`** | **`+8.4522%`** (`18.9493` vs `17.4725`) | **`0.8122`** | `hard <= 1,333`, `mean <= 0.43967`, `\|PPL\| <= 15.0449%` | **PASS** |

## 4. D-142 Interleaved ABBA Results (`spark-b`, `--gpu` exclusive)

Runner: `tools/fast_abba.py --mode dual --split-phases auto --blocks 9 --repeats 1 --depths 8192 --cells 1,2,4 --prompt 1024 --gen 128 --gen-long 256 --fail-fast 0` with exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs). Page cache dropped before the exclusive job by `spark-job --gpu`.

- **Job ID:** `track2-nvfp4-abba6` (`spark-b` / `spark-56f5`, ticket `4499`, `rc 0`)
- **Log:** `/home/pmeenan/.local/share/llmp/jobs/track2-nvfp4-abba6/log`
- **Controls:** `greedy_ok = true`, `cache_n_violations = 0`
- **Verdict:** **`QUALIFIED`** (**`8/8 faster`**, `0 slower`, `0 unresolved`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 7548.58 ± 17.46 | 7371.46 ± 61.35 | **1.0241×** | [1.0202, 1.0279] | 0.0158 | `faster` |
| `decode_8k` | decode | 68.83 ± 0.21 | 67.39 ± 1.65 | **1.0216×** | [1.0046, 1.0390] | 0.0610 | `faster` |
| `c1_decode` | decode | 73.30 ± 0.28 | 69.64 ± 1.26 | **1.0527×** | [1.0406, 1.0650] | 0.0443 | `faster` |
| `c2_decode` | decode | 133.27 ± 3.09 | 125.80 ± 2.56 | **1.0593×** | [1.0438, 1.0750] | 0.0667 | `faster` |
| `c4_decode` | decode | 218.73 ± 1.16 | 200.17 ± 3.98 | **1.0929×** | [1.0785, 1.1075] | 0.0540 | `faster` |
| `c1_wall_tok_s` | wall | 67.22 ± 0.19 | 64.08 ± 1.08 | **1.0492×** | [1.0383, 1.0601] | 0.0418 | `faster` |
| `c2_wall_tok_s` | wall | 114.17 ± 0.72 | 108.49 ± 1.88 | **1.0525×** | [1.0430, 1.0621] | 0.0371 | `faster` |
| `c4_wall_tok_s` | wall | 172.55 ± 0.77 | 159.56 ± 2.83 | **1.0816×** | [1.0677, 1.0956] | 0.0509 | `faster` |

Prior confirming `n=5` run on the same `opt8` binary (`track2-nvfp4-abba5`, `spark-b`, ticket `4498`, log `/home/pmeenan/.local/share/llmp/jobs/track2-nvfp4-abba5/log`): `7/8 faster`, `0 slower`, `prefill_8k` `1.0204×` `[1.0069, 1.0341]` `faster`, `decode_8k` `1.0089×` `[0.9823, 1.0363]` `unresolved` (4/5 blocks `1.0043–1.0329×`), `c1/c2/c4_decode` `1.0480×`/`1.0719×`/`1.1084×` `faster`, `greedy_ok=true`, `cache_n_violations=0`.

## 5. Verification & Checks

- **Cross build (`cross`, workstation under `hostlock shared`):** `llmp-runtime`, `planner_test`, `decode_selected_products_test`, `component_admission_test`, `decode_gpu_test`, `qwen38_fused_test`, `approvals_test` **PASSED**.
- **Unit tests (`qemu-aarch64`, workstation):** `planner_test --gtest_filter='*Gdn*:*Bf16*:*EveryRegistered*'` (**24/24 PASSED**), `component_admission_test --gtest_filter='*Gdn*:*Bf16*:*Nvfp4*'` (**11/11 PASSED**), `decode_selected_products_test --gtest_filter='DecodeSelectedProducts.*'` (**25/25 PASSED**), `approvals_test` (**7/7 PASSED**).
- **GPU tests (`spark-b`, `track2-nvfp4-opt8-chk`, ticket `4497`, `--gpu-functional --mem 4G`, log `/home/pmeenan/.local/share/llmp/jobs/track2-nvfp4-opt8-chk/log`):**
  - `Qwen38FusedTest.GdnChunkIsTheConvolutionAndChunkedRecurrence` (**1/1 PASSED**, including bit-exact BF16 gated output & state across tiled/key-grouped F32/BF16 cases)
  - `DecodeGpuTest.*DequantGemm*:*Vector*` (**13/13 PASSED**, including `VectorAndMatrixProductsOfEveryDecoder`, `DequantGemmGgmlNvfp4SupportsBf16OutputAndHeuristicLt`, and `WideVectorProductsKeepTheOneRowBits`)
- **Static checks (workstation):** `python3 tools/llmp_boundaries.py` (0 problems), `python3 tools/llmp_headers.py` (pass), `git diff --check` (clean).
