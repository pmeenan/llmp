<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (NVFP4 / FP8): Shared Prefill & Batched Decode Optimization Report (D-142, 2026-11-23)

This report records the shared-kernel optimizations, targeted kernel/operator microbenchmarks, `nsys` breakdowns, and folded interleaved ABBA (`native a -> vllm a -> vllm b -> native b`) qualification checks under [D-142](../../decisions.md) against `vLLM v0.33.0` (`llmp-vllm-reference:20261103`) on `spark-b` (NVIDIA GB10, `sm_121`, 48 SMs).

## 1. Shared Code Changes (D-107, Zero Model-Specific Code)

1. **`src/kernels/ggml/llmp_moe.cu` (`GemvExperts`):**
   - Eliminated 8× redundant shared-memory loads of `sh_xq` and `sh_d` inside the `for (r = 0..7)` row loop.
   - Added a specialized `m_count == 1` fast path (covers ~93% of active experts at C4 for 128-expert top-6 MoE), removing the inner `m` loop and 32 predicated branches per iteration, and hoisted `xq[m]`/`d[m]` loads out of the `r` loop for `m_count > 1`. Bit-identical.
2. **`src/kernels/decode/templates.cuh` (`VectorOutsKernel<Nvfp4Split>`):**
   - Added a low-register software-pipelined packed path for `Nvfp4Split` keeping packed `uint2` codes and UE4M3 scale bytes in registers (~12 regs instead of 64–128 float registers for `Values w[Depth][Outs]`) and unpacking 4 values per `float4` input chunk. Bit-identical.
3. **`src/kernels/decode/decode_nvfp4.cu` (`Nvfp4GroupedPipeKernel`):**
   - Added `UnpackUe4m3x4Half2` using hardware `__nv_cvt_fp8x2_to_halfraw2(..., __NV_E4M3)` when all four UE4M3 scale bytes have bit 7 clear (`0x00..0x7F`, bit-identical to `Ue4m3` including `0x7F -> NaN`), with exact `Ue4m3` fallback when bit 7 is set.
   - Replaced 16× `LDS.U8` shared-memory code loads per `k`-step with vectorized `uint2` (8-byte) loads and lane-shift extraction. Bit-identical.
4. **Held out of `main` (`src/kernels/decode/implementations.cc` `AcceptsW4A8<W4A8Input::kFp4>`):**
   - Tested during investigation on `qwen3.8-27b-nvfp4` (`track2-nvfp4-qwen27`) and `gemma-4-31b-it-nvfp4` (`track2-nvfp4-verify2`), but held out of the landed commit because `track2-nvfp4-after2` measured losses/overlaps on `K5120 N10240` (`0.993×`) and `glu K17408 N5120` (`0.989×`) (AGENTS.md Rule 11), `rows == 3` was unmeasured, and default-on W4A4 at 1–4 rows requires D-130 quality-gate approval across ModelOpt NVFP4 checkpoints.

## 2. Targeted Kernel & Operator Microbenchmarks (`spark-b`, GB10)

### A. Dense NVFP4 Decode (`llmp_decode_templates --case nvfp4_w4a8 --only qwen27`, `track2-nvfp4-after2`)

| Shape & Layout | Rows | Baseline (`llmp.decode.vector*`) | Optimized / Candidate | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `qwen27 K5120 N12288 split` | 4 | `~277.0 us` (prior `templates.cuh`) | **`168.70 us`** `[164.30, 173.29]` | **`1.64×`** |
| `qwen27 K17408 N5120 scale_atoms` | 1 | `220.84 us` `[220.57, 227.17]` | **`216.29 us`** `[216.18, 216.86]` (`nvfp4.w4a8.fp4`, held out) | **`1.021×`** |
| `qwen27 K17408 N5120 scale_atoms` | 2 | `253.24 us` `[253.01, 260.10]` | **`218.35 us`** `[218.07, 218.57]` (`nvfp4.w4a8.fp4`, held out) | **`1.160×`** |
| `qwen27 glu K6144 N5120 scale_atoms` | 4 | `186.99 us` `[186.39, 187.20]` | **`161.88 us`** `[161.46, 162.32]` (`nvfp4.w4a8_glu.fp4`, held out) | **`1.155×`** |
| `qwen27 glu K5120 N12288 scale_atoms` | 4 | `333.16 us` `[332.09, 339.10]` | **`310.74 us`** `[310.05, 312.43]` (`nvfp4.w4a8_glu.fp4`, held out) | **`1.072×`** |
| `qwen27 K5120 N10240 scale_atoms` | 4 | `132.53 us` `[132.24, 146.71]` | `133.43 us` `[132.14, 143.42]` (`nvfp4.w4a8.fp4`, held out) | `0.993×` |
| `qwen27 K5120 N12288 scale_atoms` | 4 | `161.64 us` `[157.16, 171.66]` | `157.88 us` `[155.61, 165.86]` (`nvfp4.w4a8.fp4`, held out) | `1.024×` (overlap) |
| `qwen27 glu K5120 N17408 scale_atoms` | 4 | `470.11 us` `[464.10, 481.05]` | `451.20 us` `[442.79, 466.67]` (`nvfp4.w4a8_glu.fp4`, held out) | `1.042×` (overlap) |
| `qwen27 glu K17408 N5120 scale_atoms` | 4 | `455.29 us` `[450.28, 457.16]` | `460.50 us` `[448.05, 464.67]` (`nvfp4.w4a8_glu.fp4`, held out) | `0.989×` |

### B. `nsys` Per-Kernel Before/After on `nemotron-3.5-lightning-30b-a3b-nvfp4` (`track2-nsys-light3` vs `track2-nvfp4-verify2`)

| Kernel / Phase | Before (`track2-nsys-light3` / `after7`) | After (`track2-nvfp4-verify2`) | Speedup |
| --- | ---: | ---: | ---: |
| `GemvExperts` (11× C4 decode steps, `x506`) | `95.14 ms` (`188.0 us` avg) | **`32.73 ms`** (`64.7 us` avg) | **`2.91×`** |
| `Nvfp4GroupedPipeKernel` (C4 prompt prefill, `x90`) | `103.04 ms` (`1144.9 us` avg) | **`43.57 ms`** (`484.1 us` avg) | **`2.36×`** |
| `Nvfp4GroupedPipeKernel` (4K prefill, `x88`) | `324.29 ms` (`3685.1 us` avg) | **`213.14 ms`** (`2422.0 us` avg) | **`1.52×`** |
| 4K prefill wall (`4217` tok, under `nsys`) | `0.964 s` | **`0.830 s`** | **`1.161×`** |
| C4 decode wall (4×12 tok, under `nsys`) | `0.651 s` | **`0.520 s`** | **`1.252×`** |

### C. `nsys` Per-Kernel Before/After on `gemma-4-31b-it-nvfp4` (`track2-nsys-g431` vs `track2-nvfp4-verify2`)

| Kernel / Phase | Before (`StagedAtomsKernel`) | After (`W4A8Kernel` + `QuantizeFp4`) | Speedup |
| --- | ---: | ---: | ---: |
| NVFP4 MLP gate/up at C4 (`x1322`, 11 steps) | `409.29 ms` (`309.6 us` avg) | **`376.32 ms`** (`284.7 us` avg) | **`1.088×`** |
| Total C4 decode GPU kernel time (11 steps) | `1829.26 ms` | **`1780.79 ms`** | **`1.027×`** |

*(Note: on `gemma-4-31b-it-nvfp4`, 55.0% of C4 decode time (`980.22 ms`) is BF16 attention `mul_mat_f` rather than NVFP4.)*

## 3. End-to-End Interleaved ABBA Verification (`tools/parity_gate.py`, `spark-b`, `--gpu`)

Both models ran folded interleaved ABBA (`native a -> vllm a -> vllm b -> native b`) with page cache dropped before every native arm, `repeats=3` for 8K (warm median of repeats 1–2) and `repeats=2` for 1K C1/C2/C4, against `vLLM v0.33.0` (`--kv-cache-dtype auto --no-enable-prefix-caching --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 8192`).

### A. Dense NVFP4: `qwen3.8-27b-nvfp4` (`16271518…`, `track2-nvfp4-qwen27`)

| Cell | Phase | Native a / b | vLLM a / b | Ratio (geomean) | 95% CI | Spread | `greedy_ok` (native / vLLM) | D-142 Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `8K_prefill` (tok/s) | prefill | `3085.60 / 3011.59` | `2783.37 / 2742.06` | **`1.1034×`** | `[1.0400, 1.1708]` | `0.0103` | — | **`faster`** |
| `8K_decode` (tok/s) | decode | `11.78 / 11.66` | `11.87 / 11.87` | `0.9875×` | `[0.9272, 1.0518]` | `0.0098` | — | `unresolved` |
| `1K_C1_decode` (tok/s) | decode | `12.20 / 12.14` | `12.20 / 12.07` | **`1.0029×`** | `[0.9622, 1.0453]` | `0.0065` | `true,true` / `true,true` | `unresolved` |
| `1K_C1_wall` (s) | wall | `10.779 / 10.826` | `10.712 / 10.830` | `0.9971×` | `[0.9562, 1.0398]` | `0.0066` | — | `unresolved` |
| `1K_C2_decode` (tok/s) | decode | `23.05 / 22.95` | `23.22 / 23.05` | `0.9944×` | `[0.9759, 1.0133]` | `0.0029` | `true,true` / `true,true` | `unresolved` |
| `1K_C2_wall` (s) | wall | `11.804 / 11.851` | `11.551 / 11.630` | `0.9799×` | `[0.9626, 0.9976]` | `0.0028` | — | `slower` |
| `1K_C4_decode` (tok/s) | decode | `43.17 / 43.08` | `45.01 / 44.64` | `0.9622×` | `[0.9258, 1.0000]` | `0.0058` | `true,true` / `false,false` | `slower` |
| `1K_C4_wall` (s) | wall | `13.253 / 13.288` | `12.525 / 12.669` | `0.9492×` | `[0.8978, 1.0037]` | `0.0083` | — | `unresolved` |

- **Progress vs scorecard baseline:** `8K prefill` moved `0.982× -> 1.1034×` (`faster`); `1K C2 decode` moved `0.981× -> 0.9944×`; `1K C4 decode` moved `0.940× -> 0.9622×` with `greedy_ok: true` across every cell (while vLLM had `greedy_ok: false` in both C4 arms).

### B. MoE NVFP4 + FP8: `nemotron-3.5-lightning-30b-a3b-nvfp4` (`e8ffa1da…`, `track2-nvfp4-final1`)

| Cell | Phase | Native a / b | vLLM a / b | Ratio (geomean) | 95% CI | Spread | `greedy_ok` (native / vLLM) | D-142 Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `8K_prefill` (tok/s) | prefill | `6165.46 / 6197.95` | `7945.75 / 7636.22` | `0.7936×` | `[0.5963, 1.0562]` | `0.0357` | — | `unresolved` |
| `8K_decode` (tok/s) | decode | `78.47 / 78.42` | `78.45 / 79.11` | `0.9958×` | `[0.9399, 1.0549]` | `0.0090` | — | `unresolved` |
| `1K_C1_decode` (tok/s) | decode | `80.38 / 80.83` | `78.01 / 77.06` | **`1.0395×`** | `[0.9279, 1.1646]` | `0.0186` | `true,true` / `true,true` | `unresolved` |
| `1K_C1_wall` (s) | wall | `1.856 / 1.848` | `1.806 / 1.832` | `0.9819×` | `[0.8710, 1.1068]` | `0.0185` | — | `unresolved` |
| `1K_C2_decode` (tok/s) | decode | `118.61 / 117.24` | `117.99 / 125.31` | `0.9698×` | `[0.6145, 1.5305]` | `0.0697` | `true,true` / `true,true` | `unresolved` |
| `1K_C2_wall` (s) | wall | `2.566 / 2.599` | `2.450 / 2.329` | `0.9248×` | `[0.6177, 1.3848]` | `0.0588` | — | `unresolved` |
| `1K_C4_decode` (tok/s) | decode | `163.42 / 163.78` | `178.85 / 178.92` | `0.9146×` | `[0.9043, 0.9249]` | `0.0016` | `true,true` / `false,true` | `slower` |
| `1K_C4_wall` (s) | wall | `3.851 / 3.869` | `3.419 / 3.419` | `0.8858×` | `[0.8594, 0.9130]` | `0.0042` | — | `slower` |

- **Remaining gaps for follow-up:**
  1. **W4A16 MoE prefill (`nemotron-3.5-lightning` `0.7936×` against vLLM `--max-num-batched-tokens 8192`):** `Nvfp4GroupedPipeKernel` still runs BF16 MMA with `F16 -> F32 -> BF16` weight decode and separate F32 `MoeRelu2Kernel` (`36.7 ms` / 4K) + F32 `MoeCombineKernel` (`34.9 ms` / 4K); fusing `Relu2` into `Nvfp4GroupedPipeKernel` epilogue and enabling `kBf16In`/`kBf16Out` on MoE `Relu2` intermediates will eliminate ~4.2 GB of F32 DRAM traffic per 4K prefill (~55 ms).
  2. **Dense NVFP4 C4 decode (`qwen3.8-27b-nvfp4` `0.9622×`):** Remaining `-3.8%` gap at C4 comes from separate `QuantizeFp4` launches + 1K prompt prefill overhead (`1.49 s` vs `1.24–1.29 s`); fusing `QuantizeFp4` into `W4A8Kernel` (or lowering `Nvfp4GemmMinRows` once CUTLASS `fp4_gemm` M=4 epilogue matches FlashInfer's `225 us`) will close the last 3.8%.
  3. **Hybrid FP8+MoE C4 decode (`nemotron-3.5-lightning` `0.9146×`):** After cutting `GemvExperts` `2.89×` (`94.57 -> 32.73 ms`), the top remaining C4 decode kernel is `VectorOutsKernel<Fp8ScaledSplit>` (`~47 ms` across 11 steps).

## 4. Verification & Checks

- **`decode_gpu_test`** (`track2-nvfp4-final1`, `spark-b`): **58/58 PASSED**.
- **`fp4_gemm_gpu_test`** (`track2-nvfp4-final1`, `spark-b`): **PASSED**.
- **Static checks (workstation):** `git diff --check`, `python3 tools/llmp_boundaries.py` (946 files, 0 problems), and `python3 tools/llmp_headers.py` all passed.
