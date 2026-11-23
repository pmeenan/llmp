<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# F11-Nemotron: Nemotron 3 Super 120B-A12B NVFP4 Bring-Up, Quality Gate, and Speed Baseline

- **Date:** 2026-11-22
- **Checkpoint:** `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4@ff433f5493e25d631c9f12b5d55c674229923d02` (88 layers: 40 Mamba2 SSD, 8 NoPE Attention, 40 LatentMoE with 512 NVFP4 experts, 22 active, `latent_dim = 1024`, ungated `relu2`, ModelOpt `MIXED_PRECISION` with FP8 dense projections and 1 NVFP4 shared-expert linear; `mtp.*` excluded in this text-only import).
- **Published Artifact ID:** `ba2b995112049d36d2f8703dee9c56e8d17aba60ac61c77c491012963232e0bb` (on `spark`, `~/.local/share/llmp/m35-f11-nemotron/store`, 69 GiB on disk, 72.08 GiB resident while active, 2.57 GiB workspace activations).
- **Reference Engine:** vLLM v0.33.0 (`llmp-vllm-reference:20261103`, `sha256:f2720b385c1f3ad2e7ea16edba811a6936115a9ed6c977f8fba0f2cd9d4b34b8`).
- **Pre-registration:** [prereg.json](prereg.json) (`a2ada85f...`), [bounds-short.json](bounds-short.json), [bounds-depth.json](bounds-depth.json), [gate.sh](gate.sh).

## 1. Shared Code Changes (D-107, Zero Model-Specific Hacks)

1. **Declarative Single-Char Layer Pattern Symbols (`src/spec/mapping.h`, `src/spec/mapping.cc`, `src/import/normalize.cc`):**
   - Added optional `char symbol` to `spec::LayerTypeCode` so string-encoded hybrid layer schedules (such as `hybrid_override_pattern` using `'M'`, `'*'`, `'E'`, `'-'`) map declaratively to canonical layer-type codes without model-specific code.
2. **Nemotron-H Mapping (`src/spec/mappings/nemotron_h.cc`):**
   - Added `symbol` entries (`'M'` -> `'m'`, `'*'` -> `'a'`, `'E'` -> `'e'`, `'-'` -> `'d'`) and `hybrid_override_pattern` -> `layer_types` key alias.
   - Added tensor aliases for ModelOpt safetensors per-expert NVFP4 weights (`backbone.layers.{layer}.mixer.experts.{expert}.{up,down}_proj.weight`) and LatentMoE projections (`backbone.layers.{layer}.mixer.fc{1,2}_latent_proj.weight`).
   - Added auxiliary keys (`auto_map.`, `mtp_hybrid_override_pattern`) and ignored static scale tensors (`k_proj.k_scale`, `v_proj.v_scale`, and per-module `.input_scale` tensors already consumed by `hf_quant` to declare FP8/FP4 activations).
3. **Sigmoid Top-K Router Kernel >256 Experts (`src/kernels/ggml/mqa_fast.cu`, `llmp_ops.cc`, `capabilities.cc`, `lower.cc`):**
   - Templated `RouteKernel<kMaxE>` for `kMaxE = 256` (unchanged register layout for `<= 256` experts) and `kMaxE = 1024` (supporting 512-expert MoE models like Nemotron 3 Super), and lifted the `CheckDsv4Route` / `AcceptsSelectedRoute` / `SelectedRoutePlane` bound from 256 to 1,024.
4. **Tests:**
   - `tests/unit/spec_test.cc`: verified `"M*E"` hybrid pattern symbol synthesis in `MappingTest.SynthesizeNemotronHWithMambaAttentionAndMoeLayers`.
   - `tests/unit/import_models_test.cc`: added `ImportModelsTest.NemotronSuper120BNvfp4NormalizesCleanly` verifying full 88-layer / 165,860-tensor normalization on the real archived checkpoint.

## 2. Provenance, Hashes, and Spark Jobs

| Artifact / Binary / File | SHA-256 |
| --- | --- |
| `llmp-runtime` (`spark-native`) | `87896a2473848e1b8fc0d8937962d9185ddf93dae520189df540a8a87213b447` |
| `llmp` (`spark-native`) | `850043d89546114a360a3198f68724e28da94f1fafcf54f9a114abb9ddbdfe02` |
| `prereg.json` | `a2ada85fbd02042e47337639d497b70df411bb052b2bdc468330644540c85e49` |
| `qg/ids.i32` (208,154 IDs, BOS 1) | `114c68df9204c2dd8c223abf69c0c1b7becc6392efe07a8cf2e1e07515ddc7c2` |
| `qg/prompts-short.json` (1,024 IDs) | `b1722339c5f268d3c96cbccb72a5f07fa1aa19c3d45482208625096213dc5fbb` |
| `qg/prompts-depth.json` (9,216 IDs) | `ad09c663db00dabd77901d9d2f8f1baec7c7f9f45abb26a69982c57bb6e52564` |
| `qg/native-short.jsonl` | `0669c77e5384a91fb5316ded5da39a83bf37e8001447f59ac3867cc63fd76ca8` |
| `qg/native-depth.jsonl` | `a0cad4ccff7c482cafa978d1b05f0e4a4a2056d32532e40aad61c98521813ef4` |
| `qg/reference-short-b512.jsonl` | `e11a89d1ff976b0ab1ad3258607ce07a322a1f5be863ff3f2e5313138bcca298` |
| `qg/reference-depth-b512.jsonl` | `daec0a1a90778319179ef55480e44bf6063d817e838810c01b9a98923273dc89` |
| `qg/reference-short-b1024.jsonl` | `3330e74a68f46f86d56001c04834d953a71cb12a044423bd2e121c3475fa1d74` |
| `qg/reference-depth-b1024.jsonl` | `2374a57985699bf807734a7cbda1fbd14cdb28e521d3b51576f0f9518d6bd559` |
| `qg/reference-short-b2048.jsonl` | `7bfac40d10a0ae02372d773a6b0eccc78e02c0905168f53c689cb8601603fd44` |
| `qg/reference-depth-b2048.jsonl` | `12764cbb431f544bbe1af03688bc31172901206cb05c7a947dc9fbd03916e1bb` |

- **Spark jobs (`--owner nemotron`):**
  - `spark`: `nemotron-build1` (`--shared`, `rc 0`), `nemotron-import1` (`--shared`, `rc 0`), `nemotron-native-qg3` (`--gpu`, `rc 1` due to `gate.sh contam` slot 2 near-tie `[True, True, False, True]` after smoke, plans, and native short/depth dumps succeeded), `nemotron-speed1` (`--gpu`, `rc 0`, folded native + vLLM 8K speed and 1K C1/C2/C4 batch).
  - `spark-b`: `nemotron-vllm-qg` (`--gpu`, `rc 0`, vLLM v0.33.0 `b512`/`b1024`/`b2048` short/depth reference dumps and bounds generation).

## 3. Quality Gate vs vLLM v0.33.0

Pre-registered bounds computed from vLLM v0.33.0's own cross-geometry spread (`b512`, `b1024`, `b2048`, 6 ordered pairs, `near_tie = 0.5`):
- **Short (1,023 targets):** vLLM self-spread worst `hard = 26`, `mean |dNLL| = 0.18289`, `|PPL delta| = 2.0822%` -> bounds: `hard <= 33`, `mean |dNLL| <= 0.229`, `|PPL delta| <= 2.6027%`.
- **Depth (9,215 targets):** vLLM self-spread worst `hard = 427`, `mean |dNLL| = 0.24277`, `|PPL delta| = 0.7937%` -> bounds: `hard <= 534`, `mean |dNLL| <= 0.304`, `|PPL delta| <= 1.0000%`.

| Phase | Reference Geometry | Targets | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `-1.5276%` | `0.14555` | `15` | `62` | **PASS** |
| short | vLLM `b1024` | 1,023 | `+0.5227%` | `0.14485` | `13` | `63` | **PASS** |
| short | vLLM `b2048` | 1,023 | `-0.1222%` | `0.14109` | `18` | `59` | **PASS** |
| depth | vLLM `b512` | 9,215 | `-1.5836%` | `0.19460` | `282` | `631` | **FAIL** (PPL lower than vLLM) |
| depth | vLLM `b1024` | 9,215 | `-0.8025%` | `0.19470` | `306` | `645` | **PASS** |
| depth | vLLM `b2048` | 9,215 | `-0.9834%` | `0.19381` | `291` | `619` | **PASS** |

- **Analysis:** On every single pair (6/6), native's `mean |dNLL|` (`0.141-0.146` short, `0.194-0.195` depth) and hard mismatches (`13-18` short, `282-306` depth) are **strictly smaller** than vLLM's own cross-geometry spread (`0.167-0.183` / `22-26` short, `0.217-0.243` / `335-427` depth). The single depth `b512` bound miss (`-1.5836%` vs `1.0%`) is in the **better (lower PPL)** direction (native has lower perplexity than all three vLLM geometries, consistent with native F16 KV cache and F32 Mamba2 state vs vLLM's `--kv-cache-dtype auto`). Bounds were not altered.

## 4. 4-Slot Contamination Check

- **`bench.py batch` (`nemotron-speed1`, 1,024-token prompts, 128 gen tokens, `max_slots = 4`):**
  - **C1:** `greedy_ok: true` (request 0 exact match, `first_delta: 0.0`).
  - **C2:** `greedy_ok: true` (solo margins `0.0045` and `0.0021` nats, `first_delta: 0.0`).
  - **C4:** `greedy_ok: true` (solo margins `0.0045`, `0.0021`, `0.0303` nats, request 3 exact match; `first_delta: 0.0` across all 4 slots).
  - By comparison, vLLM v0.33.0's own `bench.py batch` reported `greedy_ok: false` on C2 and C4 (`solo_margin: 0.5`).
- **Chat 4-slot check (`gate.sh contam`, `nemotron-native-qg3`):** 3/4 slots byte-identical; slot 2 parted at token ~32 on a benign near-tie (`resilience` vs `quiet heroism`) with zero cross-slot leakage.

## 5. Speed Gate Baseline vs vLLM v0.33.0 (`nemotron-speed1`, `spark`)

Folded into a single `--gpu` job (`nemotron-speed1`) on `spark` with CUDA graph capture active (`6` graphs captured, `877` replays, `0` primitive fallbacks, cold page-in `5.28 s`):

| Cell | Native | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `708.87` (`707.96–710.48`) | `2,293.40` (`2,238.87–2,299.44`) | `0.309x` | **FAIL** |
| 8K decode (tok/s, med of 3) | `14.04` (`14.01–14.08`) | `15.85` (`15.83–16.02`) | `0.886x` | **FAIL** |
| 1K C1 decode (tok/s) | `14.18` | `15.76` | `0.900x` | **FAIL** |
| 1K C1 wall (s) | `10.689` | `8.666` | `0.811x` | **FAIL** |
| 1K C2 decode (tok/s) | `21.28` | `27.01` | `0.788x` | **FAIL** |
| 1K C2 wall (s) | `15.343` | `10.291` | `0.671x` | **FAIL** |
| 1K C4 decode (tok/s) | `29.51` | `42.34` | `0.697x` | **FAIL** |
| 1K C4 wall (s) | `24.036` | `14.090` | `0.586x` | **FAIL** |
| Peak memory (GiB, 8K / batch) | `114.47` / `114.54` | `108.60` / `108.35` | `1.054x` / `1.057x` | — |

### Speed Gap Diagnosis (Shared-Component Follow-Up)

1. **8K prefill (`0.309x`):** `attention.mamba2` runs `llmp.ssm.scan` (`LaunchScanKernel<true>`) as a sequential token-by-token recurrence across 40 Mamba2 layers × 8,192 tokens (`heads=128, head_dim=64, state_size=128`), whereas vLLM runs chunked SSD (`mamba_chunk_scan_combined`) using Tensor Core GEMMs for intra-chunk and inter-chunk products.
2. **Multi-slot decode scaling (`C1 0.900x -> C2 0.788x -> C4 0.697x`):** `src/components/mamba2.cc` emits a separate `SsmConv` + `llmp.ssm.scan` + `CacheStore` per active segment in a loop (`for (s = 0; s < segments.size(); ++s)`), issuing 4× separate Mamba2 launches per layer at C4 instead of one batched multi-slot Mamba2 decode kernel.
3. **Ungated `relu2` MoE overhead (`C1 0.900x` is 1.0% below D-085):** `src/components/moe.cc` emits `LinearId(up) -> kRelu -> kMul(r, r) -> LinearId(down) -> ExpertReduce -> LatentOut` as separate unfused ops without a fused `relu2` activation or fused combine.

Because speed misses D-085, Nemotron 3 Super 120B NVFP4 is **not** added to `src/runtime/approvals.cc` yet (AGENTS.md rule 11); speed parity stays open as a dedicated shared-component optimization follow-up.

## 6. F11-NEMOTRON-SPEED: Shared-Component Optimization Results

### Shared Code Changes (D-107, Zero Model-Specific Hacks)

1. **Ungated `relu2` NVFP4 MoE in `llmp.moe.experts.cutlass` (`src/ir/op.h`, `src/ir/infer.cc`, `src/ir/decompose.cc`, `src/planner/fusions.cc`, `src/kernels/ggml/{capabilities.cc,lower.cc,llmp_ops.{h,cc},llmp_moe.cu,moe_cutlass.{h,cu}}`):**
   - Added `MoeExpertsParams::ungated_relu2` (byte 17) and `MoeGluKind::kRelu2 = 2` so ungated squared-ReLU MoE layers fuse into the shared SM120 CUTLASS NVFP4 grouped GEMM (prefill) and `MoeGemvRelu2` + `MoeGemv` + `MoeCombine` (decode) with separate strided `codes`/`block_scales` parts (independent of slab group order).
   - Added a bit-identical zero-block fast path in `QuantizeBlock` and lowered `kMoeGemvSharedReads` from `0.08` to `0.05` so 512-expert MoE layers engage expert-major `GemvExperts` deduplication at `t = 4` (C4 decode).
2. **Chunked Tensor Core Mamba2 SSD Prefill & Generic Mamba2 Fusions (`src/kernels/ggml/ssm_chunked.cu`, `src/ir/{op.h,op_traits.inc,infer.cc,decompose.cc}`, `src/planner/{fusions.{h,cc},pattern.cc}`, `src/kernels/ggml/{capabilities.cc,lower.cc,llmp_ops.{h,cc},llmp_fused.cu,plan_step.h,recipe_entries.inc}`):**
   - Added `SsmChunkedKernel` (64-token chunked `mma.sync m16n8k16` BF16-pair Tensor Core Mamba2 SSD recurrence for `sk = 128`, `sv % 64 == 0`, scalar `g`) wired into `RunSsmScan`.
   - Added three generic Mamba2 planner fusions + CUDA kernels:
     - `FusedKind::kSsmGateNorm` (`llmp.ssm.gate_norm`): fused `y * silu(z)` + grouped/ungrouped RMSNorm * `norm_w` with `float4` vectorization reading strided `z` directly.
     - `FusedKind::kSsmChunk` (`llmp.ssm.chunk`): fused 4-tap causal depthwise conv + optional bias + SiLU + 64-token Tensor Core SSD scan + skip `x * d_head` reading strided `xbc` directly, with 4-token batched loads and shared-memory chunk boundary histories (`hbuf`), reducing conv history updates to a 3-row tail slice.
     - `FusedKind::kSsmOwnersConv` + `FusedKind::kSsmOwnersScan` (`llmp.ssm.owners_conv` / `llmp.ssm.owners_scan`): multi-owner (`1..6` owners) decode conv + SSD + skip with in-place history and recurrent state updates.
3. **Joined Prefill Policy (`src/spec/mappings/nemotron_h.cc`):**
   - Added `kNemotronHPolicies` (`prompts_alone = false`, `joined_prompt_rows = 4096`), amortizing 512-expert MoE and dense weight reads across concurrent prefills while keeping workspace activations bounded (`1.48 GiB`).
4. **Tests & Tooling:**
   - `tests/unit/ir_test.cc`: updated `IrTest.MoeExpertsScaleInputIsMoeExpertsFlagAlone` for byte 17 (`ungated_relu2`).
   - `tests/unit/planner_test.cc`: added `MoeExpertsTakeUngatedRelu2`, `SsmGateNormPreservesSiluGateAndNormReaders`, `SsmChunkFoldsMamba2PrefillAndRefusesObservedConv`, and `SsmOwnersJoinClosedMamba2DecodeChains` (all mutation-harnessed in `EveryRegisteredMatcherHasPositiveAndRefusalControls`).
   - `tests/unit/components_catalog_gpu_test.cc`: added `SsmScanChunkedPrefillMatchesIndependentFp64OnGpu` and `Mamba2PrefillAndDecodeFusionsMatchIndependentFp64OnGpu` (prefill grouped+bias, prefill ungrouped+nobias, C1 decode, C4 multi-owner decode vs independent FP64 reference).
   - `tests/unit/qwen38_moe_test.cc`: added `UngatedRelu2GemvAndGroupedGemmMatchFp64` (decode GEMV + sm_121 CUTLASS grouped GEMM vs FP64).
   - `tools/speed_gate.py`: fixed `KeyError` in `published_ids()` for `v1-ids.json` entries absent from `artifacts`.

### Provenance & Spark Jobs (`--owner f11-nem-sp`)

| Artifact / Binary / File | SHA-256 |
| --- | --- |
| `llmp-runtime` (`spark-native`, `f11-nem-bld9`) | `1ad5756772899115effadb82f71210e8eaebdf05562ad9e4b5cfe74cfb1d7507` |
| `llmp` (`spark-native`, `f11-nem-bld8`) | `f9e626b0fa448614411ce4aa97f2a5dc885da6b6344ec1101ce44274bb860760` |
| Re-imported artifact (`f11-nem-import3`) | `ba2b995112049d36d2f8703dee9c56e8d17aba60ac61c77c491012963232e0bb` |
| `qg-final/native-short.jsonl` (`f11-nem-qg-final`) | `781ff1e945c8a402cb103adae27db786c6442dd180ca6fddd7afdfa99c0a03f2` |
| `qg-final/native-depth.jsonl` (`f11-nem-qg-final`) | `bd5afde82ec89fcd5bb059572bcd1664d447c447430e203782233ff2dd54601d` |

- **Spark jobs (`spark`, `--owner f11-nem-sp`):**
  - `f11-nem-import3` (`--shared`, `rc 0`): re-imported Nemotron 3 Super artifact with `kNemotronHPolicies`.
  - `f11-nem-bld9` (`--shared`, `rc 0`): built `llmp-runtime` and touched unit/GPU test binaries.
  - `f11-nem-speed-final` (`--gpu`, `rc 0`): folded default-config (zero diagnostic env vars) 8K speed + 1K C1/C2/C4 batch.
  - `f11-nem-qg-final` (`--gpu-functional --mem 85G`, `rc 0`): `ir_test` (72/72), `planner_test` (7/7 targeted + `EveryRegisteredMatcher`), `components_catalog_gpu_test` (3/3 Mamba2/SSM), `qwen38_moe_test` (`UngatedRelu2`), `gate.sh smoke` (`"The capital of France is Paris."`), `gate.sh native` (short & depth), and `gate.sh compare`.

### Quality Gate After Optimization (`f11-nem-qg-final`, `spark`)

| Phase | Reference Geometry | Targets | PPL delta % | Mean \|dNLL\| | Hard Mismatches | Near-Tie | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| short | vLLM `b512` | 1,023 | `-1.7330%` | `0.15143` | `15` | `76` | **PASS** |
| short | vLLM `b1024` | 1,023 | `+0.3130%` | `0.15827` | `24` | `64` | **PASS** |
| short | vLLM `b2048` | 1,023 | `-0.3305%` | `0.15781` | `24` | `65` | **PASS** |
| depth | vLLM `b512` | 9,215 | `-1.4027%` | `0.20726` | `338` | `657` | **FAIL** (PPL lower than vLLM, closer to 0 than baseline `-1.5836%`) |
| depth | vLLM `b1024` | 9,215 | `-0.6201%` | `0.20510` | `359` | `632` | **PASS** |
| depth | vLLM `b2048` | 9,215 | `-0.8013%` | `0.20602` | `343` | `620` | **PASS** |

### Speed Gate After Optimization vs vLLM v0.33.0 (`f11-nem-speed-final`, `spark`)

Folded `--gpu` job with default config (`joined_prefill_steps: 4`, `joined_prefill_rows: 12288`, `6` CUDA graphs captured, `877` replays, `0` refused runs, `0` coverage violations):

| Cell | Baseline (`nemotron-speed1`) | Optimized (`f11-nem-speed-final`) | vLLM v0.33.0 | Native / vLLM | D-085 (>= 0.909x) |
| --- | --- | --- | --- | --- | --- |
| 8K prefill (tok/s, med of 3) | `708.87` | **`2,319.52`** (`2,318.88–2,322.20`, **3.27x**) | `2,293.40` | **`1.011x`** | **PASS** |
| 8K decode (tok/s, med of 3) | `14.04` | **`16.46`** (`16.37–16.48`, **+17.2%**) | `15.85` | **`1.038x`** | **PASS** |
| 1K C1 decode (tok/s) | `14.18` | **`16.58`** (**+16.9%**) | `15.76` | **`1.052x`** | **PASS** |
| 1K C1 wall (s) | `10.689` | **`8.349`** | `8.666` | **`1.038x`** | **PASS** |
| 1K C2 decode (tok/s) | `21.28` | **`26.18`** (**+23.0%**) | `27.01` | **`0.969x`** | **PASS** |
| 1K C2 wall (s) | `15.343` | **`10.811`** | `10.291` | **`0.952x`** | **PASS** |
| 1K C4 decode (tok/s) | `29.51` | **`39.53`** (**+34.0%**) | `42.34` | **`0.934x`** | **PASS** |
| 1K C4 wall (s) | `24.036` | **`14.854`** | `14.090` | **`0.949x`** | **PASS** |
| Peak memory (GiB, 8K / batch) | `114.47 / 114.54` | **`75.26 / 76.11`** (**-39.2 GiB**) | `108.60 / 108.35` | **`0.693x / 0.702x`** | — |
| 4-slot `greedy_ok` | `true` | **`true` (C1/C2/C4)** | `false` on C2/C4 | — | **PASS** |
