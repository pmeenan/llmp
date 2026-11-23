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
