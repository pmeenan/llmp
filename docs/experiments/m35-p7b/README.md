<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 Slice P7b — Batched `n > 1` Image-Generation & Edit Waves (`Qwen-Image-2.1`)

## Summary

Slice **P7b** completes batched `n > 1` image-generation and image-editing waves on **Qwen-Image-2.1** (`Qwen/Qwen-Image-2.1@790c92633540aa0cb11d9abf19eb46d861714758`), closes the 64-bit unsigned seed round-trip gap in the image/media APIs, and records the remaining multi-component bring-up scope for `Ming-Image-0.1-Design`.

Building on slice IMGB (which landed T2I batched waves and `ImageWavePolicy`) and slice P7a (which landed single-image Qwen-Image-2.1 edits on `/v1/images/edits` and `/sdapi/v1/img2img`), P7b adds:

- **Shared component `concat.spatial` image-axis broadcast (`src/components/conditioning_blocks.cc`)**:
  - `ConcatSpatialShape`, `ConcatTokenEmit`, and `ConcatSpatialReference` now allow concatenating a single-image tensor (`images == 1`) with a batched tensor (`images == N`) along axis 1 or 2 by repeating the single-image operand across `ne[3]` (`images`) via `ir::Builder::Repeat` (`max_nodes = 2`).
- **Batched `n > 1` edit waves (`src/runtime/component_image_build.cc`, `src/runtime/service_backend.cc`, `src/runtime/image_wave_policy.h`)**:
  - `ComponentImageEditRequest` and `ComponentImageEditGeometry` now accept waves of `1..kMaxSpatialOwners` compatible edit jobs (matching size, steps, prompt, and reference images — covering both a single `n > 1` edit request and concurrent identical edit requests).
  - The VAE encoders, Qwen3-VL vision towers, and Qwen3-VL text encoder run **once per wave** (producing single-image conditioning ports `[1, *, *, 1]`), `txt_norm`/`txt_in`/`txt_out` and `img_in(cond)` run once per step inside the denoiser and broadcast across `images = N` at `concat.spatial` right before the 60 DiT blocks, and the VAE decoder decodes all `N` outputs via latent view ports (`observe_all = true`).
  - Single-image edits (`n = 1`) keep the exact P7a layout digest and graph (zero extra nodes).
  - `ImageWavePolicy::Key` now includes `is_edit` so edit wave costs and T2I wave costs are measured and chosen independently (AGENTS.md rule 11: waves run only where measured ≥ 1.05× faster than sequential).
  - Concurrent edit requests with peer cancellation (`499`) and room halving work through the shared `NodeBackend::GenerateImagesBatch` loop.
- **64-bit unsigned seed round-trip (`src/base/json.h`, `src/base/json.cc`, `src/runtime/api_media.cc`)**:
  - Added `base::json::Value::uint64()` and updated the image, SD WebUI, audio, and video seed parsers plus `FormatSdWebUiResponse` (`seed` and `all_seeds`) so unsigned 64-bit seeds above `INT64_MAX` round-trip without overflowing or formatting as negative numbers (`-1` in SD WebUI still selects a random seed).
- **Benchmark harness (`tools/image_bench.py`, `tools/speed_gate.py`)**:
  - Added `--edit` and `--installed` flags to `tools/image_bench.py` for `/v1/images/edits` wave benchmarking, and fixed `speed_gate.published_ids()` to resolve composition keys in `v1-ids.json`.
- **`Ming-Image-0.1-Design` scope note**:
  - The checkpoint is archived at `/mnt/llm/checkpoints/hf/inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`, but its 5-component pipeline (`mllm` BailingMM2 MoE 20-layer/256-expert encoder, `connector` Qwen2 1.5B 28-layer, `mlp`, 6B DiT, and 4-channel RGBA VAE) has no `bailingmm_moe_v2_lite` mapping, no 5-component composition runner, and no upstream reference container. Per AGENTS.md rule 11 (D-128), it remains explicitly open for its own dedicated bring-up slice.

## Provenance

- **Checkpoint**: `/mnt/llm/checkpoints/hf/Qwen/Qwen-Image-2.1@790c92633540aa0cb11d9abf19eb46d861714758`
- **Edit-capable composition**: `b237b42197445375beb0fa6d863231b9d48eeb4041646080bbc84061d847c727`
  - Text encoder (`model.visual.*` included): `1e75f4c7b0bb3f3d082869ce1f74a9676112a5c9e3ba398daa7bbb1f6903c1a9`
  - Denoiser: `4c08e5f9c14960ea17f09177c34ce41827ff13d94cce3a864ec937f7a899c75a`
  - VAE (`encoder.*` + `quant_conv.*` included): `9489c58eb3ef258bc6845faede1a0cc95314941328000ed70a5203838c330305`
- **Target hardware**:
  - `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)
  - Workstation (`x86-64`, Ubuntu 26.04.1, RTX 3080 Ti `sm_86`, CPU unit tests + discrete GPU catalog tests)

## Spark Jobs (`spark-b`, `--owner p7b`, cwd `~/src/llmp-p7b`)

| Job | Mode | Result | Purpose |
| --- | --- | --- | --- |
| `p7b-build` | `--shared` | `rc 0` | `spark-native` build of `llmp`, `image_serving_gpu_test`, `components_catalog_gpu_test` |
| `p7b-gpu` | `--gpu-functional --mem 64G` | `rc 0` | GB10 `ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu` (1/1 PASS) + real-weight `ImageGenerationServing` (3/3 PASS: T2I `n=3`, T2I `C3`, Edit solo + batched `n=3` + concurrent edit with `499` cancel) |
| `p7b-build-rt` | `--shared` | `rc 0` | `spark-native` build of `llmp-runtime` |
| `p7b-import2` | `--shared` | `rc 0` | Imported edit-capable `Qwen-Image-2.1` (`b237b421…`) into `~/.local/share/llmp/m35-p7b/store` after `m35-p7a/store` cleanup |
| `p7b-time5` | `--gpu` (exclusive) | `rc 0` | Matched sequential (`LLMP_DIAGNOSTIC_IMAGE_BATCH=1`) vs batched (`=16`) 20-step Edit throughput & latency benchmark at 256×256 and 512×512 |

## Real-Weight Quality Verification (`p7b-gpu`, `spark-b`)

All batched images are gated against their solo (`n = 1`) image on the same composition (`kSoloDistanceDb = 39.46 dB`, `tests/unit/image_serving_gpu_test.cc`), with 0 cross-request leak and byte-identical repeatability across back-to-back runs:

| Test (`256×256`, 4 steps, `b237b421…`) | Images vs Solo PSNR (dB) | Floor | Reproducible | Verdict |
| --- | --- | ---: | --- | --- |
| T2I `n=3` wave (`NImagesAreTheirSeedsSingleImagesInOneWave`) | `51.79`, `50.50`, `50.14` | ≥ 39.46 dB | Bit-identical | **PASS** |
| T2I concurrent `C3` padded (`ConcurrentRequestsOfDifferentPromptsBatchAsOneWave`) | `51.37`, `45.95`, `40.93`, `48.57` | ≥ 39.46 dB | `499` peer cancel isolated | **PASS** |
| Edit `n=3` wave (`EditRequestRunsOnRealWeightsAndHonorsRefusals`) | `56.07`, `59.58`, `56.20` | ≥ 39.46 dB | Bit-identical; concurrent edit + `499` cancel isolated | **PASS** |

## Real-Weight Throughput & Latency (`p7b-time5`, `spark-b`, exclusive `--gpu`)

Same `build/spark-native/src/runtime/llmp-runtime` binary, composition `b237b421…`, 20 steps, 1 cold pass + 2 warm passes per cell (`tools/image_bench.py --edit`), warm ranges reported:

### Edit 256×256 (20 steps, peak 42.7–42.8 GiB)

| Cell | Sequential (`BATCH=1`) | Batched (`BATCH=16`) | Speedup | Mean Latency (seq → wave) |
| --- | ---: | ---: | ---: | --- |
| `1x1` | `0.3908–0.3915` img/s | `0.3897–0.3910` img/s | `1.00×` | `2.56 s` → `2.56 s` |
| `1x2` (`n=2`) | `0.3903–0.3913` img/s | `0.4445–0.4462` img/s | **`1.14×`** (disjoint) | `5.12 s` → `4.49 s` |
| `1x4` (`n=4`) | `0.3891–0.3903` img/s | `0.4277–0.4289` img/s | **`1.10×`** (disjoint) | `10.26 s` → `9.34 s` |
| `2x1` (`C2`) | `0.3883–0.3891` img/s | `0.3908–0.3922` img/s | `1.01×` (disjoint) | `3.86 s` → `3.83 s` |
| `4x1` (`C4`) | `0.3872–0.3878` img/s | `0.3785–0.3785` img/s | `0.98×` | `6.45 s` → `8.60 s` |

### Edit 512×512 (20 steps, peak 42.8–42.9 GiB)

| Cell | Sequential (`BATCH=1`) | Batched (`BATCH=16`) | Speedup | Mean Latency (seq → wave) |
| --- | ---: | ---: | ---: | --- |
| `1x1` | `0.1106` img/s | `0.1097–0.1101` img/s | `0.99×` | `9.04 s` → `9.10 s` |
| `1x2` (`n=2`) | `0.1102` img/s | `0.1152–0.1153` img/s | **`1.05×`** (disjoint) | `18.15 s` → `17.36 s` |
| `1x4` (`n=4`) | `0.1099–0.1102` img/s | `0.1215` img/s | **`1.10×`** (disjoint) | `36.34 s` → `32.91 s` |

Because `ImageWavePolicy` measures `seconds / (steps * images)` per `(model, width, height, steps, is_edit)` key and requires `≥ 1.05×` gain (AGENTS.md rule 11), `n=2` and `n=4` edit waves win cleanly (`1.05×–1.14×` with disjoint warm ranges and only `+0.1 GiB` peak memory), while non-winning shapes automatically fall back to sequential execution.

## Verification Summary

- **Workstation CPU (`cpu` preset, `-j8`, under `hostlock shared`)**:
  `ctest -R "Components|ApiTest|ApiMedia|ImageWavePolicy|EngineImage|QwenImage|ImagePipeline|ImageFamily|ImageStage|JsonTest" --no-tests=error` — **185/185 passed** (2 skipped: `unit.QwenImage.InstalledComponentsBind`, `unit.ImageFamily.ThePublishedPipelineIsAdmitted`, requiring Spark v1 store artifacts).
- **Workstation discrete GPU (`native` preset, RTX 3080 Ti `sm_86`, under `hostlock shared`)**:
  `components_catalog_gpu_test` — **5/5 passed**.
- **Spark GB10 (`spark-native` preset, `spark-b`)**:
  - `p7b-gpu`: `ComponentsCatalogGpuTest.EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu` (**1/1 passed**), `ImageGenerationServing` (**3/3 passed**).
  - `p7b-time5`: exclusive `--gpu` Edit 256×256 and 512×512 timing benchmark (**pass**, `1.05×–1.14×` speedup on `n=2`/`n=4` edit waves).
- **Lint & hygiene**:
  - `python3 tools/llmp_headers.py`: pass (0 issues).
  - `python3 tools/llmp_boundaries.py`: pass (938 files, 0 problems).
  - `git diff --check`: pass (clean).
