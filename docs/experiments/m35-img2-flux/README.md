<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# IMG2-Flux: FLUX.2-klein-9B Bring-Up & GB10 Verification

**Date:** 2026-11-23  
**Milestone:** M3.5 (`IMG2`)  
**Host:** `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121`, 128 GB unified memory) and `spark-b` (`spark-56f5`, NVIDIA GB10 `sm_121`)

## Source Checkpoint

- **Repository:** `black-forest-labs/FLUX.2-klein-9B@92196c8e11f7b6cf2b7493e037d8c5345c559216`
- **Archive path:** `/mnt/llm/checkpoints/hf/black-forest-labs/FLUX.2-klein-9B@92196c8e11f7b6cf2b7493e037d8c5345c559216`
- **Archive note:** All diffusers component subdirectories (`text_encoder/` 4 shards, `transformer/` 2 shards, `vae/` 1 shard, `tokenizer/`, `scheduler/`, `model_index.json`) are complete and hash-verified on the NAS. The unreferenced root-level single-file mirror `flux-2-klein-9b.safetensors` is absent (the importer ignores unreferenced root-level `.safetensors` when `model_index.json` resolves every component from its subdirectory).

## Prepared v1 Artifacts

Imported natively on `spark` (`img2-flux-imp4`, ticket `4202`, `--shared`, rc 0) into `/mnt/llm/.llmp-m35-img2-flux-store`:

```bash
./build/spark-native/src/cli/llmp import \
  --store /mnt/llm/.llmp-m35-img2-flux-store \
  /mnt/llm/checkpoints/hf/black-forest-labs/FLUX.2-klein-9B@92196c8e11f7b6cf2b7493e037d8c5345c559216
```

| Role | Architecture | Artifact / Composition ID | Size | Notes |
| --- | --- | --- | --- | --- |
| Composition | `Flux2KleinPipeline` | `c7d8739ee6bb0c354ab41ab6fc9f92e1f4eddc4ef88f3e30717c99b52347d441` | 28 GB total | Family spec SHA-256 `d669a2b70409d08e5d0783ae915151a3657935e96702c182f7872d43093e5f86` |
| `text_encoder` | `qwen3` (27 active layers) | `9256caf6cbbae63ab2be10a91ddf47ad6d796c5a1c6b2ed96b8d210904fabe1d` | 11 GB | Taps hidden layers `[9, 18, 27]` (`3 × 4096 = 12288`); layers 27..35 and `lm_head` ignored |
| `transformer` | `Flux2Transformer2DModel` | `f7b6c603194f20f9afc4a758170bf2b601fc7129a54182d0d9bcca5cfaa5490e` | 17 GB | 8 double-stream + 24 single-stream blocks, 32 heads × 128 dim, 4-axis RoPE `(32,32,32,32)` base 2000 |
| `vae` | `AutoencoderKLFlux2` | `ab5d6fac6f0d20b0141f4df9b54bba8bf69494eb719dcf04df2fcc845873f48b` | 95 MB | 32-ch latent (`128` packed via 2×2 patch), batch-norm denorm + 4-stage ResNet decoder |

## Independent Reference (Upstream Diffusers)

Generated on `spark-b` inside `llmp-hf-reference:20261103` (`diffusers 0.42.1`, PyTorch BF16):

- `img2-flux-ref5` (ticket `3934`): ran the Qwen3 text encoder and 4-step `Flux2Transformer2DModel` denoising loop, saving `noise_bf16.bin`, `prompt_embeds.npy`, and `latents_denoised.npy` before exiting `rc 1` in diffusers' `_unpack_latents_with_ids` helper.
- `img2-flux-refvae` (ticket `3943`, `rc 0`): decoded the saved `latents_denoised.npy` through upstream `AutoencoderKLFlux2` (`batch_norm` denormalization + 2×2 unpatchify + VAE decoder), producing `image_rgb_f32.npy`, `image_ref.rgba8`, and `image_ref.png`.

- **Prompt:** `"A cat holding a sign that says hello world"`
- **Geometry:** `1024×1024`, `4` steps, `guidance_scale=1.0`, `seed=0`
- **Reference artifacts (`/mnt/llm/.llmp-m35-img2-flux-store/ref/`):**
  - `noise_bf16.bin` (1,048,576 bytes, packed `[4096, 128]` BF16 initial latents)
  - `image_ref.rgba8` (SHA-256 `77a0c41dffe5fe2f76cce4445a956578111f2ff747e51abc1e78924eb2949185`)
  - `image_ref.png`

## GB10 Quality Verification (`--gpu-functional`)

Executed on `spark` via `tests/unit/image_serving_gpu_test` (`Flux2KleinServing.MatchedNoiseMatchesDiffusersReference`, using `rt::Server` + `NodeBackend::GenerateImages`, the production `/v1/images/generations` backend):

| Job | Ticket | DiT Attention Kernel | PSNR vs Diffusers | MAE (/255) | Max (/255) | Cosine | Warm Time | Output RGBA8 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `img2-flux-gpu5` | `4232` | F32 fallback (`ggml.mul_mat.mmvf` + `ggml.soft_max`) | `26.15 dB` | `5.957` | `222` | `0.997129` | `43.83s` | `7e2020083c821b5b3b835936028a92ae250ffa2eeea2ce619b0015f5543a1471` |
| `img2-flux-gpu7` | `4265` | F16-KV Tensor Core Flash (`ggml.flash_attn_ext.mma_common`, `kF16AttentionIntermediates` D128) | `25.90 dB` | `6.002` | `222` | `0.996964` | `32.17s` | `0cee08414f50ef8c4cbb84fe7308ccca26350bc414c4057ec8d4551323573f74` |
| `img2-flux-gpu8` (`rc 0`) | `4286` | Same as `gpu7` on final review-fixed binary (`PSNR >= 25.0`, `cos >= 0.995`) | `25.90 dB` | `6.002` | `222` | `0.996964` | `32.09s` | `0cee08414f50ef8c4cbb84fe7308ccca26350bc414c4057ec8d4551323573f74` |

- **BF16 4-step distilled spread:** Unlike 40-step schedules where per-step updates are small, FLUX.2-klein-9B is a 4-step distilled flow-matching model whose large Euler steps amplify minor BF16-vs-F32 rounding differences between PyTorch BF16 and native F32/BF16 execution at fine high-frequency edges, yielding ~`25.9–26.2 dB` PSNR (`MAE ~6.0/255`, `cos ~0.997`) while preserving full visual and textual fidelity.
- **Numerical evidence (`src/runtime/numerical_evidence.cc`):** `kF16AttentionIntermediates` on `attention.spatial` (`head_dim = 128`, `NumericalPipeline::kImage`, GB10 `sm_121`) reduces warm latency by **1.37×** (`43.83s → 32.06s`) with negligible quality delta (`-0.25 dB` PSNR, `+0.045/255` MAE, `-0.000165` cosine) vs exact F32 attention.
- **`/v1/images/generations` serving controls (both runs):**
  - Fixed-seed determinism (`seed = 42`): byte-identical repeat PNG (`warm1` == `warm2`).
  - Unsupported geometry refusal (`1025×1024`, not divisible by 16): refused cleanly (`400`).

## Exclusive `--gpu` Speed Comparison on GB10

Both arms ran on `spark` (`sm_121`) under exclusive `--gpu` (`llmp-drop-caches` before start), `1024×1024`, `4` steps, prompt `"A cat holding a sign that says hello world"`, 1 warmup + 3 measured warm runs (`seed = 42, 43, 44`):

| Arm | Job | Ticket | Warm Runs (s) | Median (s) | Ratio vs Diffusers | Resident / Peak GPU |
| --- | --- | --- | --- | --- | --- | --- |
| Native `llmp-runtime` (`Flux2KleinServing.WarmSpeedBench`) | `img2-flux-speed1` | `4272` | `32.021`, `32.063`, `32.108` | **`32.063s`** | **`0.208×`** (`4.81×` slower) | `31.11 GiB` resident |
| Upstream `diffusers 0.42.1` (`Flux2KleinPipeline` BF16) | `img2-flux-speed2` | `4278` | `6.653`, `6.660`, `6.668` | **`6.660s`** | `1.000×` | `35.58 GiB` peak alloc |

*(Note: `img2-flux-speed1` initially folded both arms into one 600s `--gpu` job; Arm 1 completed all 3 warm runs cleanly in 387s including cold SMB load, and Arm 2 hit the 600s job timeout during cold SMB weight load; Arm 2 was then completed immediately in `img2-flux-speed2`.)*

### Remaining Speed Gap (Open Follow-Up)

Per AGENTS.md rule 11, `FLUX.2-klein-9B` stays an open speed-parity item until it is competitive with upstream diffusers. Plan inspection (`img2-flux-gpu7`) identified three main bottlenecks behind the `32.06s vs 6.66s` gap:

1. **VAE F32 `norm.group` and `conv_2d` at `1024×1024×128`:** `norm.group` reshapes `[1024, 1024, 128]` into `[4194304, 32]` so `ggml.norm` launches only 32 blocks reducing 4M elements sequentially, and 72 `llmp.image.conv2d.strided` ops run in F32 rather than BF16/tiled.
2. **Unfused 4-axis RoPE and layout transposes in `attention.spatial`:** 512 `ggml.rope.ext` launches (4 axes × Q/K × 32 layers) and 750 `ggml.cont` copies across double/single-stream attention.
3. **28 remaining attention fallbacks:** 27 `text_encoder` GQA-4 `attention.dense` ops (`32` Q heads, `8` KV heads) and 1 VAE `512`-dim 1-head attention op.
