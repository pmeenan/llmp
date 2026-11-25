<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2: FLUX.2-klein-9B BF16 Qualification (D-142)

**Date:** 2026-11-25  
**Milestone:** M3.5 (`IMG2` / Track 2 Perf Audit)  
**Host:** `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121`, 128 GB unified memory)  
**Baseline:** `img2-flux-speed1` (`32.063s`, `0.208×` ref, [IMG2-Flux report](../m35-img2-flux/README.md)); `main` `9386d951` `opt5` (`6.271s`, `0.9817×` ref, [Track 2 speed report](track2-flux-speed.md)).  
**Artifacts:** v1 composition `c7d8739ee6bb0c354ab41ab6fc9f92e1f4eddc4ef88f3e30717c99b52347d441` in `/mnt/llm/.llmp-m35-img2-flux-store`.  
**Reference:** `llmp-hf-reference:20261103` (`diffusers 0.42.1`, PyTorch BF16, `flux2_speed_diffusers.py`).

## Summary

Closing the remaining `~115 ms` gap from `opt5` (`6.271s`, `0.9817×` diffusers) with three strictly generic, shared-path optimizations (D-107, zero per-model branches), warm `1024×1024` 4-step `/v1/images/generations` latency on GB10 dropped to **`6.039s`** (median across 3 ABBA blocks; `6.007s` in Q-gate) — a **5.31× speedup** over the `IMG2-Flux` bring-up baseline (`32.063s`), **2.09×** over pre-Track-2 `main` (`12.635s`), and **`-232 ms/gen`** over `opt5` (`6.271s`).

In a single exclusive `--gpu` `n=3` interleaved ABBA (`flux2-opt9-abba`, ticket `4572`, `A1, B1, B2, A2, A3, B3`, `llmp-drop-caches` before every arm), `FLUX.2-klein-9B` BF16 **QUALIFIED** under D-142:

- **D-142 Performance Gate (`tools/parity_gate.py`):** **`QUALIFIED`** (`faster`) — **`1.0271×`** **`[1.0117, 1.0427]`** (spread `0.0114`) against `diffusers 0.42.1` BF16 (`6.178–6.246s`), with `4.46 GiB` lower memory (`31.12 GiB` resident vs `35.58 GiB` peak alloc).
- **Q-gate (`flux2-opt9-qgate`, ticket `4571`, `--gpu-functional --mem 48G`):** **PASS** — **`26.21 dB` PSNR**, **`5.894/255` MAE**, **`219/255` max**, **`0.997172` cosine** vs upstream `diffusers 0.42.1` reference (byte-identical SHA `856afa46c9a5e979951d9b5145b164de24f946c721af7551b60181ba7637b318` to `opt5`), byte-identical repeat PNG on `seed = 42` (`warm1 = 6.035s`, `warm2 = 6.036s`), and clean HTTP `400` refusal on `1025×1024`.

*(Note: `FLUX.2-klein-9B` is not yet added to `kImageApprovals` in `src/runtime/approvals.cc` because its experimental v1 composition currently lives in `/mnt/llm/.llmp-m35-img2-flux-store` rather than the default approved `selfart-v1-artifacts` store checked by `ApprovalsModels`.)*

---

## Shared-Path Optimizations Landed (D-107)

All changes live in shared IR, component, lowering, and CUDA kernel code with zero model-name branches:

1. **Zero-copy channel-concat peeling in `AttentionEmit` (`src/ir/builder.h`, `src/components/spatial_blocks.cc`):**
   - Added non-dangling value-copy `Builder::producer_node(TensorId)` in `src/ir/builder.h`.
   - Added `peel_channel` / `slice_view` in `AttentionEmit`: when `f.input` is a contiguous `[W, H, C, 1]` tensor built by `Op::kConcat` along channel dimension `2` (`Q`, `K`, `V` concatenated into `qk` then `qkv`), `AttentionEmit` descends directly to the source tensor whenever `[ch_start, ch_start + ch_len)` lies wholly within one branch.
   - The planner's dead-node elimination drops the redundant `qk` and `qkv` `ConcatDim1Vec4Kernel` copies across all double-stream, single-stream, and VAE attention blocks (`~179 ms/gen` in `opt7` `nsys`), saving **`~180–200 ms/gen`** with bit-for-bit identical output.
2. **Fused leading 2D transpose + multi-axis RoPE + `float2`/`half2` vectorization (`src/kernels/ggml/{llmp_ops.h,validate_ext.cc,recipe_entries.inc,lower.cc,llmp_fused.cu}`):**
   - Extended `llmp.rope_2d` (`RopeNdPairs`/`CheckRopeNd`/`RunRopeNd`) to fuse a leading `[N, D, H] -> [D, H, N]` 2D transpose (`GGML_OP_CONT`) via `RopeNdTransposeInKernel<kTransposeOut, kOutF16>` (32×32 shared-memory transpose tile, `cos`/`sin` precomputed once per tile across all heads, coalesced loads along `N`, coalesced `float2`/`half2` stores along `D`), eliminating 120 standalone `Transpose2dKernel` launches per 2 generations.
   - Vectorized normal-mode `RopeNdKernel` loads/stores with `float2`/`half2`.
3. **Optimized `Conv3x3ImplicitF32Kernel` (`src/kernels/ggml/conv2d_tiled.cu`, `tools/llmp_boundaries.py`):**
   - Switched output-channel tile from `kBn = 144` (`kWarpN = 72`) to `kBn = 128` (`kWarpN = 64`), eliminating 11.1% wasted Tensor Core compute on 128/256/512-channel convs, dropping the `LdMatrixX2` tail, and reducing accumulator registers from 72 to 64 floats per thread.
   - Precomputed the 9 exact loop-invariant weight load descriptors outside the `chunks` loop (removing integer div/mod by 9 from the hot loop).
   - Replaced software `F2B` in `store_patch` with hardware `__floats2bfloat162_rn` and hoisted bias reads out of the `m` epilogue loop.

---

## Exclusive `--gpu` Interleaved ABBA (`n=3`, `flux2-opt9-abba`, Ticket `4572`)

- **Host:** `spark` (`spark-c4e2`, GB10 `sm_121`)
- **Schedule:** `A1, B1, B2, A2, A3, B3` folded into one exclusive `--gpu` job (`--timeout 2400`, `rc 0`). `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm; fresh `LLMP_TEST_SCRATCH` per native arm.
- **Workload:** `1024×1024`, `4` steps, prompt `"A cat holding a sign that says hello world"`, 1 warmup + 3 timed warm runs (`seed = 42, 43, 44`) per arm.

| Block | Arm A: `llmp` `opt9` runs (s) | `llmp` median (s) | Arm B: `diffusers 0.42.1` runs (s) | `diffusers` median (s) | Ratio (`ref/llmp`) | Delta (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `6.037`, `6.040`, `6.036` | `6.037` | `6.183`, `6.184`, `6.183` | `6.183` | `1.0242×` | `-146` |
| 2 | `6.056`, `6.039`, `6.039` | `6.039` | `6.244`, `6.254`, `6.246` | `6.246` | `1.0343×` | `-207` |
| 3 | `6.033`, `6.040`, `6.040` | `6.040` | `6.181`, `6.178`, `6.177` | `6.178` | `1.0228×` | `-138` |

### `tools/parity_gate.py` Output

```text
D-142 Parity Gate: QUALIFIED (FLUX.2-klein-9B BF16)

Cell                     Phase    Metric       N    Ratio 95% CI                Spread Status      Reference
------------------------------------------------------------------------------------------------------------
gen_1024x1024_4step_s    wall     latency      3  1.0271x [1.0117, 1.0427]      0.0114 faster      diffusers 0.42.1 BF16
```

Resident / peak memory: `llmp` **`31.12 GiB` resident** vs `diffusers` **`35.58 GiB` peak alloc** (`4.46 GiB` lower).

---

## Verification

- **Workstation (x86-64 + RTX 3080 Ti `sm_86`, under `hostlock shared`):**
  - `python3 tools/llmp_boundaries.py`: `967 files, 0 problem(s)`
  - `python3 tools/llmp_headers.py`: `0 problem(s)`
  - `clang-format --dry-run --Werror`: clean on all modified C++/CUDA files
  - `planner_test`: `174/174` PASSED
  - `image_ops_gpu_test`: `15/15` PASSED
  - `ggml_ext_ops_test --gtest_filter="*Rope*"`: `4/4` PASSED (including new `RopeNdTransposeInMatchesFp64`, `NMSE 4.61e-14` vs FP64)
  - `ggml_lower_qwen38_test`: `50/50` PASSED
- **Spark (`spark-c4e2`, GB10 `sm_121`):**
  - `flux2-opt9-qgate` (`--gpu-functional --mem 48G`, ticket `4571`): `Flux2KleinServing.MatchedNoiseMatchesDiffusersReference` PASSED (`26.21 dB` PSNR, `0.997172` cos, `6.007s` / `6.035s` / `6.036s`, byte-identical repeat PNG on `seed = 42`, `1025×1024` refused `400`).
  - `flux2-opt9-abba` (`--gpu`, ticket `4572`): `n=3` interleaved ABBA PASSED (`1.0271×` `[1.0117, 1.0427]`, `QUALIFIED`).
