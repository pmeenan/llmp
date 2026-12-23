<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream B, Chunk B4 — Muse Glimmer 1.5 30B Qualification & Roofline

Target host: `spark-b` (NVIDIA GB10, `sm_121`, 48 SMs, 128 GB unified memory);
unit builds and tests: `spark` (GB10) and `spark-b` (GB10). Base commit:
`3621ee39b`. Artifact store: `spark-b:~/llmp-b3-store` (12 imported artifacts
across BF16, QAD NVFP4, Packed INT4, and GGUF Q4_K, each with ViT-G/14 vision
tower and DFlash-2 drafter).

## 1. Hybrid 4-bit Global KV (`q4_1` & `nvfp4`) — Speed & Quality Gate

### 1.1 Native 4-bit Decode/Verify FlashAttention (`fattn_vec_quant.cu`)

Vectorized `uint32_t` loads (`LoadU32Safe`), exact IEEE FP16 magic `0x6400`
(`NibblesToHalf2` + `__hfma2`) for `Q4_1`, `kLog2e` pre-scaling with hardware
`exp2f` (`MUFU.EX2`), odd-stride transposed V SMEM (`smem_vt[D][kBc + 2]`),
`kMaxDecodeSplits = 256` (`8 * nsm = 384` CTAs on GB10 for `kv_heads=2`, while
`Q8_0`/`Q4_0` stay on `kBc = 64` / `2×` split cap `64`),
`QuantDecodeMmaKernel` `kBc = 32` for `Q4_1`/`NVFP4` (`17,920 B` declared
static SMEM at `D=128`, 4 CTAs/SM; warp merge reuses `smem.kv` in four 4-row
passes of `8,192 B`: `float merge[4][4][D]`), `QuantDecodeMmaQ40Kernel`
(original reused-`smem.kv` `kBc = 64` 2-pass-merge body preserved for `Q4_0`),
register-only `QuantDecode4BitVecD128Kernel` (`rows == 1, gqa == 1`, FP32 Q\*K
dot product & accumulation to prevent FP16 overflow on finite high-dynamic-range
inputs), `__align__(4) smem_k` in both `QuantPrefillMmaKernel` and
`QuantVerifyGqaKernel`, and `QuantVerifyGqaKernel` (`kWarps=8, kBc=16`,
`8.75 KiB` declared K+V tile + `32 KiB` per-thread `uint4 smem_q` = `40.75 KiB`
declared, `42,752 B` ptxas, `REG:124, STACK:0` — **tested and benchmarked
directly, not currently wired from `src/components/attention.cc`**).

#### Short/Medium Crossover Sweep (`prem4-b4-rev-meas`, `spark-b`, `--gpu`, `D=128`)

All times are exclusive median kernel latencies (µs). `dec_f16_*` measures the
4-bit KV decode-to-F16 conversion **plus** F16 attention; `real f16_*` measures
an actual resident F16 KV cache:

| `gqa`, `rows`, `cells` | `q4_1 native_4b` | `q4_1 dec_f16` | `nvfp4 native_4b` | `nvfp4 dec_f16` | `real f16` (`vec`/`mma`) | Winner (4-bit path) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `(1, 1, 256)` | `14.82` | `11.65` (`vec`) | `12.77` | `12.64` (`vec`) | `7.65` (`vec`) | `dec_f16` |
| `(1, 1, 512)` | `14.66` | `13.34` (`vec`) | `12.64` | `12.70` (`vec`) | `7.71` (`vec`) | `dec_f16` (`q4_1`) / tie |
| `(1, 1, 1024)` | `14.69` | `11.62` (`vec`) | `12.77` | `12.58` (`vec`) | `7.52` (`vec`) | `dec_f16` |
| `(1, 1, 1280)` | `14.66` | `12.74` (`vec`) | `12.61` | `12.67` (`vec`) | `8.70` (`vec`) | `dec_f16` (`q4_1`) / tie |
| `(1, 1, 2048)` | `14.66` | `13.22` (`vec`) | `15.52` | `12.93` (`vec`) | `7.68` (`vec`) | `dec_f16` |
| `(1, 1, 4096)` | `16.70` | `13.76` (`vec`) | `16.77` | `15.84` (`vec`) | `10.18` (`vec`) | `dec_f16` |
| `(1, 1, 5120)` (`rev3`) | `18.91` | `15.81` (`vec`) | `16.96` | `16.93` (`vec`) | `9.86` (`vec`) | `dec_f16` |
| `(1, 1, 6144)` (`rev3`) | **`18.91`** | `28.00` (`vec`) | **`18.43`** | `19.87` (`vec`) | `11.90` (`vec`) | **`native_4b` (`1.08–1.48×`)** |
| `(1, 1, 8192)` | **`23.78`** | `26.78` (`vec`) | **`20.64`** | `26.14` (`vec`) | `13.70` (`vec`) | **`native_4b` (`1.13–1.27×`)** |
| `(16, 1, 256)` | `16.93` | `14.46` (`mma`) | `17.63` | `13.92` (`mma`) | `9.70` (`mma`) | `dec_f16` |
| `(16, 1, 512)` | `16.86` | `13.73` (`mma`) | `16.80` | `13.70` (`mma`) | `9.70` (`mma`) | `dec_f16` |
| `(16, 1, 1024)` | `16.70` | `13.76` (`mma`) | `16.67` | `14.78` (`mma`) | `11.68` (`mma`) | `dec_f16` |
| `(16, 1, 1280)` | `16.90` | `15.74` (`mma`) | `16.77` | `14.72` (`mma`) | `10.78` (`mma`) | `dec_f16` |
| `(16, 1, 2048)` | `16.70` | `15.78` (`mma`) | `16.70` | `15.78` (`mma`) | `11.74` (`mma`) | `dec_f16` |
| `(16, 1, 4096)` | `20.83` | `17.92` (`mma`) | `20.83` | `19.74` (`mma`) | `15.14` (`mma`) | `dec_f16` |
| `(16, 1, 5120)` (`rev3`) | `23.04` | `21.79` (`mma`) | `23.07` | `22.02` (`mma`) | `15.87` (`mma`) | `dec_f16` |
| `(16, 1, 6144)` (`rev3`) | **`23.07`** | `24.10` (`mma`) | **`25.79`** | `26.05` (`mma`) | `15.87` (`mma`) | **`native_4b` (`1.01–1.04×`)** |
| `(16, 1, 8192)` | **`29.76`** | `33.86` (`mma`) | **`27.10`** | `33.02` (`mma`) | `19.71` (`mma`) | **`native_4b` (`1.14–1.22×`)** |
| `(16, 16, 256)` | `29.06` | `21.82` (`mma`) | `29.12` | `20.77` (`mma`) | `17.76` (`mma`) | `dec_f16` |
| `(16, 16, 1024)` | `31.07` | `26.02` (`mma`) | `31.20` | `27.90` (`mma`) | `21.98` (`mma`) | `dec_f16` |
| `(16, 16, 4096)` | `74.18` | `36.29` (`mma`) | `74.40` | `38.30` (`mma`) | `32.16` (`mma`) | `dec_f16` |
| `(16, 16, 8192)` | `96.83` | `73.02` (`mma`) | `94.62` | `73.89` (`mma`) | `46.37` (`mma`) | `dec_f16` |

#### Long-Context Bandwidth Regime (`prem4-b4-rev3-gpu` for FP32 `gqa=1`; `prem4-b4-kv-opt5-run` for `gqa=16`, `D=128`)

| `gqa`, `rows`, `cells` | `q4_1 native_4b` | `nvfp4 native_4b` | `dec_f16` | `real f16` (`vec`/`mma`) | vs `dec_f16` | vs `real f16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(1, 1, 32768)` (`rev3`, FP32 dot) | `51.68 µs` (`202.9 GB/s`) | `47.55 µs` (`198.5 GB/s`) | `276.83` / `257.57 µs` (`vec`) | `117.18 µs` (`vec`) | `5.36–5.42×` | **`2.27–2.46×`** |
| `(1, 1, 1048576)` (`rev3`, FP32 dot) | `2,476.61 µs` (`135.5 GB/s`) | `2,013.60 µs` (`150.0 GB/s`) | — | `4,646.14 µs` (`vec`) | — | **`1.88–2.31×`** |
| `(16, 1, 1048576)` (`opt5`) | `2,298.27 µs` (`146.0 GB/s`) | `2,217.06 µs` (`136.2 GB/s`) | — | `5,225.60 µs` (`mma`) / `8,990.27 µs` (`vec`) | — | `2.27–2.36×` (`mma`) / `3.91–4.05×` (`vec`) |
| `(16, 16, 32768)` (`opt5`, unwired) | `294.27 µs` | `282.14 µs` | `314.62–316.64 µs` (`mma`) | — | `1.07–1.12×` | — |
| `(16, 16, 131072)` (`opt5`, unwired) | `1,132.96 µs` | `1,095.68 µs` | `1,385.22–1,385.76 µs` (`mma`) | **`603.46 µs`** (`mma`) | `1.22–1.26×` | **`0.53–0.55×`** (`real f16_mma` faster) |

Note on `(1, 1, 1048576)`: switching `QuantDecode4BitVecD128Kernel` to FP32 dot
products (`prem4-b4-rev3-gpu`) moved `q4_1` from `2,285.12` to `2,476.61 µs`
(`+8.4%`) and `nvfp4` from `2,771.26` to `2,013.60 µs` (`-27.3%`).

Crossover enforced in `src/components/attention.cc`: `read <= 5120` routes
`kQ4_1`/`kNvfp4` through `decode_f16 = true`; `read > 5120` uses native 4-bit
FlashAttention for single-row decode and row-invariant verify. Note that
`QuantVerifyGqaKernel` is **tested and benchmarked directly but is not
currently wired from `src/components/attention.cc`**: default multi-row verify
(including DFlash-2) and multi-row prefill (`seg.rows > 1 && !row_by_row`) use
`decode_f16 = true` (and `gqa=1, rows=16` is slower natively than `dec_f16`).
At `(16, 16, 131072)`, the directly benchmarked `native_4b` verify kernel
beats `dec_f16_mma` (`1.22–1.26×`, and `18.7–19.3×` vs the `21.2 ms` baseline)
while an actual resident `f16` KV cache using `f16_mma` (`603.46 µs`,
`222.4 GB/s`) is faster than both 4-bit paths.

#### `Q8_0` / `Q4_0` Before vs After `QuantDecodeMmaKernel` Rewrite (`prem4-b4-rev3-gpu`, `spark-b`, `--gpu`, `rows=1`)

Comparing `HEAD` (`3621ee39b`, reused `smem.kv`, 2-pass merge) vs the rewritten
transposed-V 4-pass-merge body (both `kBc = 64`):

| Type | `gqa` | `cells` | `old` (`µs`) | `new` (`µs`) | Ratio (`old / new`) | Disposition |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `q8_0` | 4 | 1024 | `14.94` | `14.98` | `0.997×` | kept `new` (tie) |
| `q8_0` | 8 | 1024 | `14.88` | `14.94` | `0.996×` | kept `new` (tie) |
| `q8_0` | 16 | 1024 | `16.19` | `16.93` | `0.956×` | kept `new` |
| `q8_0` | 4 | 8192 | `25.06` | `25.12` | `0.998×` | kept `new` (tie) |
| `q8_0` | 8 | 8192 | `25.12` | `25.12` | `1.000×` | kept `new` (tie) |
| `q8_0` | 16 | 8192 | `27.07` | `27.14` | `0.997×` | kept `new` (tie) |
| `q8_0` | 4 | 32768 | `62.78` | `64.00` | `0.981×` | kept `new` |
| `q8_0` | 8 | 32768 | `62.75` | `64.06` | `0.980×` | kept `new` |
| `q8_0` | 16 | 32768 | `115.62` | **`66.08`** | **`1.750×`** | **kept `new` (`+75%`)** |
| `q4_0` | 4 | 1024 | `14.75` | `14.91` | `0.989×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 8 | 1024 | `14.78` | `14.91` | `0.991×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 16 | 1024 | `15.58` | `16.93` | `0.920×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 4 | 8192 | `23.74` | `25.12` | `0.945×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 8 | 8192 | `23.78` | `25.09` | `0.948×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 16 | 8192 | `25.18` | `27.30` | `0.922×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 4 | 32768 | `58.62` | `64.00` | `0.916×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 8 | 32768 | `58.62` | `64.03` | `0.916×` | restored `QuantDecodeMmaQ40Kernel` |
| `q4_0` | 16 | 32768 | `59.94` | `65.98` | `0.908×` | restored `QuantDecodeMmaQ40Kernel` |

`Q4_0` regressed by `5.2–9.2%` across `8K/32K` (and `8.0%` at `1K gqa=16`), so
its original reused-`smem.kv` 2-pass-merge body was restored as
`QuantDecodeMmaQ40Kernel`. `Q8_0` stays on the rewritten body for the `1.750×`
win at `32K gqa=16`.

`kv_quant_gpu_test` (`prem4-b4-rev3-gpu`, `spark-b`, `--gpu`): `3/3` passed —
`AttentionMatchesTheReferenceExecutorAtDecodeAndPrefillShapes` (`2308 ms`, all
54 `Q8_0`/`Q4_0` subcases), `HybridGlobalQ4_1AndNvfp4StoreAndDecodeRoundTrip`
(`12 ms`), and `HybridGlobalQ4_1AndNvfp4NativeFlashAttnMatchesReference` (`100 ms`,
including the finite high-dynamic-range `q=±2200, k=240` regression where
quantized/decoded `K == 240.0f` is verified directly via `KvDecodeF16` and
`q_scaled * k ≈ ±67,320 > FP16 max 65,504` for both `Q4_1` and `NVFP4`).

### 1.2 End-to-End Scoring & Needle Recall (`muse15-nvfp4`, `spark-b`)

Scoring (`prem4-b4-kv-32k` `rc 0`, `prem4-b4-kv-128k` scoring arms completed
before 900 s timeout during final `nvfp4` needle; prefill scoring validates
the 4-bit storage format via `dec_f16`, not native 4-bit verify). **Disclosure:** the 32K and
128K scoring corpora were constructed by tiling the `9,215` unique `depth`
targets (approx. `3.5×` at 32K and `14.2×` at 128K), so repeated chunks lower
absolute NLL/PPL (unique-token `depth` NLL is `2.14691`, PPL `8.5584`, see
Section 3). Wall-clock scoring speedups from those functional jobs are omitted
because the `f16` scoring arms overlapped concurrent `prem4-d3-*` GPU jobs and
prefill scoring routes through `dec_f16` anyway:

| Context | KV | Tokens (tiled from `9,215` unique) | NLL | PPL | ΔNLL vs `f16` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 32K (`32768`) | `f16` | 32,703 | `0.617074` | `1.8535` | — | tiled corpus |
| 32K (`32768`) | `q4_1` | 32,703 | `0.618065` | `1.8553` | `+0.000991` (`+0.097%` PPL, max `|Δlp|` `10.49`) | tiled corpus |
| 32K (`32768`) | `nvfp4` | 32,703 | `0.617856` | `1.8549` | `+0.000782` (`+0.076%` PPL, max `|Δlp|` `4.50`) | tiled corpus |
| 128K (`131072`) | `f16` | 131,007 | `0.15631` | `1.1692` | — | tiled corpus |
| 128K (`131072`) | `q4_1` | 131,007 | `0.15671` | `1.1697` | `+0.00040` (`+0.04%` PPL) | tiled corpus |
| 128K (`131072`) | `nvfp4` | 131,007 | `0.15640` | `1.1693` | `+0.00009` (`+0.01%` PPL) | tiled corpus |

Needle recall (`prem4-b4-kv-needles`, `rc 0`, benign catalog-identifier
wording). **Earlier run disclosures:** (1) an initial 32K run with
`max_tokens=48` produced empty replies after reasoning tokens; (2) an initial
128K run phrased around a `"secret passcode"` triggered safety refusals on
`d10`/`d50`. On the final benign prompt with adequate token budget:

- **32K (`26,575` tok):** `f16` **`3/3`**, `q4_1` **`3/3`**, `nvfp4` **`3/3`** (`13.89–22.11 s`)
- **128K (`108,068` tok):** `f16` **`3/3`** (`59.76–111.34 s`), `q4_1` **`3/3`** (`60.31–65.75 s`), `nvfp4` **`3/3`** (`59.27–65.41 s`)
- **`ctx=1M` (`1,048,576`, `212,445`-tok `d50` needle):** `q4_1` **`1/1`** (`151.75 s`), `nvfp4` **`1/1`** (`149.46 s`)

Total: **20/20 (100%)** exact needle recall.

## 2. Vision Tower Parity & `window.spatial` TF32 FlashAttention

- Added a dedicated `kEncoderWindowScope` (`{Scope{"window.spatial"}}`)
  evidence record (`kMuse15WindowTf32Report` / `kMuse15WindowTf32Digest`) in
  `src/runtime/numerical_evidence.cc` while leaving `kEncoderAttentionScope`
  at `{Scope{"attention.spatial"}}`, so all 37 Muse 1.5 windowed-attention
  layers run on `llmp.flash_attn.tf32` (`GgmlExtOpsTest.Tf32FlashAttentionMatchesReference`
  `NMSE 1.48e-7` at `D=96`, `VisionBlocks.*Window*:*Position*:*Rope*` `12/12`
  passed on `spark`).
- Pinned `swap_hw = true` and `order = "unfold"` in
  `tests/unit/vision_mapping_test.cc` (`4/4` `VisionMapping.*Muse15*:*Llama4*`
  passed on `spark-b`, `4077 ms`).
- Root-caused the earlier `0.850` parity gap in the B4 reference harness:
  `b4_*_560x840_in.f32` had stored `[-1, 1]` pre-normalized pixels instead of
  `[0, 1]`, causing `image.input` to normalize twice (`[-3, 1]`). Regenerated
  clean `[0, 1]` inputs (`b4_*_560x840_in01.f32`) and HF references
  (`prem4-b4-rev-visref`, `rc 0`, `44.7 s`). Exact HF self-check (`HF BF16 vs
  HF FP32`): `photo` `mean_cos=0.988247` (`min=0.596155`), `doc` `0.979944`
  (`min=0.474023`), `check` `0.965266` (`min=0.340470`).

### 2.1 Corrected `[0, 1]` TF32 `window.spatial` A/B (`prem4-b4-rev-meas`, BF16 vs HF FP32)

| Image | `nowin` ms (`gtest_rc`) | `nowin mean_cos` (`min`, `rel_rms`) | `win` ms (`gtest_rc`) | `win mean_cos` (`min`, `rel_rms`) | Speedup (`win` vs `nowin`) | Δ`mean_cos` |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| `photo` | `4386` (`rc=0`) | `0.997411` (`0.799223`, `0.071965`) | `3955` (`rc=0`) | `0.997020` (`0.788154`, `0.077200`) | **`1.109×` (`-9.8%`)** | `-0.000391` |
| `doc` | `4147` (`rc=0`) | `0.995895` (`0.551291`, `0.090608`) | `3771` (`rc=1`, FAIL) | `0.990252` (`0.510638`, `0.139627`) | **`1.100×` (`-9.1%`)** | `-0.005643` |
| `check` | `4207` (`rc=1`, FAIL) | `0.993620` (`0.675545`, `0.112964`) | `3763` (`rc=0`) | `0.995397` (`0.675077`, `0.095955`) | **`1.118×` (`-10.6%`)** | `+0.001777` |

`window.spatial` TF32 speeds up end-to-end vision execution (including model
load) by `9.1–10.6%` (`~380–440 ms` per image). On `doc`, `win` drops from
`0.995895` to `0.990252` (failing the strict `0.995` gtest assertion, `rc=1`)
while remaining `+0.0103` closer to HF FP32 than HF's own BF16 (`0.979944`);
meanwhile `check` moves in the opposite direction (`0.993620` `rc=1` →
`0.995397` `rc=0`).

### 2.2 All 4 Vision Towers × 3 Images × 2 HF Refs (`win` enabled, `prem4-b4-rev-meas`)

**Honest gtest outcome (`0.995` mean cosine threshold):** **`2/24` passed**
(`BF16/photo/f32`, `BF16/check/f32`) and **`22/24` returned `gtest_rc=1`**.
The shell wrapper exited `0` after printing each cell's exact `gtest_rc`:

| Image | Ref | `BF16` `mean_cos` (`rc`) | `NVFP4` `mean_cos` (`rc`) | `INT4` `mean_cos` (`rc`) | `GGUF` `mean_cos` (`rc`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `photo` | `HF FP32` | **`0.997020`** (`0`) | `0.973502` (`1`) | `0.975376` (`1`) | `0.970817` (`1`) |
| `photo` | `HF BF16` | `0.984817` (`1`) | `0.964988` (`1`) | `0.968502` (`1`) | `0.963922` (`1`) |
| `doc` | `HF FP32` | `0.990252` (`1`) | `0.974539` (`1`) | `0.979279` (`1`) | `0.967750` (`1`) |
| `doc` | `HF BF16` | `0.981838` (`1`) | `0.961947` (`1`) | `0.966381` (`1`) | `0.963333` (`1`) |
| `check` | `HF FP32` | **`0.995397`** (`0`) | `0.965398` (`1`) | `0.956345` (`1`) | `0.947060` (`1`) |
| `check` | `HF BF16` | `0.963974` (`1`) | `0.950025` (`1`) | `0.952624` (`1`) | `0.944726` (`1`) |

`min_cos` / `rel_rms` against `HF FP32` (`win`):
- `BF16`: `photo 0.788154 / 0.077200`, `doc 0.510638 / 0.139627`, `check 0.675077 / 0.095955`
- `NVFP4`: `photo 0.563560 / 0.230205`, `doc 0.454255 / 0.225648`, `check 0.528268 / 0.263068`
- `INT4`: `photo 0.363882 / 0.221920`, `doc 0.513347 / 0.203580`, `check 0.413399 / 0.295496`
- `GGUF`: `photo 0.385784 / 0.241592`, `doc 0.443233 / 0.253971`, `check 0.431069 / 0.325404`

`llmp BF16` matches HF FP32 more closely than HF's own BF16 on all three images
(`0.9970 vs 0.9882`, `0.9903 vs 0.9799`, `0.9954 vs 0.9653`).

## 3. Text Quality Diagnostics vs HF BF16 & ATEM 1.5 Tool-Call Smoke

**Note:** These are **raw diagnostic comparisons** against HF BF16 (formal
D-151 qualification requires reference-spread intervals/bounds not yet
recorded here).

Reference: `MuseGlimmerForConditionalGeneration` BF16 in `transformers 5.27.0`
(`prem4-b4-hf-truth2`, `rc 0`): `short` (`1,023` targets) `mean_nll = 1.95938`,
`ppl = 7.0949`; `depth` (`9,215` targets) `mean_nll = 2.14691`, `ppl = 8.5584`.

`kv=f16` (`prem4-b4-qgate-q2` & `prem4-b4-bf16-qg-smk2`, `rc 0`):

| Model | Short PPL (Δ%) | Short ΔNLL | Short top1 | Flips (`m>0.2`) | Depth PPL (Δ%) | Depth ΔNLL | Depth top1 | Flips (`m>0.2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `muse15-bf16` | `7.1048 (+0.14%)` | `+0.00140` | `0.9756` | `0/922` | `8.5519 (-0.07%)` | `-0.00075` | `0.9755` | `0/8202` |
| `muse15-nvfp4` | `7.4406 (+4.87%)` | `+0.04758` | `0.9198` | `38/922` | `8.8197 (+3.05%)` | `+0.03008` | `0.9117` | `373/8202` |
| `muse15-int4` | `7.3207 (+3.18%)` | `+0.03133` | `0.9101` | `44/922` | `8.9095 (+4.10%)` | `+0.04021` | `0.9087` | `387/8202` |
| `muse15-gguf` | `7.3316 (+3.34%)` | `+0.03282` | `0.9101` | `43/922` | `8.8998 (+3.99%)` | `+0.03912` | `0.9081` | `393/8202` |

All four models (`muse15-bf16`, `muse15-nvfp4`, `muse15-int4`, `muse15-gguf`,
each with DFlash-2 drafter) passed `basic`, `reasoning_low`, `tool_single`, and
`tool_parallel` ATEM 1.5 JSON tool calls with `max_primitive_fallbacks: 0`
(`prem4-b4-smoke-q` and `prem4-b4-bf16-qg-smk2`, `rc 0`).

Exclusive single-request smoke wall times (`prem4-b4-abba1` step 1, `spark-b`):
- `muse15-gguf`: `reasoning_low` `146 tok / 2.39 s` (`61.1 tok/s`), `tool_parallel` `198 tok / 3.48 s` (`56.9 tok/s`)
- `muse15-nvfp4`: `reasoning_low` `165 tok / 2.98 s` (`55.4 tok/s`), `tool_parallel` `264 tok / 6.94 s` (`38.0 tok/s`)
- `muse15-int4` (baseline `llmp-runtime_b4`): `reasoning_low` `146 tok / 9.59 s` (`15.2 tok/s`), `tool_parallel` `198 tok / 13.57 s` (`14.6 tok/s`)

### 3.1 Reverted `FracQ4G256W4A8TileKernel` Experiment

An experimental scalar-load multi-row W4A8 kernel (`FracQ4G256W4A8TileKernel`,
`kTileM = 1, 2, 4`) passed `DecodeGpu.FractionalQ4G256W4A8AndDequantRowsMatchReference`
(`377 ms`, `spark`), but exclusive measurement on `spark-b` (`prem4-b4-abba1`
step 1) was slower than the existing fallback (`reasoning_low`: `137 tok / 12.34 s`
= `11.1 tok/s` vs `15.2 tok/s`; `tool_parallel`: `198 tok / 21.57 s` =
`9.2 tok/s` vs `14.6 tok/s`). It was reverted cleanly. Follow-up: vectorized
`uint4` / tensor-core W4A8 multi-row kernel for `muse15-int4`.

## 4. D-142 ABBA Qualification (`--equiv-bound 0.01`, `n=3`)

### 4.1 `muse15-gguf-dflash2` vs `llmp-llamacpp-reference:20261207` (`prem4-b4-abba-gguf`, `rc 0`, C1 only)

`python3 tools/parity_gate.py --equiv-bound 0.01 b4_d142_gguf.json`:
**`QUALIFIED` — C1 only (6/6 faster; C2/C4 not yet measured)**:

| Cell | Phase | Metric | N | Ratio | 95% CI | Spread | Status |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| `c1_1k_prefill` | prefill | throughput | 3 | **`2.1702×`** | `[2.1422, 2.1986]` | `0.0219` | faster |
| `c1_1k_decode` | decode | throughput | 3 | **`1.2393×`** | `[1.2118, 1.2674]` | `0.0218` | faster |
| `c1_1k_wall` | wall | latency | 3 | **`1.6528×`** | `[1.6244, 1.6816]` | `0.0222` | faster |
| `c1_8k_prefill` | prefill | throughput | 3 | **`1.1726×`** | `[1.1457, 1.2001]` | `0.0201` | faster |
| `c1_8k_decode` | decode | throughput | 3 | **`1.1718×`** | `[1.1169, 1.2293]` | `0.0402` | faster |
| `c1_8k_wall` | wall | latency | 3 | **`1.1718×`** | `[1.1408, 1.2037]` | `0.0251` | faster |

### 4.2 Reference Limitations & Open Items (D-128)

- **`muse15-nvfp4` vs `llmp-vllm-reference:20261207` (`vllm 0.35.0rc1.dev376`):**
  `prem4-b4-vllm-probe` crashed loading shard 0/5 at
  `vocab_parallel_embedding.py:542`
  (`RuntimeError: The size of tensor a (6656) must match the size of tensor b (3328)`
  — packed FP4 `embed_tokens`/`lm_head` unsupported).
- **`muse15-bf16` + DFlash-2 vs `llmp-vllm-reference:20261207`:**
  `prem4-b4-abba-bf16` crashed during startup/warmup with
  `CUBLAS_STATUS_INTERNAL_ERROR` and `device-side assert triggered`.
- **`llmp-sglang-reference:20261207` (`sglang 0.0.0.dev1+g11249fb58`)** registers
  both `MuseGlimmerForConditionalGeneration` and `DFlash2DraftModel` and is the
  viable reference for a follow-up BF16/NVFP4/INT4 ABBA run.
- **No `PerformanceStatus::kQualified` entry added to `src/runtime/approvals.cc`
  yet (D-128):** C2/C4 batching cells remain unmeasured, and `muse15-int4`
  still needs a vectorized W4A8 multi-row kernel to close the `4×` gap against
  `muse15-gguf`.
