<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Pre-M4 Stream A4: Nemotron-3-Nano D-142 Qualification & NVFP4 Root-Cause Fixes

## Summary (D-142 `--unique-prompts`, D-128 Honest Status)

Under the final `--unique-prompts` interleaved ABBA (`a4-abba-b8`, `n=5` swap, `--equiv-bound 0.01`, `REG:73 STACK:0`, `win8_p2`, `need_history_plain_baseline`, `Nvfp4GemmMinRows = 5U`, vs `vLLM 0.35.0rc1`):

- **`nemotron-labs-cascade-3-30b-a3b`** (`882f1e1e…`, BF16, A3 `prem4-a3-abba-final`, `n=3` swap): **`PerformanceStatus::kQualified`** (`8/8 faster`, `greedy_ok=true`, `cache_n_violations=0`).
- **`nvidia-nemotron-3-nano-30b-a3b-bf16`** (`e7c1a3f1…`, `a4-abba-b8`, `unique_prompts=true`, `n=5` swap): **`PerformanceStatus::kQualified`** (`4 faster + 1 parity` required cells, `c4_decode 1.0317× [1.0070, 1.0570]`, `greedy_ok=true`, `cache_n_violations=0`).
- **`nvidia-nemotron-3-nano-30b-a3b-fp8`** (`1df1fe70…`, `a4-abba-b8`, `unique_prompts=true`, `n=5` swap): **`PerformanceStatus::kUnresolved`** (`greedy_ok=true`, `cache_n_violations=0`; `c4_decode 0.9948× [0.9812, 1.0086]`, `1sLB 0.9844× < 0.9900×`, `c4_wall_tok_s 0.9828× slower`).
- **`nvidia-nemotron-3-nano-30b-a3b-nvfp4`** (`45c5d5ba…`, `a4-abba-b8`, `unique_prompts=true`, `n=5` swap): **`PerformanceStatus::kUnresolved`** (`greedy_ok=false`, `cache_n_violations=0`; `c4_decode 0.9951× [0.9733, 1.0173]`, `1sLB 0.9783× < 0.9900×`, `c4_wall_tok_s 0.9731× slower`).

Earlier `a4-abba-b6` ran with `unique_prompts=false`, allowing `CrossHistoryPool` to draft from solo answers (RE-136); its numbers are retained below as historical diagnostics only and are **not** used for qualification of `nano-fp8` or `nano-nvfp4`.

## Root-Cause Findings & Fixes (capability-gated, zero `arch == 121` or SKU whitelists)

1. **`Nvfp4StagedAtomsSafeKernel` zero-scale F64 short-circuit & NaN/Inf safety (`src/kernels/decode/decode_nvfp4.cu`, `tests/unit/decode_gpu_test.cc`)**
   - Profiling `nano-nvfp4` `c4` `plain` on disjoint `ids.i32` prompts (`a4-prof-disjoint`) revealed `6` `shared_experts.up_proj` layers (`L01/L03/L06/L08/L10/L15`, `1–608` all-zero `weight_scale` rows) and `6` `ssm.in_proj` layers (`L00/L02/L37/L46/L48/L50`, `2–15` all-zero `weight_scale` rows) fell through to `Nvfp4CallExactDotF64` on every wave because `Nvfp4StagedAtomsSafeKernel` lacked the `zero_w` short-circuit already present in `Nvfp4SplitOutsSafeKernel` (`L03`: `286.4 µs`, `L06`: `240.3 µs`, vs `19.6–22.0 µs` on layers with `0` zero rows).
   - Added scale-byte-only `zero_w` tracking (`if (sb != 0U) nz_w |= ...`) so code words stay dead across `scales()` while `sb == 0` covers exact `+0.0` blocks and `0x7F..0xFF` remain flagged nonzero.
   - Review P1 #3 caught that `zero_w0 = !nz0 && isfinite(rscale[0][o])` swallowed `NaN` activations when `ts0_bad == true` (finite extreme `rscale`), because `s0` is forced to `0.0f` without reading `acc`. A naive `zero_w0 = !nz0 && !ts0_bad` patch raised `Nvfp4StagedAtomsSafeKernel<4,4,2,1,2,true,true>` from `REG:73` to `REG:107`.
   - Rewrote both `Nvfp4SplitOutsSafeKernel` and `Nvfp4StagedAtomsSafeKernel` with the algebraically identical `need_dd = ts_bad || (!(zero_w && isfinite(warp_mx[t]) && s == 0.0f) && NvRowNeedsF64(false, warp_mx[t], s))`. `cuobjdump -res-usage` (`a4-b8b-build`) confirmed:
     - `Nvfp4StagedAtomsSafeKernel<4,4,2,1,2,true,true>`: **`REG:73 STACK:0 SHARED:1024`**
     - `Nvfp4StagedAtomsSafeKernel<4,4,2,1,2,true,false>`: **`REG:96 STACK:0 SHARED:1024`**
   - Added `DecodeGpuTest.Nvfp4StagedAtomsZeroScaleAndExtremeActivations` covering `kNvfp4Atoms` (`outputs=256` and `outputs=1536` for wider `Outs=2` dispatch on 48-SM GPUs) and `kNvfp4Split` (`outputs=512`), across `Regions=1` mixed zero/nonzero, `Regions=1` all-zero with `ts ∈ {1.0, 0.0, FLT_MAX, 2^-122}` × `{ones, NaN, Inf}`, and `Regions=2` paired GLU with zero/nonzero and `FLT_MAX` × `{NaN, Inf}`.
   - `a4-prof-b5` confirmed every F64 spike was eliminated: `g=168` `avg 43.3 → 30.7 µs` (`max 319.0 → 108.7 µs`), `g=232` `avg 47.3 → 26.4 µs` (`max 290.1 → 79.3 µs`), and `SsmDtKernel` `avg 11.2 → 3.0 µs` (`max 81.2 → 11.3 µs`).

2. **Variance-debiased multi-wave per-member skew guard (`src/execution/adaptive_wave_mode.h`, `src/runtime/llm_execution.cc`, `tests/unit/adaptive_wave_mode_test.cc`)**
   - Review P1 #1 caught that single-wave `p=-2` falsely disabled balanced winning speculation. In the v2 re-review, Opus 5.6 High caught that `std::min(mean_kept, SkewAdjustedKept(...))` over an 8-wave window still clipped lucky waves and pushed balanced plain share far above the no-`members` path.
   - Replaced with `kept = mean_kept * SkewRatio(means, noise_vars)` over a dedicated `kMemberWindow = 16` per-member ring buffer keyed by order-sensitive `member_sig` (`member_sig = (member_sig * 0x9e3779b97f4a7c15ULL) ^ Identity(...)`). `SkewRatio` uses James-Stein shrinkage (`sqrt((total_var - noise_var) / total_var)`) and leaves the factor at `1.0` unless between-member variance exceeds `2 * mean(SE^2)`.
   - Exact `AdaptiveWaveMode` EWMA (`kWeight=1/32`, `N=4,000` trials, `128` waves, `cost=2.0`) simulation:

| Case | `none` | `clip8` (v2) | `shrk16` | **`sh2x16` (v3)** |
| --- | ---: | ---: | ---: | ---: |
| `C4 bal geom 1.20x (p=0.616)` | `30.3%` | `58.5%` | `30.2%` | **`30.3%`** |
| `C4 bal hist14 1.20x (p=0.467)` | `30.6%` | `58.0%` | `30.8%` | **`30.6%`** |
| `C2 bal hist14 1.30x (p=0.533)` | `30.8%` | `46.2%` | `30.8%` | **`30.8%`** |
| `C4 bal hist14 1.10x (p=0.400)` | `56.8%` | `87.7%` | `58.1%` | **`57.2%`** |
| `C4 bal geom 1.10x (p=0.570)` | `57.3%` | `87.5%` | `58.0%` | **`57.7%`** |
| `C4 bal geom 1.30x (p=0.660)` | `16.8%` | `18.9%` | `16.8%` | **`16.8%`** |
| `C4 skew det [4,4,4,1]` | `0.0%` | `59.4%` | `40.6%` | **`40.6%`** |
| `C4 skew det [4,4,1,1]` | `0.0%` | `89.8%` | `78.9%` | **`78.9%`** |
| `C4 skew noisy [.9,.9,.9,.05]` | `0.2%` | `36.4%` | `9.2%` | **`9.2%`** |
| `C4 skew noisy [.9,.9,.05,.05]` | `5.7%` | `89.4%` | `77.5%` | **`77.5%`** |

   - Also removed `speculative_->verify_buckets().HasAnyObserved(width, verify_band) &&` from `need_history_plain_baseline` (`src/runtime/llm_execution.cc`) so drafterless `history_only_` models calibrate `bucket[0]` (`plain` ms) in 3 cheap plain waves before firing empty speculative verifies.
   - Added `BalancedNoisyWavesMatchNoMembersPlainShare` alongside `MultiWaveMemberSkewIgnoresNoiseAndCatchesPersistentSkew` in `tests/unit/adaptive_wave_mode_test.cc`.

3. **`scale_atoms` rows `5..16` screen — reverted `Nvfp4GemmMinRows` to `5U` (`benchmarks/decode_templates.cc`, `src/kernels/common/nvfp4_gemm_band.h`)**
   - Review P1 #2 asked for direct `scale_atoms` timings at rows `5..16` before changing `Nvfp4GemmMinRows` from `5U` to `17U`.
   - Added `--atoms-band` to `benchmarks/decode_templates.cc` (comparing `llmp.decode.vector.nvfp4.scale_atoms`, `matrix` tiles, and `llmp.nvfp4.gemm.cutlass` over padded `atom_scales`, `copies=8` cold L2).
   - Ran `a4-p1-screen4` (`~/.local/share/llmp/prem4-nemotron/a4-p1-screen/atoms-band.jsonl`, 647 lines, 13 shapes across Nemotron Nano, Llama, and Qwen3.8 27B at `M=4,5,6,7,8,10,12,14,16,17`):

| Shape | `M=4` (`gemm/vec`) | `M=5` (`gemm/vec`) | `M=8` (`gemm/vec`) | `M=10` (`gemm/mat`) | `M=16` (`gemm/mat`) | `M=17` (`gemm/mat`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `K2688 N3712` (Nano) | `g` `33.8/35.6` (`1.05×`) | `g` `34.0/52.4` (`1.54×*`) | `g` `33.8/59.7` (`1.76×*`) | `g` `34.3/100.5` (`2.93×*`) | `g` `34.0/110.4` (`3.24×*`) | `g` `33.7/84.7` (`2.51×*`) |
| `K2688 N10304` (Nano) | `g` `73.1/81.5` (`1.12×`) | `g` `73.5/142.2` (`1.93×*`) | `g` `72.7/149.2` (`2.05×*`) | `g` `74.0/267.4` (`3.61×*`) | `g` `72.9/282.7` (`3.88×*`) | `g` `73.0/139.8` (`1.91×*`) |
| `K3712 N2688` (Nano) | `v` `37.2/30.7` (`0.83×*`) | `g` `37.3/45.1` (`1.21×*`) | `g` `36.7/50.8` (`1.38×*`) | `g` `37.1/83.6` (`2.25×*`) | `g` `37.4/90.4` (`2.42×*`) | `g` `36.9/106.9` (`2.89×*`) |
| `K4096 N2688` (Nano) | `v` `39.4/30.9` (`0.79×`) | `g` `38.6/46.3` (`1.20×*`) | `g` `38.8/51.8` (`1.34×*`) | `g` `39.2/84.5` (`2.16×*`) | `g` `38.0/92.2` (`2.43×*`) | `g` `37.8/115.1` (`3.04×*`) |
| `K5120 N5120` | `v` `77.8/65.4` (`0.84×*`) | `g` `78.2/110.8` (`1.42×*`) | `g` `77.9/123.1` (`1.58×*`) | `g` `80.7/225.0` (`2.79×*`) | `g` `76.8/239.1` (`3.11×*`) | `g` `77.2/187.4` (`2.43×*`) |
| `K5120 N8192` | `v` `126.8/99.1` (`0.78×*`) | `g` `128.2/162.3` (`1.27×*`) | `g` `126.9/181.6` (`1.43×*`) | `g` `128.0/339.9` (`2.66×*`) | `g` `129.8/349.2` (`2.69×*`) | `g` `130.7/274.3` (`2.10×*`) |
| `K5120 N10240` | `v` `156.9/125.9` (`0.80×*`) | `g` `161.9/197.2` (`1.22×*`) | `g` `164.5/219.6` (`1.33×*`) | `g` `155.1/402.3` (`2.59×*`) | `g` `166.2/423.1` (`2.55×*`) | `g` `157.5/324.1` (`2.06×*`) |
| `K5120 N12288` | `v` `188.1/143.7` (`0.76×*`) | `g` `189.3/227.2` (`1.20×*`) | `g` `185.0/252.1` (`1.36×*`) | `g` `189.2/467.9` (`2.47×*`) | `g` `191.9/486.9` (`2.54×*`) | `g` `192.0/387.5` (`2.02×*`) |
| `K5120 N17408` | `v` `247.3/199.8` (`0.81×*`) | `g` `250.9/321.2` (`1.28×*`) | `g` `248.3/358.1` (`1.44×*`) | `g` `250.2/681.1` (`2.72×*`) | `g` `250.4/703.2` (`2.81×*`) | `g` `247.7/561.3` (`2.27×*`) |
| `K6144 N5120` | `v` `94.6/76.4` (`0.81×*`) | `g` `95.9/126.6` (`1.32×*`) | `g` `95.4/140.4` (`1.47×*`) | `g` `98.0/258.4` (`2.64×*`) | `g` `95.2/267.3` (`2.81×*`) | `g` `95.2/230.8` (`2.42×*`) |
| `K8192 N5120` | `v` `142.9/99.8` (`0.70×*`) | `g` `146.8/159.5` (`1.09×*`) | `g` `142.2/175.4` (`1.23×*`) | `g` `149.9/334.7` (`2.23×*`) | `g` `151.3/332.4` (`2.20×*`) | `g` `148.0/456.6` (`3.09×*`) |
| `K8192 N8192` | `v` `217.2/153.8` (`0.71×*`) | `g` `224.1/235.6` (`1.05×`) | `g` `229.2/259.8` (`1.13×*`) | `g` `224.1/484.3` (`2.16×*`) | `g` `220.3/509.4` (`2.31×*`) | `g` `217.8/787.7` (`3.62×*`) |
| `K17408 N5120` | `v` `305.2/211.3` (`0.69×*`) | `g` `308.6/313.4` (`1.02×`) | `g` `311.4/340.1` (`1.09×*`) | `g` `313.1/635.0` (`2.03×*`) | `g` `313.4/660.5` (`2.11×*`) | `g` `312.9/954.9` (`3.05×*`) |

   - `*` denotes disjoint `[low, high]` ranges. Because `gemm` beats `vec`/`mat` on **`13/13` shapes starting at `M=5`** (and `1.20×–3.88×` across `M=5..16` for `K <= 6144`), reverted `src/kernels/common/nvfp4_gemm_band.h` and `tests/unit/ggml_lower_qwen38_test.cc` back to **`5U`**.

4. **Pre-existing `DecodeGpuTest.RowsGatherExactly` fix (`tests/unit/decode_gpu_test.cc`)**
   - Skipped `DecoderId::kFitqTiles` and `DecoderId::kFitqRows` in `RowsGatherExactly` (`Encoding::kFitqTrellis` isn't built by `MakeWeight` and `kFitqTiles` implements no `Template::kRows`). Confirmed `RowsGatherExactly` passes (including `kExl3Ring`).

## D-142 Interleaved ABBA Results (`spark`, `a4-abba-b8`, `--unique-prompts`, `n=5` swap, `--equiv-bound 0.01`)

Comparator: `vLLM 0.35.0rc1` (`llmp-vllm-reference:20261207`), `context=16384`, `batch-context=4096`, `slots=4`, `kv-encoding=f16`, `depths=8192`, `cells=1,2,4`, `prompt=1024`, `gen=128`, `gen-long=0`, `repeats=1`, `unique_prompts=true`.

| Model | `prefill_8k` | `decode_8k` | `c1_decode` | `c2_decode` | `c4_decode` | `c1_wall_tok_s` | `c2_wall_tok_s` | `c4_wall_tok_s` | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`nano-bf16`** | **1.2194×** `[1.2092, 1.2296]` (`1sLB 1.2116`, `faster`) | **1.1573×** `[1.1228, 1.1929]` (`1sLB 1.1307`, `faster`) | **1.3160×** `[1.1203, 1.5457]` (`1sLB 1.1630`, `faster`) | **1.0363×** `[0.9810, 1.0946]` (`1sLB 0.9936`, `parity`) | **1.0317×** `[1.0070, 1.0570]` (`1sLB 1.0127`, `faster`) | **1.2369×** `[1.0781, 1.4191]` (`faster`) | `0.9920×` `[0.9452, 1.0411]` (`unresolved`) | **1.0203×** `[1.0022, 1.0388]` (`faster`) | **`QUALIFIED`** (`greedy_ok=true`, `cache_n_violations=0`) |
| **`nano-fp8`** | **1.1658×** `[1.1538, 1.1778]` (`1sLB 1.1566`, `faster`) | **1.1498×** `[1.0258, 1.2888]` (`1sLB 1.0533`, `faster`) | **1.3412×** `[1.0166, 1.7693]` (`1sLB 1.0842`, `faster`) | **1.0285×** `[0.9884, 1.0702]` (`1sLB 0.9976`, `parity`) | `0.9948×` `[0.9812, 1.0086]` (`1sLB 0.9844`, `unresolved`) | **1.2694×** `[1.0142, 1.5890]` (`faster`) | `1.0017×` `[0.9652, 1.0395]` (`unresolved`) | `0.9828×` `[0.9726, 0.9932]` (`slower`) | **`NOT_QUALIFIED`** (`kUnresolved`, `greedy_ok=true`, `cache_n_violations=0`) |
| **`nano-nvfp4`** | **1.1675×** `[1.1552, 1.1799]` (`1sLB 1.1581`, `faster`) | **1.1481×** `[1.0701, 1.2319]` (`1sLB 1.0877`, `faster`) | **1.2337×** `[1.1171, 1.3625]` (`1sLB 1.1432`, `faster`) | **1.0048×** `[0.9874, 1.0225]` (`1sLB 0.9914`, `parity`) | `0.9951×` `[0.9733, 1.0173]` (`1sLB 0.9783`, `unresolved`) | **1.1866×** `[1.0886, 1.2934]` (`faster`) | `0.9795×` `[0.9568, 1.0028]` (`unresolved`) | `0.9731×` `[0.9509, 0.9957]` (`slower`) | **`NOT_QUALIFIED`** (`kUnresolved`, `greedy_ok=false`, `cache_n_violations=0`) |

### Fresh vs Warm Server `c4` Root Cause (`a4-abba-b8`)

Every fresh `llmp-runtime` arm (`b1_llmp_1`, `b1..b5_llmp_4`) ran **3.7%–4.8% slower** on `c4_decode` and **45–55 ms slower** on `c4_1` prefill than every warm reused-server arm (`b2..b5_llmp_1`) across **all three** models:

| Model | Warm `b2..b5_llmp_1` `c4_decode` (`tok/s`) | Fresh `b1_llmp_1` + `b1..b5_llmp_4` `c4_decode` (`tok/s`) | `vLLM 0.35.0rc1` mean |
| --- | ---: | ---: | ---: |
| `nano-bf16` | `69.36, 69.73, 69.60, 69.73` (mean `69.61`, **`1.055×`**) | `66.32, 66.76, 67.54, 67.40, 66.65, 67.68` (mean `67.06`) | `65.99` |
| `nano-fp8` | `116.28, 116.05, 116.99, 116.87` (mean `116.55`, **`1.025×`**) | `110.43, 110.68, 108.53, 112.63, 111.30, 111.81` (mean `110.90`) | `113.72` |
| `nano-nvfp4` | `166.46, 164.49, 164.47, 165.07` (mean `165.12`, **`1.021×`**) | `154.45, 160.03, 157.46, 155.29, 160.62, 160.81` (mean `158.11`) | `161.66` |

Runtime logs (`b1_llmp_4/llmp-runtime.log`) show the exact mechanism:
- On `b1_llmp_4` (first `c4` on a fresh server), `c4_gen` recorded **2–4 live CUDA graphs** mid-decode (e.g., `nano-bf16` lines `184–191`, `nano-fp8` lines `167–173`, `nano-nvfp4` lines `189–192`) and executed `3–23` speculative waves at `width=4`, causing one request to finish `0.23–0.77 s` ahead of its peers (`nano-bf16`: `7.866 vs 8.632 s`; `nano-fp8`: `4.715 vs 5.255 s`; `nano-nvfp4`: `3.451 vs 3.678 s`).
- On `b2_llmp_1` (second `c4` on the same server), `w=4` ran **`0` speculative waves** and **`0` live graph captures**, finishing all 4 requests within `1–2 ms` (`nano-bf16`: `8.313–8.314 s`; `nano-fp8`: `4.975–4.977 s`; `nano-nvfp4`: `3.512–3.513 s`).

### `nano-nvfp4` Greedy Failures (`a4-abba-b8`) — Root Cause Proven (`a4-pos1-bug5..15`)

- `llmp` non-near-tie failures: `b1_llmp_1 c4` (`req 3 parts_at=87 margin=0.5567`), `b1_llmp_4 c1` (`req 0 parts_at=11 margin=0.5452`), `b1_llmp_4 c4` (`req 1 parts_at=1 margin=2.7337`), `b2_llmp_4 c4` (`req 3 parts_at=1 margin=0.5199`).
- Note `vLLM 0.35.0rc1` also had non-near-tie greedy diffs vs solo on `6/10` `c4` arms (`b1_ref_3`, `b2_ref_3`, `b3_ref_2`, `b4_ref_2`, `b5_ref_2`, `b5_ref_3`, margins `0.5–0.75`).
- **`a4-pos1-bug5..15` isolation proof:**
  - `a4-pos1-bug7` reproduced `b1_llmp_4 c1 req 0 parts_at=11 margin=0.5452489852905273` exactly (`STRIDE=1531`) and caught `c4 req 2 parts_at=1` (`' break'` shifted by **`0.3204` nats**: `-1.74509` in `solo` vs `-2.06551` in `c4`).
  - `a4-pos1-bug12`/`14` showed `speculation = false` in `llmp.toml` still produced the **identical** `-1.74509` (`0.3204`-nat) shift and ran `solo[0..3]` in `1.70–1.96 s` vs `c4`'s `3.63 s` — because `src/runtime/llm_execution.cc:253` keeps `history_only_` (`CrossHistoryPool`, default `history_rows = 16`) active even when `speculation = false`! Immediately re-running the same prompt in `solo` hits `c4`'s `CrossHistoryPool` at `pos 1` and verifies `5..16` tokens on `CUTLASS W4A4` (`Nvfp4GemmMinRows = 5U`), while `c4` decoded `1` token on `W4A16` (`StagedAtomsKernel`). On `nano-bf16` (no `W4A16 → W4A4` cliff), `c4` vs `solo` matched to `0.000002–0.00019` nats across all 4 requests.
  - `a4-pos1-bug15` (`speculation = false`, `history_rows = 0` on `nano-nvfp4`) eliminated the `pos 1` cliff completely: `req 0` `parts_at=None` (`pos1_max_diff=0.008344`), `req 1` `parts_at=62` (`0.015044`), `req 2` `parts_at=None` (`0.009312`), `req 3` `parts_at=34` (`0.003514`), and all 4 `c4` requests completed together in **`3.496–3.497 s`** on a fresh server (zero skew).

### Final v3 Binary Verification (`spark`, `a4-v3-bf16`, `unique_prompts=true`, `n=5` swap, `--cells 2,4`, `--equiv-bound 0.01`)

Re-verified `nano-bf16` on the final v3 binary (`kMemberWindow = 16`, variance-debiased `SkewRatio`, order-sensitive `member_sig`): **`QUALIFIED`** (`greedy_ok=true`, `cache_n_violations=0`):
- `prefill_8k`: **`1.2193×`** `[1.2099, 1.2288]` (`1sLB 1.2121×`, `faster`, `5282.31 / 4332.07`)
- `decode_8k`: **`1.1637×`** `[1.1360, 1.1921]` (`1sLB 1.1424×`, `faster`, `32.96 / 28.31`)
- `c2_decode`: **`1.0337×`** `[0.9840, 1.0859]` (`1sLB 0.9954×`, `parity`, `50.37 / 48.68`)
- `c4_decode`: **`1.0217×`** `[1.0017, 1.0420]` (`1sLB 1.0063×`, `faster`, `67.74 / 66.29`)
- `c2_wall_tok_s` (`req=False`): `0.9947×` `[0.9534, 1.0379]` (`unresolved`), `c4_wall_tok_s` (`req=False`): `1.0126×` `[0.9964, 1.0290]` (`1sLB 1.0002×`, `parity`).

### Historical Diagnostic Runs (`a4-abba-b6`, `a4-abba-unique`)

- **`a4-abba-unique`** (`unique_prompts=true`, pre-`REG:73` / pre-`win8_p2`, `p=-2` reverted, `Nvfp4GemmMinRows = 5U`):
  - `nano-bf16`: `QUALIFIED` (`greedy_ok=true`, `c4_decode 1.0358× faster`).
  - `nano-fp8`: `NOT_QUALIFIED` (`greedy_ok=true`, `c4_decode 0.9831× unresolved`).
  - `nano-nvfp4`: `NOT_QUALIFIED` (`greedy_ok=false`, `c4_decode 0.9904× unresolved`).
- **`a4-abba-b6`** (`unique_prompts=false`, RE-136 — `CrossHistoryPool` drafted from solo answers, inflating `c1`/`c2`/`c4`):
  - `nano-bf16`: `prefill_8k 1.2108×`, `decode_8k 1.6198×`, `c1/c2/c4_decode 2.6766×/1.1070×/1.0657×`, walls `2.2007×/1.0455×/1.0462×`.
  - `nano-fp8`: `prefill_8k 1.1642×`, `decode_8k 1.0963×`, `c1/c2/c4_decode 1.8718×/1.1880×/1.0359×`, walls `1.6757×/1.1185×/1.0184×`.
  - `nano-nvfp4`: `prefill_8k 1.1751×`, `decode_8k 1.1768×`, `c1/c2/c4_decode 2.1624×/1.6469×/1.0146×`, `c1/c2_wall 1.9102×/1.4676×`, `c4_wall 0.9939×`.

*(For reference, `cascade-bf16` qualified in Stream A3 (`prem4-a3-abba-final`, `n=3` swap, `8/8 faster`, `greedy_ok=true`, `cache_n_violations=0`): `prefill_8k 1.2150×`, `decode_8k 1.8662×`, `c1/c2/c4_decode 1.8293×/1.1856×/1.0689×`, walls `1.6180×/1.1109×/1.0516×`.)*

## D-151 Quality Gates & Spread-Excess vs `vLLM b512/b1024/b2048` & Dequantized BF16 Truth

Computed across all `1,023` short / `9,215` depth aligned positions (`vLLM` references at batch sizes `512`/`1024`/`2048`). For `nano-fp8` and `nano-nvfp4`, "HF BF16 truth" means each quantized checkpoint loaded and dequantized to BF16 in `NemotronHForCausalLM` (not the separate BF16 checkpoint). `hard`/`near` counts match `src/runtime/approvals.cc` using `tools/reference/logits.py`'s symmetric two-way `near_tie=0.5` rule (`max(ref_gap, cand_gap) <= 0.5`).

| Model | Phase (`n`) | `ref_spread` (`max`) | `vs_vllm raw` | `vs_vllm excess` (`max`) | `vs_truth cand` | `vs_truth vllm1024` | `top1 c/v` | `top1 c/t` | `top1 v/t` | `hard/near` `cand` (`vllm1024`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cascade-bf16` | `short` (`1023`) | `0.10450` (`1.8805`) | `0.10658` | `0.05508` (`1.2547`) | **`0.11310`** | `0.12528` | `0.9306` | `0.9306` | `0.9306` | `13/58` (`13/58`) |
| `cascade-bf16` | `depth` (`9215`) | `0.11761` (`4.6891`) | `0.11077` | `0.05497` (`5.7299`) | **`0.11665`** | `0.12383` | `0.9377` | `0.9330` | `0.9290` | `78/539` (`92/562`) |
| `nano-bf16` | `short` (`1023`) | `0.07849` (`0.9216`) | `0.09050` | `0.04984` (`3.0533`) | **`0.08423`** | `0.08997` | `0.9443` | `0.9482` | `0.9531` | `3/50` (`6/42`) |
| `nano-bf16` | `depth` (`9215`) | `0.07528` (`2.9531`) | `0.07446` | `0.03694` (`3.0533`) | **`0.07188`** | `0.08034` | `0.9558` | `0.9564` | `0.9568` | `8/394` (`16/382`) |
| `nano-fp8` | `short` (`1023`) | `0.13496` (`1.5541`) | `0.16605` | `0.10089` (`2.5875`) | **`0.12443`** | `0.14572` | `0.9169` | `0.9316` | `0.9198` | `16/54` (`14/68`) |
| `nano-fp8` | `depth` (`9215`) | `0.13412` (`1.9266`) | `0.14277` | `0.07725` (`2.5875`) | **`0.10658`** | `0.13755` | `0.9149` | `0.9360` | `0.9216` | `51/539` (`84/638`) |
| `nano-nvfp4` | `short` (`1023`) | `0.37292` (`2.8897`) | `0.24645` | `0.08231` (`1.7101`) | **`0.21670`** | `0.22368` | `0.8475` | `0.8710` | `0.8612` | `54/78` (`47/95`) |
| `nano-nvfp4` | `depth` (`9215`) | `0.34051` (`5.3783`) | `0.23213` | `0.07918` (`1.8259`) | **`0.19585`** | `0.20439` | `0.8582` | `0.8899` | `0.8835` | `291/724` (`331/743`) |

On all `8/8` model/phase pairs, `llmp` has lower `mean|ΔNLL|` against each checkpoint's dequantized HF BF16 truth than `vLLM b1024`.

## Approvals Registered (`src/runtime/approvals.cc`) & Live Admission Check

Live `llmp-runtime settings --json` with **no** `context`/`max_slots` overrides (`spark`, `rc=0`, `warnings=[]`, `ignored=[]`) matched every staged artifact directly to its `approvals.cc` `context=16384` envelope (`"source":"derived"`). Note `max_slots=4` comes from the GB10 fallback default (`"source":"fallback","basis":"the knee measured on a GB10 (D-104)"`), not the approval envelope:
- `nemotron-labs-cascade-3-30b-a3b` (`882f1e1e…`, `16,384` ctx, `4` slots; A4 fixed A3 digest pins `fold_tensors` `db78dc04… → 8cc7f9a9…`, `tensors` `355 → 401`, `inventory` `af97f27c… → ce4a7adf…`): **`PerformanceStatus::kQualified`** (`"source":"derived"`, `"the approved Nemotron-Labs Cascade-3 30B-A3B BF16 envelope's 16384"`).
- `nvidia-nemotron-3-nano-30b-a3b-bf16` (`e7c1a3f1…`, `16,384` ctx, `4` slots): **`PerformanceStatus::kQualified`** (`"the approved NVIDIA Nemotron 3 Nano 30B-A3B BF16 envelope's 16384"`).
- `nvidia-nemotron-3-nano-30b-a3b-fp8` (`1df1fe70…`, `16,384` ctx, `4` slots): **`PerformanceStatus::kUnresolved`** (`"the approved NVIDIA Nemotron 3 Nano 30B-A3B FP8 envelope's 16384"`).
- `nvidia-nemotron-3-nano-30b-a3b-nvfp4` (`45c5d5ba…`, `16,384` ctx, `4` slots): **`PerformanceStatus::kUnresolved`** (`"the approved NVIDIA Nemotron 3 Nano 30B-A3B NVFP4 envelope's 16384"`).

## Verification
- Static checks (local): `clang-format-21 --dry-run --Werror` on all 7 touched C++ files (`FORMAT OK`), `python3 tools/llmp_boundaries.py` (`1230 files, 0 problem(s)`), `python3 tools/llmp_headers.py` (OK).
- Unit tests (`spark`): `adaptive_wave_mode_test` (**`30/30`**, `a4-v3-build`, including `BalancedNoisyWavesMatchNoMembersPlainShare` in `17 ms`), `approvals_test` (**`7/7`**, `a4-b8d-approvals`, asserting `qualified == total - 5U`, `unresolved == 2U` with `nano-{fp8,nvfp4}` `kUnresolved` and `cascade-bf16`/`nano-bf16` `kQualified`), `ggml_lower_qwen38_test --gtest_filter="*Nvfp4*:*Declared*"` (`6/6`), `decode_selected_products_test` (`38/38`, `1` skipped: `decode_selected_products_test.cc:3000`, requires `kBf16Mma && !kHwFp4`), `decode_gpu_test --gtest_filter="*Nvfp4StagedAtomsZeroScaleAndExtremeActivations*"` (**`1/1`**, `a4-v3-verify`, `457 ms`, covering `kNvfp4Atoms` `256` & `1536` `Outs=2` + `kNvfp4Split` `512`), and prior `decode_gpu_test --gtest_filter="*RowsGatherExactly*:*Nvfp4StagedAtomsZeroScaleAndExtremeActivations*:*Nvfp4*:*Staged*"` (`40/40`, `1` skipped: `decode_gpu_test.cc:11228`, requires `kBf16Mma && !kHwFp4`).
