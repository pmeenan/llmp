<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.10 Record — Text LLM & Drafter Fleet

Ran 2026-12-10 to 2026-12-12 and exited `done` on `main` at `eb138093` across
59 commits (`81a15d35..eb138093`, entry audit `4568c420`) with joint
frontier-agent sign-off (`444aaeac`) and owner acceptance (2026-12-12) of the
single isolated `kSlower` overhead exception (`dspark-nemotron-3.5-lightning-30b-a3b-nvfp4`
`c4_decode 0.940×`). M3.10 delivered native support, drafter pairing, D-142
interleaved ABBA qualification (`>= 1.000×`), and cross-GPU hardware-roofline
optimization (`sm_121a` GB10, `sm_86` RTX 3080 Ti, `sm_89` RTX 4080 SUPER)
across the 37-checkpoint project-validated text LLM & drafter fleet, plus
`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`), `Cloudflare/clef-2`,
the 6-model `ml-drift` roofline sweep, and 9 external-review correctness fixes.

---

## Qualification & Performance Evidence (`src/runtime/approvals.cc`)

### 1. New Model Families & Drafters (Waves 4A–4H, `QUALIFIED`)

| Model / Drafter | Status | `prefill_8k` | `decode_8k` | `c1` | `c2` | `c4` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831` (`Q8_0`) | `kQualified` | `1.871×` | `1.334×` | `1.786×` | `1.451×` | `1.229×` | — |
| `LFM2.5-8B-A1B` + `DSpark` (`F16`) | `kQualified` | `1.990×` | `1.834×` | `1.516×` | `1.520×` | `1.445×` | — |
| `openbmb/MiniCPM5-2B-GGUF@8ad02b78` (`Q8_0`) | `kQualified` | `1.252×` | `4.927×` | `4.144×` | `4.066×` | `1.646×` | — |
| `MiniCPM5-2B` + `DSpark` | `kQualified` | `1.409×` | `2.873×` | `2.800×` | `2.479×` | `2.293×` | — |
| `openbmb/MiniCPM5-15B-A2.5B-GGUF@9f0e57b2` (`Q8_0`) | `kQualified` | `2.215×` | `1.353×` | `1.847×` | `1.816×` | `1.243×` | — |
| `MiniCPM5-15B-A2.5B` + `DSpark` | `kQualified` | `2.302×` | `1.953×` | `1.696×` | `2.190×` | `1.338×` | — |
| `ibm-granite/granite-4.2-8b-GGUF@40810e10` (`Q8_0`) | `kQualified` | `1.452×` | `1.238×` | `2.224×` | `1.867×` | `1.438×` | — |

### 2. Fleet Completions, Standing-Store Pins & User Additions

- **Gemma 4 fleet (13/13 `kQualified`):** `26b-nvfp4`, `31b-nvfp4`, `26b-q8_0`,
  `mtp-26b` (resolved `kUnresolved -> kQualified`, `5/5` blocks, `8/8` `faster`:
  `1.778×` pf8k, `1.067×` dec8k, `1.680×/1.564×/1.138×` C1/C2/C4), `31b-q8_0`,
  `mtp-31b`, `12b-qat-q4_0`, `12b-q8_0`, `mtp-12b`, `e4b-q8_0`, `mtp-e4b`,
  `e2b-q8_0`, `mtp-e2b`.
- **Clef decision fleet (3/3 `kQualified` on `/v1/systemone`):**
  - `ggml-org/Clef-Flash-GGUF@4a192915` (`Q8_0`: `1.179×/1.115×/1.083×` C1/C2/C4).
  - `ggml-org/Clef-GGUF@63840a1a` (`Q8_0`: `n=5` ABBA `1.025×/1.093×/1.086×` after `RE-096` fix).
  - `Cloudflare/clef-2@0fe0dd34` (`kQualified` by default; `clef2-sys1-verify6` on `spark`:
    6/6 canonical requests verified, `377.8 ms` mean, `69.70 GiB` resident; PyTorch OOM-kills on Spark).
- **Ternary-Bonsai-27B (2/2 `kQualified`):**
  - `Q2_0`: `1.191×` pf8k, `3.497×` dec8k, `7.019×/3.585×/1.887×` C1/C2/C4.
  - `PQ2_0 + DSpark Q4_1`: `1.185×` pf8k, `4.197×` dec8k, `7.336×/4.875×/2.284×` C1/C2/C4.
- **Qwen4-35B-A3B standing-store pins + `IQ3_XXS` (5/5 `kQualified`):**
  - `Q8_0` (`h=15`: `3.454×` pf8k, `1.093×` dec8k, `1.215×/1.377×/1.169×`),
    `Q8_0 + MTP` (`3.556×` pf8k, `1.320×` dec8k, `1.132×/1.535×/1.830×`),
    `NVFP4` (`h=0`: `1.185×` pf8k, `1.246×` dec8k, `1.217×/1.071×/1.052×`),
    `NVFP4 + DFlash2` (`1.133×` pf8k, `1.572×` dec8k, `1.622×/1.280×/1.088×`).
  - `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF@5ad37d06` (`IQ3_XXS`,
    `m310-abba-iq3xxs2`, 8/8 `faster` vs `llama.cpp v1.0.0`): `2.444×` pf8k,
    `1.518×` dec8k, `1.730×/1.937×/1.210×` C1/C2/C4.
- **Mistral-Small-4-119B `NVFP4` (`h=0`) + `EAGLE` (`kQualified`):**
  - `m310-abba-mistral4-h0-b5` (5/5 blocks, `greedy_ok=true`, `cache_n_violations=0`):
    `1.190×` pf8k, `1.105×` dec8k, `1.109×/1.029×/1.002×` C1/C2/C4 (`222.7 GB/s` = `92.0%`
    sustained GB10 BW, C4 wall `1.003×`). `eagle-mistral-small-4-119b`: `1.145×` pf8k,
    `1.285×` dec8k, `1.400×/1.384×/1.176×`, C4 wall `1.041×`.
- **Nemotron-3.5-Bolt-74B-A9B-24GB + `LiLiCorr` (`kQualified`):**
  - `m310-abba-bolt-q8-b5` (5/5 blocks, `greedy_ok=true`, `cache_n_violations=0`):
    `1.074×` pf8k, `2.797×` dec8k, `3.601×/1.576×/1.084×` C1/C2/C4 (`108.38` vs `vLLM` `99.90`, C4 wall `1.024×`).
- **`RE-097` GGUFs (`kQualified` by default, owner direction 2026-12-11):**
  - `Inkling-2-Mini-GGUF` + `DSpark` (`@8078d149` / `@ea0c79b2`) and `Bolt-24GB-GGUF`
    + `LiLiCorr-GGUF` (`llama-server b13043` fails with `sm_120a` `NO_DEVICE_CODE` at
    `mmq.cuh:1496` with no out-of-the-box fix; GB10 throughput verified on `@ea0c79b2`
    plain `1,964.9` pf8k / `68.6` C4 and `+DSpark` `1,935.5` pf8k / `55.5` C4).

### 3. Accepted Isolated Exception (Owner-Accepted 2026-12-12)

- **`Nemotron-3.5-Lightning-30B-A3B-NVFP4 + DSpark`** (`dspark-nemotron-3.5-lightning-30b-a3b-nvfp4`):
  Registered as `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`
  (`m310-abba-lightning-q6-b5`, 5/5 blocks, `greedy_ok=true`): `prefill_8k 1.066×`,
  `decode_8k 1.083×`, `c1 1.549×`, `c2 1.049×` (all `faster`), and **`c4_decode 0.940×`**
  (`167.8` vs `178.5 tok/s`) strictly due to `0.84 ms/step` `DSpark` target-feature tap
  injection on plain C4 waves. Plain `nemotron-3.5-lightning-30b-a3b-nvfp4` remains
  `kQualified`.

---

## 6-Model `ml-drift` Cross-GPU Roofline Sweep

Covered `gemma3:270m`, `gemma3:1b`, `gemma4:12b` (`unsloth Q4_0` + QAT), `qwen3:0.6b`,
`qwen3:1.7b`, and `qwen3:8b` (with new declarative dense `qwen3` mapping `bdb32d84`):
- **RTX 3080 Ti (`sm_86`, workstation):** 15/15 prefill (`1.13×–2.07×`) and 13/15 decode
  (`1.03×–1.31×`) beat `ml-drift` WebGPU GPU-sum (`gemma4:12b-qat-Q4_0` `3,307–3,637 tok/s`
  prefill / `92.3 tok/s` decode; `qwen3:0.6b-Q4_0` `785.0 tok/s` decode).
- **RTX 4080 SUPER (`sm_89`, `wsl`, 16/16 configs):** `gemma4:12b-qat-Q4_0` `5,317 tok/s`
  (`116.6 TFLOPS`) / `78.9 tok/s`, `qwen3:8b-Q4_0` `8,122 tok/s` (`113.5 TFLOPS`) / `128.0 tok/s`,
  `gemma3:270m-Q4_0` `57,808 tok/s` / `1,015 tok/s`, `80–85%` peak DRAM BW on 8B/12B.
- **GB10 (`sm_121a`, `spark`, 18/18 configs):** `85–96.8%` of `242 GB/s` sustained decode BW
  on all `>= 1.7B` models + `qwen3:0.6b` (`Q8_0`/`BF16`) + `gemma3:1b Q8_0`, plus `+6.5%` /
  `+7.8%` `Q4_0` decode gains on `gemma3:270m` (`694.4 tok/s`) and `qwen3:0.6b` (`470.1 tok/s`).

---

## Key Shared Kernel, Architecture & Correctness Landings

- **Roofline kernels:** `Q40Q51Int8MmaKernel` (`f0f23a0b`), capability-gated
  `PrefersVectorDecode128` + `FlashAttnVec256Selected` & SM-scaled `Float16Vec256`
  (`998c483a`), `kQ4_0` `kQ8VectorReduction` numerical receipt (`9c8f1519`,
  `docs/experiments/m310-q40-vecq-qgate.md`), multi-owner absorbed MLA decode attention
  (`10ab77fb`, `-252` launches/step), `Nvfp4SplitOutsSafeKernel` `STACK:168 -> STACK:0` +
  6-CTA/SM C4 occupancy (`4e08256c`), `Fp8ScaledSplit`/`Nvfp4Split` & `GemvExperts` C4
  occupancy (`cde0c15a`, `804a1df7`), NVFP4 all-zero row fast-path + 8-CTA/SM
  `Fp8PerTensorSplitOutsKernel` (`fdb5da83`), and GGML Stream-K `flash_attn_ext_f16_process_tile`
  WAR race fix (`RE-096`, patch 0030).
- **Speculation & paging:** Budget-aware `rows_on_demand` host-VMM paging for untied
  `embedding.token` tables (`882c0771`), `VerifyWidthSelector` nearest-band fallback +
  multi-slot plain-first calibration + C2/C4 compact cold-start + `ResetProbeState` backoff
  preservation (`8b59720e`, `4b696ba2`).
- **External correctness reviews (9/9 findings fixed):** Round 1 (`dc777f17`: width-zero
  sampling key reuse & failed-step prefix publish, `.gguf_file` archive variant grouping,
  `lfm2_moe` alias, quality gate missing-domain refusal) and Round 2 (`27ef61a9`: paged
  embeddings history propagation, Mistral dual safetensors layout selection, LFM2 MoE HF
  nested RoPE + `w1/w2/w3` expert aliases, forced-speculative wave enforcement).

---

## Verification & Cleanup Summary

- **Boundary check (`tools/llmp_boundaries.py`):** `1,010 files, 0 problem(s)`.
- **Workstation `cpu` build & test suite (`-LE 'models|timing'`):** `4,990 / 4,990` passed
  (`0` failed; all 7 skips verified via `-V`).
- **Universal `spark-native` build & test suite on `spark` (`-LE 'models|timing'`):**
  `6,066 / 6,066` passed (`0` failed; stale GPU unit test expectations updated in `eb138093`;
  all 5 skips verified via `-V`).
- **Rule 8 cleanup & `fstrim`:** Cleaned all slice scratch/temp dirs, `build/spark-121`,
  `build/native-sm86`, and orphaned `/tmp/tmpxft_*` files across workstation, `wsl`, `spark`
  (`268.8 GiB` trimmed, `1.9T` free), and `spark-b` (`150.6 GiB` trimmed, `2.3T` free).
