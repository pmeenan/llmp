<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F6-KIMI-SPEED: Kimi-Linear-48B-A3B Q8_0 8K Prefill & 8K-Depth Decode

Closure of the two remaining speed gate misses on `bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe47` (`moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0`, artifact `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07`, 20 KDA layers + 7 MLA NoPE layers) on `spark` (NVIDIA GB10).

## 1. Root Cause & Fix

Inspecting `--debug-plans` (`kimisp-plans3`, `spark`) on the baseline build showed **`max_primitive_fallbacks: 7`** — every one of Kimi-Linear's 7 `attention.mla` layers (`kv_lora_rank=512`, `qk_rope_dim=64`, `nope=true`, `heads=32`, `kv_heads=1` -> absorbed `K=576, V=512, ratio=32`) fell back to decomposed attention (`MatMul + SoftMax + MatMul`):

- `src/kernels/ggml/capabilities.cc` (`AcceptsMlaAttention`) restricted the `wide` (`576/512`) branch of `ggml.flash_attn_ext.mma_mla` to `query->ne[2] == 20` (GLM-4.7-Flash), even though `src/kernels/ggml/fattn_mma_mla.cu` already compiles and dispatches `DECL_FATTN_MMA_F16_CASE(576, 512, {1, 2, 4}, 16)` via upstream `fattn.cu`'s `ratio % 16 == 0` branch (`ChooseMlaTile`).
- Decomposed attention caused all three symptoms:
  1. **8K-depth decode (`0.671x`):** per-token `[8192, 1, 32]` F32 score materialization + `mmvf` + `soft_max` across 7 MLA layers.
  2. **8K prefill (`0.828x`):** `[8192, 2048, 32]` F32 score matrices and 10.30 GiB activation workspace.
  3. **Default `--chunk 0` (4096 rows) at `--context 16384` startup failure:** decomposed `[16384, 4096, 32]` scores had `2^31` elements (`> INT32_MAX`), triggering `mul_mat operands beyond the selected implementation's indexing or grid`.

**Fix (`src/kernels/ggml/capabilities.cc`):** Extended `AcceptsMlaAttention`'s `wide` (`576/512`) guard from `query->ne[2] != 20` to `query->ne[2] != 20 && query->ne[2] % 16 != 0`, admitting exact group-16 head counts (Kimi-Linear's 32 heads, DeepSeek's 128 heads) to the already-compiled `ggml.flash_attn_ext.mma_mla` kernel. Added `GlmMlaAttentionGpuTest.MlaAttention576Group16MatchesTheReferenceOnTheDevice` in `tests/unit/glm_mla_gpu_test.cc` covering 16- and 32-head `576/512` shapes (1/2/5/9/64/1104 rows, 512/2048/8192 cells, plus unpadded 333-cell fallback).

**Effect on plans & memory (`kimisp-test1`, `--chunk 0` / 4096 rows, `--context 16384`):**
- `max_primitive_fallbacks`: `7` -> **`0`**
- Activation workspace: `10.30 GiB` (at `--chunk 2048`) -> **`0.95 GiB`** (at `--chunk 4096`)
- Resident active footprint: `59.10 GiB` -> **`49.81 GiB`**

## 2. Unit & GPU Tests (`spark`, `~/src/llmp-kimisp`)

| Check | Host / Job | Result |
| --- | --- | --- |
| `glm_mla_gpu_test` (incl. 9 new `D576/G16` shapes, NMSE `1.74e-7`–`3.38e-7` vs `5e-4`) | `spark` / `kimisp-test1` | **3/3 passed** (125.9 s) |
| `components_catalog_gpu_test --gtest_filter="*Kda*:*Mla*"` | `spark` / `kimisp-ut` | **2/2 passed** |
| `ggml_ext_ops_test` | `spark` / `kimisp-extops` | **110/110 passed** (240.1 s) |
| `python3 tools/llmp_boundaries.py` (923 files), `python3 tools/llmp_headers.py`, SDK `clang-format` on modified lines, `git diff --check` | workstation | **0 problems** |

## 3. Quality Gate Re-Check (`spark`, `--gpu-functional --mem 64G`, job `kimisp-qgate`, `rc 0`)

Re-verified against `kimigate-ref` pre-registered bounds (`short`: hard ≤ 15, mean |ΔNLL| ≤ 0.108, |PPL Δ%| ≤ 2.6685%; `depth`: hard ≤ 39, mean |ΔNLL| ≤ 0.090, |PPL Δ%| ≤ 2.0000%) across all 5 `llama.cpp v0.9.0` geometries (`512`, `b8`, `b64`, `b2048`, `faoff`) plus 4-slot contamination:

| Phase | vs `512` (PPL Δ% / mean \|ΔNLL\| / hard) | Worst across all 5 geometries | Verdict |
| --- | --- | --- | --- |
| `short` (1,023 targets) | `+0.1453%` / `0.06630` / `1` (51 near-ties) | `+1.2172%` / `0.08061` / `5` | **PASS** (5/5) |
| `depth` (9,215 targets) | `+0.1492%` / `0.06127` / `10` (328 near-ties) | `+0.2136%` / `0.07031` / `15` | **PASS** (5/5) |
| 4-slot contamination (`--slots 4 --context 4096 --chunk 4096`) | 4/4 arrival-order identical, 4/4 same-prompt identical, `0.0` mean/max \|ΔNLL\| solo vs batched | — | **PASS** |

## 4. Folded ABBA Speed Gate (`spark`, `--gpu` exclusive, job `kimisp-spd`, `rc 0`, 2026-11-22)

Matched ABBA timing with page cache dropped between arms (`llmp-drop-caches`). Comparator: `llama-server` (`llmp-llamacpp-reference:20261107-v090`, `sha256:8472ec76…`, `-ngl 999 -fa on -ctk f16 -ctv f16`). Native used default `--chunk 0` (4096 rows) for both `speed` (`--slots 1 --context 16384`) and `batch` (`--slots 4 --context 4096`).

| Cell | Before (`kimigate-spd`) | After (`kimisp-spd`) | `llama-server v0.9.0` | Ratio (`after / ref`) | Verdict (D-085 ≥ 0.909x) |
| --- | --- | --- | --- | --- | --- |
| 8K Prefill (tok/s, 3 repeats × 2 arms) | 1,215.7 (0.828x) | **2,650.4** (2,641.2–2,655.5) | **1,464.7** (1,457.7–1,469.4) | **1.809x** (+80.9%) | **PASS** |
| 8K-depth Decode slope (tok/s, 128→512) | 36.32 (0.671x) | **56.59** (56.18–56.94) | **52.88** (52.76–54.47) | **1.070x** (+7.0%) | **PASS** |
| Batch C1 Decode / Wall (1K prompt, 128 gen) | 53.90 / 3.018 s (0.988x) | **57.48** / **2.776** s | **55.62** / **3.023** s | **1.033x** (wall **1.089x**) | **PASS** (`greedy_ok: true`) |
| Batch C2 Decode / Wall (1K prompt, 128 gen) | 69.47 / 4.932 s (0.988x) | **74.91** / **4.491** s | **71.71** / **5.021** s | **1.045x** (wall **1.118x**) | **PASS** (`greedy_ok: true`) |
| Batch C4 Decode / Wall (1K prompt, 128 gen) | 82.72 / 8.692 s (0.974x) | **90.97** / **7.787** s | **84.88** / **8.907** s | **1.072x** (wall **1.144x**) | **PASS** (`greedy_ok: true`) |

Peak `MemAvailable` drop: `llmp-runtime` 101.4–102.9 GiB (`speed`, down from 111.5–112.3 GiB) / 103.3 GiB (`batch`, down from 105.0–105.1 GiB) vs `llama-server` 51.1–51.3 GiB (`speed`) / 51.5–51.8 GiB (`batch`).
