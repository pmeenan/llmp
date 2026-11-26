<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Flash & Inkling D-142 Qualification Sweep (Post-`15b34eb1`)

Date: 2026-11-26  
Host: `spark` (NVIDIA GB10 `sm_121`, `--gpu` exclusive job, `--owner track1-flash`)  
Worktree HEAD: `a51d180a1a9c98b1aaa50d43403aad581c33e503`  
Candidate Binary: prebuilt `main` (`cf7e8d91`, identical C++/CUDA runtime code to `a51d180a`) staged at `/tmp/llmp-main/cf7e8d91/llmp-runtime` (`sha256: c9f60245e4dddc428b02adb36d48337fccf0343f7149ccb4d68e34848c1d41e2`), with `LD_LIBRARY_PATH=/tmp/llmp-main/cf7e8d91/lib`.  
Reference (`qwen3.8-flash-next-ud-iq3_xxs`): `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16 -c 36864 -np 4`).

## Scope & Staging Disposition

| Model | Artifact / Store on `spark` | Reference on `spark` | Disposition |
| --- | --- | --- | --- |
| `qwen3.8-flash-next-ud-iq3_xxs` | Staged (`f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01`) | `llama.cpp v1.0.0` present | **Executed** (`track1-flash-qwen38-iq3xxs-r3`, Block 1 fail-fast) → remains `kUnresolved` |
| `deepseek-v4-flash-0731-ud-q2_k_xl` | Not staged in `selfart-v1-artifacts` on `spark` (or `spark-b`) | `llama.cpp v1.0.0` present | **Skipped** (artifact not staged) → remains `kSlower` |
| `inkling-2-mini` | Staged (`f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257`) | `llmp-vllm-ink-reference:20261120` (39 GB) only on `spark-b`; `spark` `/` has 24 GB free | **Skipped** (reference image absent on `spark`) → remains `kSlower` |

---

## 1. `qwen3.8-flash-next-ud-iq3_xxs` vs `llama.cpp v1.0.0`

- **Artifact:** `f89c9e119d7c54668bd0eb74d46e6ff72e2279afe22fefa9d5ed1fda043b5f01` (`~/.local/share/llmp/selfart-v1-artifacts`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee97821de2c9009abb7e93950eec396e66/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf`
- **Token IDs:** `/home/pmeenan/.local/share/llmp/m35-f7e/ids-q/ids.i32`
- **Job ID & Log:** `track1-flash-qwen38-iq3xxs-r3` (`/home/pmeenan/.local/share/llmp/jobs/track1-flash-qwen38-iq3xxs-r3/log`, `rc 1` due to `NOT_QUALIFIED (early_stop_block1)`).  
  *(Prior attempts: `track1-flash-qwen38-iq3xxs` timed out on `llama-server` startup at `600s` loading 82 GB over NAS after `llmp-drop-caches`; `track1-flash-qwen38-iq3xxs-r2` failed at `warmup_engine` because `-c 16384 -np 4` gave `n_ctx_slot = 4096 < 8192`; fixed with `ready_timeout_s = 1800` and `--ref-context 36864`.)*
- **Protocol:** `tools/fast_abba.py --mode swap --model-size-gib 76.3 --blocks 4 --depths 8192 --cells 1,2,4 --prompt 1024 --gen 128 --gen-long 512 --repeats 2 --context 16384 --slots 4 --ref-context 36864`. `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every engine switch (`b1_llmp_1`, `b1_ref_2`, `b1_llmp_4`).
- **Controls:**
  - `cache_n_violations = 0` (`timings.cache_n == 0` verified on all `llama-server` rows).
  - `greedy_ok = false` on **C2** in both `b1_llmp_1` and `b1_llmp_4` (`request 0`: `parts_at=14`, `solo_margin=0.038050`, `near_tie=true`; `request 1`: `parts_at=9`, `solo_margin=0.516476 > 0.5`, `near_tie=false`). C1 and C4 passed `greedy_ok = true` on both arms (`b1_llmp_1` and `b1_llmp_4`).
  - Because `greedy_ok = false` on Block 1, `fast_abba.py` early-stopped after Block 1 (`1/4` blocks completed, so `95% CI` is unavailable at `n=1`).

| Cell | Phase | `llmp` mean ± std [min–max] (tok/s) | `llama.cpp v1.0.0` mean ± std [min–max] (tok/s) | Ratio (`llmp/ref`) | 95% CI (`n=1`) | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 1447.10 ± 11.96 [1429.87–1456.51] | 935.23 ± 3.03 [932.95–939.52] | **1.5473×** | — | 0.0000 | `unresolved` (`n=1`) |
| `decode_8k` | decode | 34.95 ± 0.11 [34.85–35.10] | 30.59 ± 0.37 [30.32–31.11] | **1.1425×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_decode` | decode | 35.55 ± 0.00 [35.55–35.55] | 30.45 ± 0.17 [30.33–30.57] | **1.1676×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_decode` | decode | 54.15 ± 0.19 [54.02–54.28] | 51.34 ± 0.44 [51.02–51.65] | **1.0549×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_decode` | decode | 75.76 ± 0.46 [75.44–76.09] | 72.90 ± 0.46 [72.58–73.22] | **1.0393×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c1_wall_tok_s` | wall | 28.38 ± 0.00 [28.38–28.39] | 23.82 ± 0.02 [23.81–23.84] | **1.1915×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c2_wall_tok_s` | wall | 40.51 ± 0.07 [40.47–40.56] | 35.35 ± 0.17 [35.23–35.48] | **1.1459×** | — | 0.0000 | `unresolved` (`n=1`) |
| `c4_wall_tok_s` | wall | 52.98 ± 0.24 [52.81–53.15] | 44.05 ± 0.38 [43.78–44.31] | **1.2029×** | — | 0.0000 | `unresolved` (`n=1`) |

`parity_gate.py` / `fast_abba.py` verdict: **`NOT_QUALIFIED (early_stop_block1)`** (all 8 Block 1 cells faster `1.0393×–1.5473×`, blocked by C2 `greedy_ok=false`). `qwen3.8-flash-next-ud-iq3_xxs` remains `PerformanceStatus::kUnresolved` in `src/runtime/approvals.cc`.
