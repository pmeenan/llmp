<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Gemma 4 EXL3 & Muse Glimmer 30B D-142 Sweep (`94e7f12d` / `6dc2dc93`)

**Date:** 2026-11-26  
**Host:** `spark` (`spark-b0c5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Worktree HEAD:** `94e7f12d`  
**Candidate:** prebuilt `main` `6dc2dc93` `cross` `llmp-runtime` (`/tmp/llmp-main/6dc2dc93/llmp-runtime`, binary SHA-256 `e2cd54dca31b24955ad446042864eea9b7cf6bf2e236e9b88fd8fbfdbfd67f1d`; identical C++/CUDA runtime code to `94e7f12d`)  
**References:**
- `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for Phase 1 `speed`, `-np 4` for Phase 2 `batch`)
- `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`, `Cache(max_num_tokens=40960)`, `max_batch_size=4`)

## Jobs & Provenance

| Model | `spark-job` ID | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| `muse-glimmer-30b-q4_k_m` | `track1-g4-muse-sweep` | `/home/pmeenan/.local/share/llmp/jobs/track1-g4-muse-sweep/log` | `5/5` | **`true`** | `0` | `5 / 1 / 2` | **`NOT_QUALIFIED`** | `kSlower` |
| `gemma-4-31b-it-exl3-2.00bpw` | `track1-g4-exl3-sweep3` | `/home/pmeenan/.local/share/llmp/jobs/track1-g4-exl3-sweep3/log` | `5/5` | **`true`** | n/a | `8 / 1 / 0` | **`NOT_QUALIFIED`** | `kSlower` |
| `gemma-4-26b-a4b-it-exl3-4.10bpw` | `track1-g4-exl3-sweep3` | `/home/pmeenan/.local/share/llmp/jobs/track1-g4-exl3-sweep3/log` | `5/5` | **`false`** (C2/C4) | n/a | `8 / 1 / 0` | **`NOT_QUALIFIED`** | `kUnresolved` → **`kSlower`** |

---

## 1. `muse-glimmer-30b-q4_k_m` — **`NOT_QUALIFIED`** (`5/8 faster`, `1 slower`, `2 unresolved`, `n=5`)

- **Protocol:** `tools/fast_abba.py --mode swap --split-phases auto --blocks 5 --context 16384 --batch-context 4096 --slots 4 --ref-context 36864 --ref-batch-context 6144 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0` (`llmp-drop-caches` before every arm)
- **Artifact:** `c2a6a9a385b46e215b8bc56c3553913ee7ac860451728864389dc41643d626d5` (spec `93ebbd1d7f0b329800dab020d6439cc799b09b7f7750924a6689602fce441b60`)
- **Checkpoint:** `/mnt/llm/checkpoints/hf/meta-models/Muse-Glimmer-30B-GGUF@70bf1b61ac09f91b24d39038091b41c582bc5d7a/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std | `llama.cpp v1.0.0` mean ± std | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` (tok/s) | prefill | 1112.64 ± 1.93 | 1016.29 ± 4.03 | **1.0948×** | [1.0923, 1.0973] | 0.0056 | `faster` |
| `decode_8k` (tok/s) | decode | 12.68 ± 0.01 | 12.21 ± 0.02 | **1.0387×** | [1.0374, 1.0399] | 0.0024 | `faster` |
| `c1_decode` (tok/s) | decode | 12.82 ± 0.02 | 12.28 ± 0.05 | **1.0441×** | [1.0410, 1.0472] | 0.0070 | `faster` |
| `c2_decode` (tok/s) | decode | 25.01 ± 0.07 | 25.59 ± 0.24 | `0.9772×` | [0.9735, 0.9810] | 0.0071 | `slower` |
| `c4_decode` (tok/s) | decode | 48.79 ± 0.06 | 49.29 ± 0.78 | `0.9899×` | [0.9788, 1.0012] | 0.0209 | `unresolved` |
| `c1_wall_tok_s` (tok/s) | wall | 11.81 ± 0.02 | 11.19 ± 0.04 | **1.0548×** | [1.0524, 1.0572] | 0.0055 | `faster` |
| `c2_wall_tok_s` (tok/s) | wall | 21.38 ± 0.06 | 21.31 ± 0.11 | `1.0034×` | [0.9991, 1.0076] | 0.0090 | `unresolved` |
| `c4_wall_tok_s` (tok/s) | wall | 36.43 ± 0.05 | 35.64 ± 0.41 | **1.0222×** | [1.0143, 1.0302] | 0.0142 | `faster` |

---

## 2. `gemma-4-31b-it-exl3-2.00bpw` — **`NOT_QUALIFIED`** (`8/9 faster`, `1 slower`, `n=5`)

- **Protocol:** `8k_c1` (`depth=8192`, `gen=128`, `context=12288`, `max_slots=4` native / `Cache(40960)`, `max_batch_size=4` ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`), `g431.i32`, `llmp-drop-caches` before every arm.
- **Artifact:** `d1d8b9d52f1b2b7cacbec2dabf9c0a7ccd874a22eb9db1d6a96af9e740b8e640`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-31b-it-exl3@37c1d76c7d1a43592f97078478948447e1f98cea`
- **Controls:** `greedy_ok=true` (5/5)

| Cell | Phase | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | 954.32 ± 1.77 | 351.29 ± 18.19 | **2.7194×** | [2.5550, 2.8944] | 0.3466 | `faster` |
| `8k_c1_decode` (tok/s) | decode | 18.78 ± 0.07 | 19.03 ± 0.04 | `0.9871×` | [0.9817, 0.9925] | 0.0121 | `slower` |
| `8k_c1_wall` (s) | wall | 15.34 ± 0.02 | 30.04 ± 1.16 | **1.9565×** | [1.8633, 2.0544] | 0.1958 | `faster` |
| `1k_c1_decode` (tok/s) | decode | 20.63 ± 0.03 | 19.93 ± 0.15 | **1.0352×** | [1.0262, 1.0442] | 0.0182 | `faster` |
| `1k_c1_wall` (s) | wall | 7.63 ± 0.01 | 13.75 ± 0.31 | **1.8023×** | [1.7516, 1.8544] | 0.1006 | `faster` |
| `1k_c2_decode` (tok/s) | decode | 37.09 ± 0.10 | 34.33 ± 0.08 | **1.0803×** | [1.0779, 1.0827] | 0.0049 | `faster` |
| `1k_c2_wall` (s) | wall | 9.28 ± 0.02 | 10.93 ± 0.04 | **1.1782×** | [1.1743, 1.1822] | 0.0078 | `faster` |
| `1k_c4_decode` (tok/s) | decode | 63.84 ± 0.16 | 58.36 ± 0.59 | **1.0938×** | [1.0798, 1.1081] | 0.0274 | `faster` |
| `1k_c4_wall` (s) | wall | 12.25 ± 0.01 | 15.58 ± 0.12 | **1.2718×** | [1.2586, 1.2851] | 0.0255 | `faster` |

---

## 3. `gemma-4-26b-a4b-it-exl3-4.10bpw` — **`NOT_QUALIFIED`** (`8/9 faster`, `1 slower`, `n=5`)

- **Protocol:** Same as `gemma-4-31b-it-exl3-2.00bpw` (`n=5`).
- **Artifact:** `02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb`
- **Controls:** `greedy_ok=false` (C2/C4)

| Cell | Phase | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | 3053.78 ± 11.64 | 1403.75 ± 66.66 | **2.1773×** | [2.0600, 2.3013] | 0.2357 | `faster` |
| `8k_c1_decode` (tok/s) | decode | 60.84 ± 0.27 | 59.05 ± 0.06 | **1.0303×** | [1.0250, 1.0355] | 0.0117 | `faster` |
| `8k_c1_wall` (s) | wall | 4.77 ± 0.02 | 8.00 ± 0.26 | **1.6756×** | [1.6099, 1.7440] | 0.1315 | `faster` |
| `1k_c1_decode` (tok/s) | decode | 69.74 ± 0.15 | 61.46 ± 0.10 | **1.1348×** | [1.1315, 1.1381] | 0.0073 | `faster` |
| `1k_c1_wall` (s) | wall | 2.37 ± 0.01 | 3.74 ± 0.16 | **1.5765×** | [1.4929, 1.6647] | 0.1592 | `faster` |
| `1k_c2_decode` (tok/s) | decode | 100.24 ± 0.40 | 98.65 ± 0.27 | **1.0162×** | [1.0110, 1.0214] | 0.0103 | `faster` |
| `1k_c2_wall` (s) | wall | 3.46 ± 0.01 | 6.16 ± 0.26 | **1.7786×** | [1.6911, 1.8706] | 0.1613 | `faster` |
| `1k_c4_decode` (tok/s) | decode | 148.72 ± 1.01 | 150.99 ± 0.32 | `0.9850×` | [0.9762, 0.9938] | 0.0170 | `slower` |
| `1k_c4_wall` (s) | wall | 4.94 ± 0.03 | 10.72 ± 0.04 | **2.1692×** | [2.1552, 2.1832] | 0.0263 | `faster` |
