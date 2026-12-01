<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ming-Image-0.1-Design — D-142 Interleaved ABBA Qualification (`review-ming-abba-r2`)

## Summary

- **Verdict:** **`QUALIFIED`** (`3/3` required cells `faster`, `0` `slower`, `ranges_overlap: false` on every cell; passes both end-to-end HTTP wall and strict `llmp` HTTP wall vs `ref` pure GPU generation time)
- **Date:** 2026-11-30
- **Host / hardware:** `spark-b` (NVIDIA DGX Spark GB10, `sm_121`, 121.69 GiB unified RAM, Ubuntu 24.04.5, NVIDIA 580.178.04)
- **Job:** `review-ming-abba-r2` (ticket `4945`, `--gpu` exclusive, `rc 0`, dual-resident interleaved ABBA `n=4`, orders `A/B, B/A, A/B, B/A`)
- **Runtime:** `llmp-runtime` @ `77836a79` (`sha256=4c2737d941a7a5085958cdc33ce3fb1d87f880daa6837db38fcf9ecfa17c09be`)
- **Composition:** `be69bc1ce9c00c624bb9523e9bd330af1f79d33e54bbd75d3c2ecccda6e27a44` (`MingImagePipeline`, 5 components from `/mnt/llm/.llmp-m35-p7b-ming-store`, staged to local ext4 for `llmp-runtime` direct-I/O storage validation)
- **Reference comparator:** `llmp-hf-reference:20261103` running upstream `inclusionAI/Ming-Image@3515cd7b1e3049fc517eed7d35020251cd06519a` (`BailingMM2NativeForConditionalGeneration`, BF16, `eager` MLLM text encoder / PyTorch SDPA DiT) on `/mnt/llm/checkpoints/hf/inclusionAI/Ming-Image-0.1-Design@208087ada1486931692c1896f38d4cd16ff3df82`
- **Workload:** Prompt `"A small red cube on a white table"`, `12` steps, `CFG = 1.0`, seeds `42..45` (warmup seed `40`), `RGBA` PNG `b64_json` output over loopback HTTP on both servers (`512×512` C1, `1024×1024` C1, and `512×512` `n=4` batched C4)
- **Parity gate:** `python3 tools/parity_gate.py --equiv-bound 0.01`

## Memory Footprint (Dual-Resident)

- `meminfo_start` (after `llmp-drop-caches`): `MemFree 116.93 GiB`, `MemAvailable 116.91 GiB`
- Reference loaded (`686.61 s` from SMB): `cuda_alloc 49.86 GB`, `cuda_reserved 50.30 GB`; after `llmp-drop-caches`: `MemFree 63.40 GiB`, `MemAvailable 65.32 GiB`
- After `llmp-runtime` startup: `MemFree 9.14 GiB`, `MemAvailable 11.20 GiB`
- After all 3 shape warmups (`512_c1`, `1024_c1`, `512_c4` on both servers): `MemFree 1.81 GiB`, `MemAvailable 2.87 GiB` (zero OOM, zero swap)

## D-142 Parity Gate Verdict — Primary (End-to-End HTTP Wall, `n=4`)

Both servers perform full text encoding, 12-step FlowMatch diffusion, RGBA VAE decode, PNG encoding, base64 encoding, and loopback HTTP JSON response serialization.

| Cell | Phase | Metric | N | Ratio (`ref/llmp`) | 95% CI | 1-sided 95% LB | `llmp` range (s) | `ref` range (s) | Spread | Status |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | ---: | --- |
| `c1_512_12step_s` | `c1_512` | latency | 4 | **1.1112×** | `[1.0786, 1.1447]` | `1.0870×` | `4.546–4.763` | `5.149–5.326` | `0.0459` | **`faster`** |
| `c1_1024_12step_s` | `c1_1024` | latency | 4 | **1.1151×** | `[1.0795, 1.1518]` | `1.0887×` | `17.872–18.667` | `20.195–20.338` | `0.0478` | **`faster`** |
| `c4_512_12step_s` | `c4_512` | latency | 4 | **1.1597×** | `[1.1542, 1.1652]` | `1.1556×` | `18.437–18.499` (`4.609–4.625 s/img`) | `21.325–21.546` (`5.331–5.387 s/img`) | `0.0080` | **`faster`** |

## Secondary Cross-Check (`llmp` Full HTTP Wall vs `ref` Pure GPU `gen_s`, `n=4`)

Even penalizing `llmp` with its PNG+base64+HTTP overhead while excluding PIL PNG encoding and HTTP from the PyTorch reference (`ref` `gen_s` between `torch.cuda.synchronize()` barriers), all three cells remain reproducibly `faster`:

| Cell | Phase | Metric | N | Ratio (`ref_gen/llmp_wall`) | 95% CI | 1-sided 95% LB | `llmp` wall (s) | `ref` `gen_s` (s) | Status |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `c1_512_12step_s` | `c1_512` | latency | 4 | **1.0939×** | `[1.0591, 1.1298]` | `1.0681×` | `4.546–4.763` | `5.080–5.248` | **`faster`** |
| `c1_1024_12step_s` | `c1_1024` | latency | 4 | **1.1015×** | `[1.0704, 1.1336]` | `1.0784×` | `17.872–18.667` | `19.945–20.022` | **`faster`** |
| `c4_512_12step_s` | `c4_512` | latency | 4 | **1.1422×** | `[1.1377, 1.1468]` | `1.1389×` | `18.437–18.499` | `21.013–21.204` | **`faster`** |

## Per-Block Measurements (`review-ming-abba-r2`)

| Block | Order | Seed | `512_c1` `llmp` / `ref` (`gen_s`) | `512_c1` Ratio | `1024_c1` `llmp` / `ref` (`gen_s`) | `1024_c1` Ratio | `512_c4` `llmp` / `ref` (`gen_s`) | `512_c4` Ratio |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |
| 1 | `A → B` | 42 | `4.763 s` / `5.177 s` (`5.092 s`) | `1.0869×` | `18.667 s` / `20.201 s` (`20.022 s`) | `1.0822×` | `18.499 s` / `21.546 s` (`21.204 s`) | `1.1647×` |
| 2 | `B → A` | 43 | `4.754 s` / `5.240 s` (`5.146 s`) | `1.1022×` | `18.080 s` / `20.243 s` (`20.012 s`) | `1.1197×` | `18.477 s` / `21.405 s` (`21.076 s`) | `1.1584×` |
| 3 | `A → B` | 44 | `4.741 s` / `5.326 s` (`5.248 s`) | `1.1235×` | `17.872 s` / `20.195 s` (`19.945 s`) | `1.1300×` | `18.463 s` / `21.400 s` (`21.091 s`) | `1.1591×` |
| 4 | `B → A` | 45 | `4.546 s` / `5.149 s` (`5.080 s`) | `1.1327×` | `18.012 s` / `20.338 s` (`20.014 s`) | `1.1292×` | `18.437 s` / `21.325 s` (`21.013 s`) | `1.1567×` |

## Prior Quality & Batching Provenance

- Quality gate (`c8c-ming-qgate1` on `spark`, `c8c-ming-review-fix` on `spark-b`): `1024×1024` RGBA PSNR `30.13 dB` / cosine `0.9993` vs upstream PyTorch/diffusers; same-prompt (`n=2/4`, `42.98 dB`) and cross-bucket mixed-prompt (`n=2`, `42.76 dB`) batching vs solo.
- This report supersedes the earlier non-interleaved Track C speed screen (`c8c-ming-speed-512`) as the D-142 performance qualification record linked from `src/runtime/approvals.cc`.
