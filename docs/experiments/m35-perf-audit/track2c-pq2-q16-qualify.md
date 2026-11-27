<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2C + 2A: Ternary-Bonsai-27B PQ2_0 D-142 Qualification (`70084ce6`)

Date: 2026-11-26  
Host: `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate binary: `main` `70084ce6` (`1cd40599` `Track2C-PQ2-Q8Prep` + `70084ce6` `Track2A-GDN-Q16_0`) `cross` AArch64 `/tmp/llmp-main/70084ce6/llmp-runtime` (`sha256: d3097009051e692be34e157e27705e4af7eccc886e41fdcd3ca22ae9142f86e9`)  
Reference: PrismML `llama.cpp` (`prism-b12128-d7b2896`, `llmp-prism-cuda-reference:20261122`)  
Job: `t2-pq2-70084ce6-n5` (ticket `4528`, `--gpu --timeout 3600`, `done (rc 0)`, log `/home/pmeenan/.local/share/llmp/jobs/t2-pq2-70084ce6-n5/log`)

## Protocol & Controls (D-142 as amended 2026-11-26)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96 --ignore-eos --equiv-bound 0.01`.
- **Artifact:** `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f` (`6.67 GiB`).
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`, `early_stopped=false`.

## Result — **`QUALIFIED`** (`n=5/5`, 5 `faster`, 3 `parity`, 0 `slower`, 0 `unresolved`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `prism-b12128-d7b2896` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 1248.17 ± 1.22 | 1123.73 ± 8.48 | **1.1108×** | [1.1024, 1.1192] | 1.1043× | 0.0161 | `faster` |
| `decode_8k` | decode | 30.09 ± 0.07 | 28.87 ± 0.10 | **1.0424×** | [1.0389, 1.0459] | 1.0397× | 0.0069 | `faster` |
| `c1_decode` | decode | 31.81 ± 0.05 | 31.04 ± 0.41 | **1.0249×** | [1.0108, 1.0392] | 1.0141× | 0.0301 | `faster` |
| `c2_decode` | decode | 55.22 ± 2.50 | 53.64 ± 0.49 | **1.0287×** | [0.9873, 1.0718] | 0.9967× | 0.0805 | `parity` |
| `c4_decode` | decode | 98.68 ± 0.47 | 89.74 ± 1.62 | **1.0997×** | [1.0782, 1.1217] | 1.0831× | 0.0471 | `faster` |
| `c1_wall_tok_s` | wall | 25.53 ± 0.03 | 25.36 ± 0.21 | **1.0070×** | [0.9963, 1.0179] | 0.9988× | 0.0228 | `parity` |
| `c2_wall_tok_s` | wall | 38.55 ± 0.17 | 38.32 ± 0.29 | **1.0059×** | [0.9998, 1.0121] | 1.0012× | 0.0122 | `parity` |
| `c4_wall_tok_s` | wall | 56.59 ± 0.13 | 53.02 ± 0.60 | **1.0674×** | [1.0539, 1.0811] | 1.0570× | 0.0278 | `faster` |

Combined speedup vs prior `3774e76d` baseline (`track1-bonsai-post4cfcd6aa.md`): `decode_8k` `0.9495× → 1.0424×` (`+9.8%`), `c1_decode` `0.9431× → 1.0249×` (`+8.7%`), `c4_decode` `1.0460× → 1.0997×` (`91.5 → 98.7 tok/s`).
