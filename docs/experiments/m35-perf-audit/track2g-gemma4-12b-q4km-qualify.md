<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2G: Gemma 4 12B Q4_K_M D-142 Qualification (`12e77532`, Device-Scored Speculative Verify)

Date: 2026-11-26  
Host: `spark` (`spark-c4e2`, NVIDIA DGX Spark GB10, `sm_121`)  
Candidate binary: `main` `12e77532` (`Track2G-DeviceScored-SpecVerify`) `cross` AArch64 `/tmp/t2-g4-12b-prof/llmp-runtime-fix` (`sha256: ecc0573f126315e56576f04ebd379d5737a7adf9823738a0f6724063dffe8ff6`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`)  
Job: `t2g-g4-12b-q4km-abba` (ticket `4654`, `--gpu --timeout 1800`, `done (rc 0)`, log `/home/pmeenan/.local/share/llmp/jobs/t2g-g4-12b-q4km-abba/log`)

## Protocol & Controls (D-142 as amended 2026-11-26)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --blocks 4 --repeats 1 --gen 128 --gen-long 256 --context 16384 --batch-context 4096 --ref-batch-context 6144 --slots 4 --fail-fast 0.96 --ignore-eos --equiv-bound 0.01`.
- **Artifact:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea` (`6.63 GiB`).
- **Controls:** `cache_n_violations=0`, `early_stopped=false`, diagnostic `greedy_ok=false` (per D-085/D-142 owner 2026-11-26; 4-slot contamination gated by Q-gate).

## Result — **`QUALIFIED`** (`n=4/4`, **8/8 `faster`**, 0 `slower`, 0 `unresolved`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 2250.44 ± 15.34 | 2021.90 ± 6.09 | **1.1130×** | [1.1042, 1.1219] | 1.1065× | 0.0127 | `faster` |
| `decode_8k` | decode | 78.82 ± 3.01 | 27.05 ± 0.20 | **2.9121×** | [2.7895, 3.0400] | 2.8209× | 0.1648 | `faster` |
| `c1_decode` | decode | 46.17 ± 0.07 | 27.11 ± 0.34 | **1.7029×** | [1.6836, 1.7226] | 1.6886× | 0.0267 | `faster` |
| `c2_decode` | decode | 91.92 ± 10.19 | 45.98 ± 0.50 | **1.9884×** | [1.7240, 2.2933] | 1.7893× | 0.4322 | `faster` |
| `c4_decode` | decode | 117.81 ± 31.03 | 79.91 ± 0.84 | **1.4259×** | [1.0660, 1.9073] | 1.1499× | 0.6192 | `faster` |
| `c1_wall_tok_s` | wall | 39.94 ± 0.07 | 24.02 ± 0.20 | **1.6627×** | [1.6418, 1.6839] | 1.6473× | 0.0287 | `faster` |
| `c2_wall_tok_s` | wall | 68.94 ± 5.73 | 38.23 ± 0.33 | **1.7978×** | [1.6205, 1.9945] | 1.6650× | 0.2820 | `faster` |
| `c4_wall_tok_s` | wall | 83.37 ± 16.35 | 58.24 ± 0.48 | **1.4061×** | [1.1356, 1.7412] | 1.2006× | 0.4414 | `faster` |

Enabling device-scored `logprobs` in speculative verify (`12e77532`) eliminated the `33.5 MiB/step` host logit readback & CPU scoring bottleneck and restored `fill_verify`, flipping `c4_decode` from `0.9263×` to **`1.4259×`** (`faster`).
