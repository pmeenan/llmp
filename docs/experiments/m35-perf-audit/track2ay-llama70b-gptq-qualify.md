<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2AY — `llama-3.3-70b-instruct-gptq` D-142 Performance Qualification

- **Model:** `llama-3.3-70b-instruct-gptq` (`Layout::kPermutedSplit`, `Encoding::kAffine`, 4-bit, `group=128`, `zero_point=true`)
- **Artifact:** `b1e4f09504a944d6ce496b5d932ecee2500ba63b401253c7bed2fde07b7e6c07` (`37.08 GiB`)
- **Host / Date:** `spark` (NVIDIA GB10), 2026-11-28
- **Job:** `cb8f45b3-abba-gptq` (rc 0)
- **Binary:** `cb8f45b3` (`sha256: 23595bdb7ef6432a2f65e73d633986ec933030f5668dce898728f7f57753925d`, includes Track 2AY `fea0e9e3`)
- **Reference:** `vLLM 0.1.dev20073` (`vllm/vllm-openai@sha256:fc120ece0a388cc0aa1caad4a9f1cd92113484ab7ec2fd0efadd62585be05bf8`, `--vllm-gpu-util 0.65`)
- **Protocol:** D-142 `n=4` interleaved `--mode swap` ABBA, `--equiv-bound 0.01`, `--fail-fast 0.96`, `greedy_ok=true`, `cache_n_violations=0`

## Results (`8/8 faster`)

| Cell | Phase | `llmp` mean ± std | `vLLM` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 460.63 ± 2.23 | 383.95 ± 0.57 | **1.1997×** | [1.1949, 1.2045] | 0.0072 | **faster** |
| `decode_8k` | decode | 5.64 ± 0.01 | 5.51 ± 0.02 | **1.0231×** | [1.0219, 1.0244] | 0.0017 | **faster** |
| `c1_decode` | decode | 5.94 ± 0.01 | 5.84 ± 0.00 | **1.0175×** | [1.0161, 1.0189] | 0.0018 | **faster** |
| `c2_decode` | decode | 11.71 ± 0.07 | 11.53 ± 0.02 | **1.0152×** | [1.0093, 1.0213] | 0.0088 | **faster** |
| `c4_decode` | decode | 22.67 ± 0.13 | 22.42 ± 0.02 | **1.0109×** | [1.0040, 1.0179] | 0.0099 | **faster** |
| `c1_wall_tok_s` | wall | 5.31 ± 0.01 | 5.26 ± 0.00 | **1.0083×** | [1.0068, 1.0099] | 0.0021 | **faster** |
| `c2_wall_tok_s` | wall | 9.59 ± 0.02 | 9.43 ± 0.01 | **1.0168×** | [1.0145, 1.0191] | 0.0033 | **faster** |
| `c4_wall_tok_s` | wall | 16.46 ± 0.06 | 15.59 ± 0.01 | **1.0563×** | [1.0514, 1.0613] | 0.0072 | **faster** |

## Roofline & Telemetry (`NVIDIA GB10`)

- `prefill_8k`: `69.0 TFLOPS` (`69.0%` BF16) vs vLLM `57.5 TFLOPS` (`57.5%` BF16), 96% GPU util, 2363 MHz, 89.3 W, 79°C.
- `decode_8k`: `227.7 GB/s` (**`94.1%`** sustained LPDDR5X) vs vLLM `222.6 GB/s` (`92.0%`), 96% GPU util, 2431 MHz, 61.9 W, 74°C.
- `c1`/`c2`/`c4_decode`: `226.1 / 224.8 / 221.6 GB/s` (`93.4% / 92.9% / 91.6%` sustained).

**Verdict:** `QUALIFIED` (`8/8 faster`, `0` failing cells). Promoted to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` (`#75`).
