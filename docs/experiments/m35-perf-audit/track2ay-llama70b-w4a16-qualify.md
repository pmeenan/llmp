<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2AY — `llama-3.3-70b-instruct-w4a16` D-142 Performance Qualification

- **Model:** `llama-3.3-70b-instruct-w4a16` (`Layout::kPermutedSplit`, `Encoding::kAffine`, 4-bit, `group=128`, `zero_point=true`)
- **Artifact:** `3b4e4a8a8df0eb7022053ef0a87d2cd371243853b69b143defab17a31f0f54f0` (`37.08 GiB`)
- **Host / Date:** `spark-b` (NVIDIA GB10), 2026-11-28
- **Job:** `cb8f45b3-abba-llama70b` (`2h01m37s`, rc 0)
- **Binary:** `cb8f45b3` (`sha256: 23595bdb7ef6432a2f65e73d633986ec933030f5668dce898728f7f57753925d`, includes Track 2AY `fea0e9e3` `PermuteBf16InputKernel` + BF16 I/O for `Layout::kPermutedSplit` + balanced `8×1024` `DequantGemmSlice`)
- **Reference:** `vLLM 0.1.dev20073` (`vllm/vllm-openai@sha256:fc120ece0a388cc0aa1caad4a9f1cd92113484ab7ec2fd0efadd62585be05bf8`, `--vllm-gpu-util 0.65`)
- **Protocol:** D-142 `n=4` interleaved `--mode swap` ABBA, `--equiv-bound 0.01`, `--fail-fast 0.96`, `greedy_ok=true`, `cache_n_violations=0`

## Results (`8/8 faster`)

| Cell | Phase | `llmp` mean ± std | `vLLM` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 461.12 ± 2.21 | 383.50 ± 1.60 | **1.2024×** | [1.1935, 1.2114] | 0.0127 | **faster** |
| `decode_8k` | decode | 5.63 ± 0.04 | 5.53 ± 0.01 | **1.0185×** | [1.0079, 1.0291] | 0.0156 | **faster** |
| `c1_decode` | decode | 5.96 ± 0.02 | 5.86 ± 0.01 | **1.0167×** | [1.0131, 1.0202] | 0.0046 | **faster** |
| `c2_decode` | decode | 11.73 ± 0.07 | 11.54 ± 0.02 | **1.0160×** | [1.0095, 1.0226] | 0.0089 | **faster** |
| `c4_decode` | decode | 22.73 ± 0.03 | 22.44 ± 0.02 | **1.0130×** | [1.0107, 1.0153] | 0.0029 | **faster** |
| `c1_wall_tok_s` | wall | 5.31 ± 0.02 | 5.28 ± 0.01 | **1.0062×** | [1.0031, 1.0093] | 0.0046 | **faster** |
| `c2_wall_tok_s` | wall | 9.60 ± 0.02 | 9.44 ± 0.01 | **1.0169×** | [1.0137, 1.0200] | 0.0037 | **faster** |
| `c4_wall_tok_s` | wall | 16.50 ± 0.02 | 15.59 ± 0.02 | **1.0582×** | [1.0561, 1.0604] | 0.0028 | **faster** |

## Roofline & Telemetry (`NVIDIA GB10`)

- `prefill_8k`: `69.1 TFLOPS` (`69.1%` BF16) vs vLLM `57.4 TFLOPS` (`57.4%` BF16), 95% GPU util, 2403 MHz, 89.7 W, 77°C.
- `decode_8k`: `227.4 GB/s` (**`94.0%`** sustained LPDDR5X) vs vLLM `223.3 GB/s` (`92.3%`), 96% GPU util, 2461 MHz, 61.4 W, 72°C.
- `c1`/`c2`/`c4_decode`: `226.6 / 225.2 / 222.3 GB/s` (`93.6% / 93.0% / 91.8%` sustained).

**Verdict:** `QUALIFIED` (`8/8 faster`, `0` failing cells). Promoted to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` (`#74`).
