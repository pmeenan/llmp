<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W7 D-142 Qualification: Gemma-4 QAT Vision Encoders

- **Date:** 2026-12-01
- **Host:** NVIDIA GB10 (`sm_121a`, exclusive `--gpu`, page cache dropped prior to run)
- **Reference:** `llama.cpp mtmd` (`llmp-llamacpp-reference:20261103`)
- **Protocol:** `n=3` interleaved blocks per encoder (`llmp -> ref`, `ref -> llmp`, `llmp -> ref`; 5 timed iterations per arm per block), `tools/parity_gate.py --equiv-bound 0.01`, plus per-encoder numerical quality check against `llama.cpp mtmd` embeddings
- **Verdict:** **All 4 encoders `QUALIFIED`** (`1.6355×–1.6503×` faster than `llama.cpp mtmd`, `mean_cos >= 0.9988`)

## Background

Four Gemma-4 QAT vision tower entries in `kEncoderApprovals` (`src/runtime/approvals.cc`) carried `PerformanceStatus::kUnmeasured` out of M3.5. This run executes matched interleaved ABBA timing and numerical embedding comparison for all four against `llama.cpp mtmd`.

## Results (`tools/parity_gate.py --equiv-bound 0.01`)

| Encoder | Shape | `llmp` range (ms) | `mtmd` range (ms) | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Status | `mean_cos` | `min_cos` | `rel_rms` | `max_abs` |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `gemma-4-26b-a4b-it-qat-vision-bf16` | 130 × 2816 | 49.536–50.439 | 81.867–82.956 | **1.6503×** | [1.5949, 1.7075] | 1.6125× | 0.0450 | `faster` | 0.998911 | 0.989900 | 0.046398 | 0.837741 |
| `gemma-4-26b-a4b-it-qat-google-vision` | 130 × 2816 | 49.662–50.732 | 82.067–82.588 | **1.6355×** | [1.5995, 1.6724] | 1.6109× | 0.0263 | `faster` | 0.998911 | 0.989900 | 0.046398 | 0.837741 |
| `gemma-4-31b-it-qat-vision-bf16` | 130 × 5376 | 50.062–50.497 | 82.067–82.506 | **1.6382×** | [1.6092, 1.6677] | 1.6184× | 0.0229 | `faster` | 0.998758 | 0.984225 | 0.048545 | 2.245579 |
| `gemma-4-31b-it-qat-google-vision` | 130 × 5376 | 50.083–50.391 | 82.028–83.500 | **1.6479×** | [1.6066, 1.6903] | 1.6198× | 0.0314 | `faster` | 0.998758 | 0.984225 | 0.048545 | 2.245579 |

All four Gemma-4 QAT vision encoders flip from `PerformanceStatus::kUnmeasured` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
