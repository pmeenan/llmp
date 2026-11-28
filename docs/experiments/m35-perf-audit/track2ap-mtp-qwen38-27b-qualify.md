<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2AP — `mtp-qwen3.8-27b-q4_0` D-142 Performance Qualification

- **Model:** `mtp-qwen3.8-27b-q4_0` (paired with `qwen3.8-27b-q4_k_m`)
- **Host / Date:** `spark` (GB10), 2026-11-28
- **Job:** `qual-4ff064b8-qwen-spec-abba3` (`3913.3 s`)
- **Binary:** `4ff064b8` (`runtime_sha256: a1f6c801243fc0896977478a520358fbe9b034d3820277b2d85f8f051ca4b3d6`, includes Track 2AP `a0c831e1` BF16/F32 `GdnGateProductsVecKernel` + PDL)
- **Reference:** `llama.cpp v1.0.0`
- **Protocol:** D-142 `n=4` interleaved ABBA, `--equiv-bound 0.01`, `greedy_ok=true`, `cache_n_violations=0`

## Results

| Cell | llmp mean (tok/s) | llama.cpp mean (tok/s) | Ratio | 95% CI | 1-sided 95% LB | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `c1_decode` | 26.06 | 25.35 | **1.0282×** | [1.0228×, 1.0335×] | 1.0242× | **faster** |
| `c2_decode` | 46.08 | 38.67 | **1.2190×** | [0.9882×, 1.5037×] | 1.0437× | **parity** |
| `c4_decode` | 70.21 | 64.11 | **1.0957×** | [1.0684×, 1.1236×] | 1.0754× | **faster** |
| `c1_wall_tok_s` | 20.21 | 18.39 | **1.0990×** | — | — | **faster** |
| `c2_wall_tok_s` | 30.45 | 24.42 | **1.2602×** | — | — | **faster** |
| `c4_wall_tok_s` | 39.46 | 32.96 | **1.1971×** | — | — | **faster** |

**Verdict:** `QUALIFIED` (`6/6` pass, `0` failing cells). Promoted to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc` (`#73`).
