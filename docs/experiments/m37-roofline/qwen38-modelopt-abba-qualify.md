<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.7 W6 D-142 Qualification: `qwen3.8-flash-next-modelopt`

- **Date:** 2026-12-02
- **Commit:** `5d7df2d1` (cooperative HTTP micro-batch coalescing, fused NVFP4 MoE GEMV `prequant_out`/`prequant_in`, plus prior M3.7 W3/W6 sparse NVFP4 MoE and GDN improvements)
- **Provenance:** `runtime_sha256: 7a5d0c2b34308984c1de3392c990ffd2b3a836066bbbc44f47bbe2b154e07482`, `artifact: 3d39c0923f2418aaefd4aa2cebe7dbe09bfac67ea7a238d5ea44103012dabc58` (`seal: a2810d3cdb3209e49df70cbc288eb63a862afb80a098d8a4c87e113b1756c3b3`), `ids_sha256: f9b22d93eb798d1ba00d3e61dc59a793df6cadc4bb111ac9138fe4e8a13e603b`
- **Reference:** `Mia vLLM (MTP off)` (`vllm/vllm-openai:qwen38-flash-next`, `sha256:fc120ece0a388cc0aa1caad4a9f1cd92113484ab7ec2fd0efadd62585be05bf8`, recipe `/home/pmeenan/.local/share/mia-load-study/mia-perf`, `mia_mtp_tokens=0`)
- **Protocol:** `tools/fast_abba.py`, `swap` mode (`96.73 GiB`), `n=4` interleaved blocks (`repeats=1`, `gen=128`, `gen_long=256`, `kv_encoding=f16`, `context=16384`, `slots=4`), `tools/parity_gate.py --equiv-bound 0.01`
- **Controls:** `cache_n_violations=0`; diagnostic `greedy_ok=false` at C2/C4 (`c1` `greedy_ok=true`, 16 arm-cell C2/C4 entries with batched MoE/GDN float-order divergence; `Mia vLLM` itself also flags `greedy_ok=false` across C1/C2/C4; non-blocking under D-085/D-142)
- **Verdict:** **`QUALIFIED`** (`8/8 faster`, `0 parity`, `0 failing`)

## Results (`tools/parity_gate.py --equiv-bound 0.01`)

| Cell | Phase | `llmp` mean ± std | `Mia vLLM (MTP off)` mean ± std | Ratio (`llmp/ref`) | 95% CI | 1sLB | Spread | Eff. BW / Compute (`llmp`) | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `prefill_8k` | prefill | 2837.25 ± 12.02 | 2164.31 ± 110.27 | **1.3124×** | [1.2647, 1.3620] | 1.2769× | 0.0658 | 41.3 TFLOPS (10.3% FP4) | `faster` |
| `decode_8k` | decode | 28.09 ± 0.19 | 24.73 ± 0.31 | **1.1360×** | [1.1228, 1.1493] | 1.1262× | 0.0191 | 205.3 GB/s (84.8% sust) | `faster` |
| `c1_decode` | decode | 28.57 ± 0.14 | 24.57 ± 0.17 | **1.1631×** | [1.1502, 1.1761] | 1.1535× | 0.0182 | 203.8 GB/s (84.2% sust) | `faster` |
| `c2_decode` | decode | 48.00 ± 0.18 | 43.36 ± 0.37 | **1.1072×** | [1.0941, 1.1204] | 1.0975× | 0.0199 | 203.1 GB/s (83.9% sust) | `faster` |
| `c4_decode` | decode | 72.59 ± 0.27 | 69.56 ± 1.38 | **1.0437×** | [1.0299, 1.0577] | 1.0335× | 0.0166 | 200.4 GB/s (82.8% sust) | `faster` |
| `c1_wall_tok_s` | wall | 25.78 ± 0.11 | 22.43 ± 0.15 | **1.1494×** | [1.1378, 1.1612] | 1.1408× | 0.0169 | — | `faster` |
| `c2_wall_tok_s` | wall | 41.41 ± 0.15 | 37.89 ± 0.28 | **1.0932×** | [1.0833, 1.1031] | 1.0858× | 0.0146 | — | `faster` |
| `c4_wall_tok_s` | wall | 60.32 ± 0.23 | 55.72 ± 0.50 | **1.0826×** | [1.0757, 1.0896] | 1.0775× | 0.0097 | — | `faster` |

`qwen3.8-flash-next-modelopt` flips from `PerformanceStatus::kSlower` to `PerformanceStatus::kQualified` in `src/runtime/approvals.cc`.
