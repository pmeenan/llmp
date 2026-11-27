<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2M/2O D-142 Qualification — `gemma-4-26b-a4b-it-exl3-2.54bpw`

## Provenance

- **Host:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`)
- **Job:** `t1-g426-254-b5e452b3` (`--gpu` exclusive, ticket `4602`, `rc 0`, `n=4` interleaved ABBA, `--equiv-bound 0.01`, `--ignore-eos`, cache drop before every arm)
- **Runtime:** `llmp-runtime` built from `main` `b5e452b3` (Track 2M Gemma 4 attention + Track 2O EXL3 MoE Coop), `sha256: 12357438a7b63ad2227684ad58a55385fb90373e10cc44ca97ae0e55ec77579c`
- **Artifact:** `ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734`
- **Comparator:** `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103`) on `turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2`
- **Controls:** `blocks=4/4`, `greedy_ok=true` at C1/C2 (diagnostic `false` at C4 per D-085/D-142)

## Results — **`QUALIFIED`** (`9/9 faster`, `0 slower`)

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | throughput | 3165.15 ± 10.90 | 1561.97 ± 47.39 | **2.0271×** | [1.9372, 2.1212] | 1.9602× | 0.1125 | `faster` |
| `8k_c1_decode` (tok/s) | decode | throughput | 78.02 ± 0.28 | 68.84 ± 0.15 | **1.1334×** | [1.1293, 1.1375] | 1.1303× | 0.0059 | `faster` |
| `8k_c1_wall` (s) | wall | latency | 4.22 ± 0.01 | 7.09 ± 0.16 | **1.6821×** | [1.6267, 1.7394] | 1.6410× | 0.0676 | `faster` |
| `1k_c1_decode` (tok/s) | decode | throughput | 89.79 ± 0.28 | 72.12 ± 0.17 | **1.2450×** | [1.2402, 1.2499] | 1.2414× | 0.0055 | `faster` |
| `1k_c1_wall` (s) | wall | latency | 1.94 ± 0.00 | 3.31 ± 0.07 | **1.7055×** | [1.6482, 1.7648] | 1.6629× | 0.0699 | `faster` |
| `1k_c2_decode` (tok/s) | decode | throughput | 119.88 ± 0.37 | 116.37 ± 0.22 | **1.0301×** | [1.0269, 1.0334] | 1.0277× | 0.0046 | `faster` |
| `1k_c2_wall` (s) | wall | latency | 3.00 ± 0.01 | 5.28 ± 0.07 | **1.7592×** | [1.7238, 1.7953] | 1.7330× | 0.0486 | `faster` |
| `1k_c4_decode` (tok/s) | decode | throughput | 182.84 ± 1.11 | 178.07 ± 0.27 | **1.0268×** | [1.0188, 1.0349] | 1.0209× | 0.0117 | `faster` |
| `1k_c4_wall` (s) | wall | latency | 4.28 ± 0.02 | 9.10 ± 0.31 | **2.1248×** | [2.0258, 2.2286] | 2.0512× | 0.1325 | `faster` |
