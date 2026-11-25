<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Bonsai-27B Q1_0 & PQ2_0 D-142 Qualification (`3774e76d`, post-`4cfcd6aa`)

**Date:** 2026-11-25  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build from `3774e76d`, binary sha256 `5e70fa3c8cf122af7ce712359e9d29cd8153876853643799863c6f9fd1356b49`)  
**Reference:** PrismML `llama.cpp` (`prism-b12128-d7b2896`, `llmp-prism-cuda-reference:20261122@sha256:bf5cd44da736d1d349e3e92eaf01dfd1ab098003bea82eb375254e3abf88e48c`, `/app/llama-server`)  
**Job:** `d142-bonsai-abba-2` (`--gpu` exclusive, ticket `4414`, `n=3` paired ABBA blocks for both models, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/d142-bonsai-abba-2/log`

## Protocol & Controls (D-142)

- **Matched geometries:**
  - `8K` speed (`slots=1`, `context=16384`, `depth=8192`, 1 warmup + 3 measured repeats with `gen=128` and `gen_long=512` slope decode; PrismML `-ngl 999 -fa on -ctk f16 -ctv f16 -c 16384 -np 1`).
  - `1K` batch (`slots=4`, `prompt=1024`, `gen=128`, cells `C1/C2/C4`, `context=4096` native / `-c 6144 -np 4` PrismML).
- **Interleaved ABBA:** `llmp -> ref` on even blocks (`b0, b2`), `ref -> llmp` on odd block (`b1`); `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm (`speed` and `batch`).
- **Invariants:** `cache_n_violations=0` across all `ref` speed repeats for both models; `llmp_greedy_ok=true` across all `C1/C2/C4` cells for both models (`ref_greedy_ok=false` at `C2/C4` on `bonsai-27b-q1_0`, `true` on `ternary-bonsai-27b-pq2_0`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting).

## Summary Verdict

| Model | Blocks | `greedy_ok` (native) | `cache_n` violations | Cells `faster` | `slower` | `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| `bonsai-27b-q1_0` | 3 | `true` | 0 | 5/8 (`8K_prefill`, `1K_C2_*`, `1K_C4_*`) | 1 (`8K_decode`) | 2 (`1K_C1_decode`, `1K_C1_wall`) | `NOT_QUALIFIED` | `kSlower` |
| `ternary-bonsai-27b-pq2_0` | 3 | `true` | 0 | 2/8 (`8K_prefill`, `1K_C2_decode`) | 3 (`8K_decode`, `1K_C1_decode`, `1K_C1_wall`) | 3 (`1K_C2_wall`, `1K_C4_decode`, `1K_C4_wall`) | `NOT_QUALIFIED` | `kSlower` |

---

## 1. `bonsai-27b-q1_0` (`n=3`, `llmp_greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `230937bea14f9e2ab3722375a0f0bc37feb33fc929565d523bab8a1549b7a5b0`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/prism-ml/Bonsai-27B-gguf@f10afb35/Bonsai-27B-Q1_0.gguf`

| Cell | Phase | Native (`llmp-runtime`) | PrismML `llama.cpp` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8K_prefill` (tok/s) | prefill | `1219.77..1236.07` | `1164.10..1182.07` | **`1.0440×`** `[1.0377, 1.0502]` | 0.0048 | `faster` |
| `8K_decode` (tok/s) | decode | `44.79..45.27` | `45.17..45.37` | `0.9937×` `[0.9920, 0.9955]` | 0.0014 | `slower` |
| `1K_C1_decode` (tok/s) | decode | `49.25..49.98` | `48.85..50.90` | `0.9902×` `[0.9523, 1.0295]` | 0.0278 | `unresolved` |
| `1K_C1_wall` (s) | wall | `3.47..3.51` | `3.48..3.58` | `1.0072×` `[0.9781, 1.0370]` | 0.0207 | `unresolved` |
| `1K_C2_decode` (tok/s) | decode | `80.44..81.71` | `77.68..78.30` | **`1.0415×`** `[1.0285, 1.0547]` | 0.0100 | `faster` |
| `1K_C2_wall` (s) | wall | `4.89..4.94` | `5.06..5.08` | **`1.0344×`** `[1.0235, 1.0455]` | 0.0083 | `faster` |
| `1K_C4_decode` (tok/s) | decode | `130.50..130.76` | `110.93..116.44` | **`1.1405×`** `[1.0668, 1.2192]` | 0.0535 | `faster` |
| `1K_C4_wall` (s) | wall | `7.36..7.37` | `8.11..8.34` | **`1.1112×`** `[1.0679, 1.1563]` | 0.0318 | `faster` |

- **Block ratios (`b0, b1, b2`):** `8K_prefill` `[1.0459, 1.0411, 1.0449]`, `8K_decode` `[0.9945, 0.9936, 0.9931]`, `1K_C1_decode` `[0.9820, 0.9805, 1.0083]`, `1K_C1_wall` `[1.0002, 1.0005, 1.0209]`, `1K_C2_decode` `[1.0455, 1.0355, 1.0435]`, `1K_C2_wall` `[1.0378, 1.0295, 1.0361]`, `1K_C4_decode` `[1.1230, 1.1229, 1.1764]`, `1K_C4_wall` `[1.1019, 1.1002, 1.1319]`.

---

## 2. `ternary-bonsai-27b-pq2_0` (`n=3`, `llmp_greedy_ok=true`, `cache_n_violations=0`)

- **Artifact:** `3fc0288562cfa318c524ad554fb7cd11c59837d65713b4727827cf3496c0e63f`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/prism-ml/Ternary-Bonsai-27B-gguf@86e89f34/Ternary-Bonsai-27B-PQ2_0.gguf`

| Cell | Phase | Native (`llmp-runtime`) | PrismML `llama.cpp` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8K_prefill` (tok/s) | prefill | `1097.27..1114.42` | `1088.29..1096.53` | **`1.0173×`** `[1.0112, 1.0235]` | 0.0049 | `faster` |
| `8K_decode` (tok/s) | decode | `26.27..27.06` | `27.88..28.57` | `0.9495×` `[0.9350, 0.9642]` | 0.0102 | `slower` |
| `1K_C1_decode` (tok/s) | decode | `28.78..29.05` | `30.22..30.97` | `0.9431×` `[0.9232, 0.9634]` | 0.0146 | `slower` |
| `1K_C1_wall` (s) | wall | `5.49..5.51` | `5.15..5.25` | `0.9446×` `[0.9265, 0.9630]` | 0.0143 | `slower` |
| `1K_C2_decode` (tok/s) | decode | `52.41..52.48` | `49.75..51.03` | **`1.0382×`** `[1.0050, 1.0724]` | 0.0253 | `faster` |
| `1K_C2_wall` (s) | wall | `6.98..7.00` | `6.91..7.04` | `0.9965×` `[0.9745, 1.0190]` | 0.0160 | `unresolved` |
| `1K_C4_decode` (tok/s) | decode | `91.33..91.72` | `85.36..89.00` | `1.0460×` `[0.9856, 1.1102]` | 0.0483 | `unresolved` |
| `1K_C4_wall` (s) | wall | `9.72..9.74` | `9.73..10.06` | `1.0131×` `[0.9697, 1.0583]` | 0.0333 | `unresolved` |

- **Block ratios (`b0, b1, b2`):** `8K_prefill` `[1.0175, 1.0148, 1.0197]`, `8K_decode` `[0.9428, 0.9528, 0.9530]`, `1K_C1_decode` `[0.9379, 0.9389, 0.9525]`, `1K_C1_wall` `[0.9385, 0.9426, 0.9528]`, `1K_C2_decode` `[1.0285, 1.0324, 1.0538]`, `1K_C2_wall` `[0.9909, 0.9919, 1.0069]`, `1K_C4_decode` `[1.0380, 1.0262, 1.0745]`, `1K_C4_wall` `[1.0055, 1.0004, 1.0336]`.
