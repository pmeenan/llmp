<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Qwen3.8-27B EXL3 D-142 Qualification (`1a3820e9`)

**Date:** 2026-11-25  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build from `1a3820e9`, includes `caac385e` and `b4ac6cda`, binary sha256 `fc2a6fdbbb4b40ee1ec3153406f0de9773223bab28ce9ffaa7170f15b665a1ba`)  
**Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`)  
**Job:** `track1-qwen38-exl3-abba5` (folded `--gpu` exclusive, `n=3` per model, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/track1-qwen38-exl3-abba5/log`

## Protocol & Controls (D-142)

- **Matched geometries:** `8k_c1` (`depth=8192`, `gen=128`, `conc=1`, `context=12288` native / `Cache(max_num_tokens=40960)` ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=8192` native / `max_batch_size=4` ref).
- **Interleaved ABBA:** `A -> B` on even blocks (`0`, `2`), `B -> A` on odd block (`1`); `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm (`A` and `B`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting).

## Summary Verdict

| Model | Job ID | Blocks | `greedy_ok` | Cells `faster` | `slower` | `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `qwen3.8-27b-exl3-4.0bpw` | `track1-qwen38-exl3-abba5` | 3 | `true` (3/3) | 6/9 | 2 (`8k_c1_decode`, `1k_c4_decode`) | 1 (`1k_c1_decode`) | `NOT_QUALIFIED` | `kSlower` |
| `qwen3.8-27b-exl3-3.0bpw` | `track1-qwen38-exl3-abba5` | 3 | `true` (3/3) | 8/9 | 1 (`1k_c4_decode`) | 0 | `NOT_QUALIFIED` | `kSlower` |

---

## 1. `qwen3.8-27b-exl3-4.0bpw` (`n=3`, `greedy_ok=true`)

- **Artifact:** `132ed6a07837672c1f415cbf64cb3c155f801afcbcc2cad7fbeb0f15cdf04b55`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Qwen3.8-27B-exl3@113cf7ab958054860e43fb7f3063b1af19171095`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `1210.11 [1200.05..1219.76]` | `1015.50 [1015.20..1020.21]` | **`1.1898×`** `[1.1720, 1.2078]` | 0.0139 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `15.19 [15.18..15.24]` | `15.38 [15.38..15.40]` | `0.9882×` `[0.9854, 0.9909]` | 0.0021 | `slower` |
| `8k_c1_wall` (s) | wall | `15.13 [15.05..15.19]` | `16.32 [16.28..16.33]` | **`1.0784×`** `[1.0699, 1.0869]` | 0.0067 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `15.84 [15.84..15.89]` | `15.87 [15.84..15.88]` | `0.9996×` `[0.9946, 1.0047]` | 0.0039 | `unresolved` |
| `1k_c1_wall` (s) | wall | `9.26 [9.23..9.27]` | `9.55 [9.54..9.56]` | **`1.0321×`** `[1.0268, 1.0373]` | 0.0041 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `30.03 [29.97..30.05]` | `29.74 [29.65..29.76]` | **`1.0101×`** `[1.0082, 1.0120]` | 0.0015 | `faster` |
| `1k_c2_wall` (s) | wall | `10.56 [10.54..10.58]` | `11.57 [11.57..11.60]` | **`1.0964×`** `[1.0898, 1.1030]` | 0.0047 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `56.41 [56.36..56.53]` | `59.08 [58.64..59.22]` | `0.9568×` `[0.9460, 0.9678]` | 0.0088 | `slower` |
| `1k_c4_wall` (s) | wall | `12.97 [12.96..12.98]` | `14.60 [14.58..14.71]` | **`1.1281×`** `[1.1162, 1.1401]` | 0.0095 | `faster` |

---

## 2. `qwen3.8-27b-exl3-3.0bpw` (`n=3`, `greedy_ok=true`)

- **Artifact:** `1eb70d532733d9bdd1f5f36ba9ff2a7023b1302b4ca907a2fc9095f307cceab8`
- **Checkpoint:** `/home/pmeenan/.local/share/llmp/models/turboderp/Qwen3.8-27B-exl3@86b95530` (staged copy of `turboderp/Qwen3.8-27B-exl3@86b95530f9d365d90dd24d01a997a8de0cdf6c55`)

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `1205.83 [1201.39..1208.45]` | `1012.82 [993.79..1016.80]` | **`1.1959×`** `[1.1592, 1.2338]` | 0.0272 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `18.75 [18.74..18.77]` | `16.98 [16.85..16.99]` | **`1.1071×`** `[1.0918, 1.1227]` | 0.0108 | `faster` |
| `8k_c1_wall` (s) | wall | `13.56 [13.56..13.59]` | `15.56 [15.54..15.78]` | **`1.1516×`** `[1.1255, 1.1783]` | 0.0190 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `19.89 [19.88..19.94]` | `17.55 [17.54..17.58]` | **`1.1335×`** `[1.1266, 1.1405]` | 0.0054 | `faster` |
| `1k_c1_wall` (s) | wall | `7.62 [7.61..7.62]` | `8.75 [8.74..8.78]` | **`1.1496×`** `[1.1392, 1.1602]` | 0.0079 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `36.86 [36.76..37.12]` | `34.01 [33.68..34.09]` | **`1.0881×`** `[1.0668, 1.1097]` | 0.0162 | `faster` |
| `1k_c2_wall` (s) | wall | `8.97 [8.94..8.99]` | `10.44 [10.43..10.54]` | **`1.1678×`** `[1.1506, 1.1853]` | 0.0140 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `68.81 [68.74..68.93]` | `73.50 [73.34..73.73]` | `0.9361×` `[0.9278, 0.9444]` | 0.0065 | `slower` |
| `1k_c4_wall` (s) | wall | `11.32 [11.32..11.35]` | `12.82 [12.77..12.84]` | **`1.1308×`** `[1.1227, 1.1389]` | 0.0062 | `faster` |
