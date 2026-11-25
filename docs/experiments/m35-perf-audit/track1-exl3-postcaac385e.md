<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Gemma 4 EXL3 D-142 Qualification (`caac385e`)

**Date:** 2026-11-25  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build from `caac385e`, binary sha256 `26255e0df78406f13b3f9cae2297634613918ac3a1ed23ac80fd619d6cc1097e`)  
**Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`)  
**Jobs:**
- `track1-exl3-postcaac-6` (`--gpu` exclusive, `gemma-4-31b-it-exl3-4.00bpw`, `n=5`): `/home/pmeenan/.local/share/llmp/jobs/track1-exl3-postcaac-6/log`
- `track1-exl3-postcaac-7` (`--gpu` exclusive, `gemma-4-26b-a4b-it-exl3-2.54bpw` and `-4.10bpw`, `n=3`, `rc 0`): `/home/pmeenan/.local/share/llmp/jobs/track1-exl3-postcaac-7/log`

## Protocol & Controls (D-142)

- **Matched geometries:** `8k_c1` (`depth=8192`, `gen=128`, `conc=1`, `context=12288` native / `Cache(max_num_tokens=40960)` ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=8192` native / `max_batch_size=4` ref).
- **Interleaved ABBA:** `A -> B` on even blocks, `B -> A` on odd blocks; `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm (`A` and `B`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting).

## Summary Verdict

| Model | Job ID | Blocks | `greedy_ok` | Cells `faster` | `slower` | `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `gemma-4-31b-it-exl3-4.00bpw` | `track1-exl3-postcaac-6` | 5 | `true` (5/5) | 7/9 | 0 | 2 (`8k_c1_decode`, `1k_c4_decode`) | `NOT_QUALIFIED` | `kUnresolved` |
| `gemma-4-26b-a4b-it-exl3-2.54bpw` | `track1-exl3-postcaac-7` | 3 | `false` (C2/C4, 3/3) | 7/9 | 1 (`1k_c4_decode`) | 1 (`1k_c2_decode`) | `NOT_QUALIFIED` | `kSlower` |
| `gemma-4-26b-a4b-it-exl3-4.10bpw` | `track1-exl3-postcaac-7` | 3 | `false` (C2/C4, 3/3) | 7/9 | 0 | 2 (`1k_c2_decode`, `1k_c4_decode`) | `NOT_QUALIFIED` | `kUnresolved` |

---

## 1. `gemma-4-31b-it-exl3-4.00bpw` (`n=5`, `greedy_ok=true`)

- **Artifact:** `1ec9e596c117d62129a7cf6189221adfa19d3a868d57845d0f8a4f8a84dd244b`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `959.54 [953.32..971.35]` | `355.05 [342.65..372.35]` | **`2.6834×`** `[2.5718, 2.7999]` | 0.2400 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `12.36 [12.33..12.41]` | `12.34 [12.32..12.34]` | `1.0030×` `[0.9997, 1.0063]` | 0.0067 | `unresolved` |
| `8k_c1_wall` (s) | wall | `18.82 [18.66..18.89]` | `33.37 [32.30..34.20]` | **`1.7660×`** `[1.7158, 1.8176]` | 0.1079 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `13.11 [13.06..13.12]` | `12.73 [12.72..12.74]` | **`1.0292×`** `[1.0268, 1.0317]` | 0.0047 | `faster` |
| `1k_c1_wall` (s) | wall | `12.40 [12.38..12.43]` | `17.00 [16.88..17.59]` | **`1.3757×`** `[1.3485, 1.4034]` | 0.0544 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `24.73 [24.71..24.77]` | `23.91 [23.88..23.94]` | **`1.0346×`** `[1.0332, 1.0361]` | 0.0032 | `faster` |
| `1k_c2_wall` (s) | wall | `14.20 [14.18..14.22]` | `19.58 [19.00..20.27]` | **`1.3803×`** `[1.3419, 1.4198]` | 0.0880 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `44.61 [44.49..44.71]` | `44.17 [42.31..44.36]` | `1.0175×` `[0.9935, 1.0420]` | 0.0460 | `unresolved` |
| `1k_c4_wall` (s) | wall | `17.30 [17.25..17.31]` | `18.81 [18.75..19.36]` | **`1.0950×`** `[1.0770, 1.1132]` | 0.0363 | `faster` |

---

## 2. `gemma-4-26b-a4b-it-exl3-2.54bpw` (`n=3`, `greedy_ok=false` at C2/C4)

- **Artifact:** `ccb6dc6571fa4a7811bc964a0f3ebfc28355d17a0d6a09de3d62aba23e5de734`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-26B-A4B-it-exl3@5b468457d26d607826eade1abd086dc9119000f2`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `3161.12 [3132.47..3168.69]` | `1517.72 [1453.84..1573.50]` | **`2.0829×`** `[1.9092, 2.2724]` | 0.1456 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `70.93 [70.78..71.20]` | `68.68 [67.68..68.78]` | **`1.0378×`** `[1.0144, 1.0618]` | 0.0190 | `faster` |
| `8k_c1_wall` (s) | wall | `4.39 [4.37..4.41]` | `7.25 [7.05..7.51]` | **`1.6567×`** `[1.5406, 1.7816]` | 0.0968 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `83.47 [83.04..84.15]` | `71.99 [71.97..72.05]` | **`1.1604×`** `[1.1413, 1.1799]` | 0.0152 | `faster` |
| `1k_c1_wall` (s) | wall | `2.04 [2.03..2.06]` | `3.37 [3.33..3.40]` | **`1.6454×`** `[1.6261, 1.6649]` | 0.0150 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `114.59 [114.36..115.05]` | `116.34 [113.91..116.40]` | `0.9924×` `[0.9677, 1.0178]` | 0.0190 | `unresolved` |
| `1k_c2_wall` (s) | wall | `3.10 [3.09..3.11]` | `5.36 [4.94..5.39]` | **`1.6866×`** `[1.4803, 1.9218]` | 0.1569 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `172.42 [172.03..173.14]` | `177.99 [177.81..178.01]` | `0.9696×` `[0.9604, 0.9789]` | 0.0072 | `slower` |
| `1k_c4_wall` (s) | wall | `4.44 [4.43..4.45]` | `9.48 [8.84..9.49]` | **`2.0875×`** `[1.9000, 2.2934]` | 0.1377 | `faster` |

---

## 3. `gemma-4-26b-a4b-it-exl3-4.10bpw` (`n=3`, `greedy_ok=false` at C2/C4)

- **Artifact:** `02f3dbc73236115bd195f6e5e993c8f6f73cf2bbd98191b87ad65e00306f5feb`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-26B-A4B-it-exl3@7102602329b793263e5490c7a575d5364e6052cb`

| Cell | Phase | Native (`llmp-runtime`) | ExLlamaV3 `v1.6.6` | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `3061.29 [3056.83..3064.04]` | `1525.57 [1499.28..1645.19]` | **`1.9678×`** `[1.7356, 2.2310]` | 0.1856 | `faster` |
| `8k_c1_decode` (tok/s) | decode | `61.58 [61.18..61.64]` | `59.13 [58.99..59.28]` | **`1.0394×`** `[1.0279, 1.0510]` | 0.0093 | `faster` |
| `8k_c1_wall` (s) | wall | `4.74 [4.74..4.75]` | `7.52 [7.12..7.62]` | **`1.5636×`** `[1.4315, 1.7079]` | 0.1059 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `70.42 [70.31..70.98]` | `61.48 [61.46..61.71]` | **`1.1466×`** `[1.1383, 1.1549]` | 0.0065 | `faster` |
| `1k_c1_wall` (s) | wall | `2.36 [2.34..2.36]` | `3.67 [3.50..3.70]` | **`1.5391×`** `[1.4421, 1.6427]` | 0.0764 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `99.38 [99.17..99.59]` | `98.92 [98.48..99.02]` | `1.0058×` `[0.9935, 1.0183]` | 0.0098 | `unresolved` |
| `1k_c2_wall` (s) | wall | `3.48 [3.47..3.48]` | `5.73 [5.42..5.83]` | **`1.6277×`** `[1.4778, 1.7929]` | 0.1220 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `150.35 [148.69..150.38]` | `150.90 [150.89..152.35]` | `0.9896×` `[0.9745, 1.0050]` | 0.0113 | `unresolved` |
| `1k_c4_wall` (s) | wall | `4.94 [4.94..4.96]` | `9.81 [9.77..10.00]` | **`1.9939×`** `[1.9296, 2.0603]` | 0.0461 | `faster` |
