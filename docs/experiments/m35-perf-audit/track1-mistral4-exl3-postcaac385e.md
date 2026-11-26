<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Mistral Small 4 119B EXL3 D-142 Qualification (`2.03`, `3.03`, `4.03 bpw`) Post-`caac385e`/`706879cb`

**Date:** 2026-11-26  
**Hosts:** `spark` (`spark-c4e2`, `2.03 bpw`, KVB-split `c6936380`) and `spark-b` (`spark-56f5`, `3.03 bpw` `40f14dee` & `4.03 bpw` `b322f515`, NVIDIA DGX Spark GB10, `sm_121`, Ubuntu 24.04.5, NVIDIA 580.178.04)  
**Candidate:** `llmp-runtime` (prebuilt `cross` binary from `6dc2dc93`, identical C++/CUDA runtime code to HEAD `045deed91fbfeca90fb8eefe73d29645427aeb2d`; `sha256: e2cd54dca31b24955ad446042864eea9b7cf6bf2e236e9b88fd8fbfdbfd67f1d`)  
**Reference:** ExLlamaV3 `v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`)  
**Jobs (`--gpu` exclusive, `n=4` interleaved ABBA blocks per model, `rc 0`):**
- `spark`: `track1-mistral4-2bpw-4` — `/home/pmeenan/.local/share/llmp/jobs/track1-mistral4-2bpw-4/log`
- `spark-b`: `track1-mistral4-34bpw-3` — `/home/pmeenan/.local/share/llmp/jobs/track1-mistral4-34bpw-3/log`

## Protocol & Controls (D-142)

- **Matched geometries:** `8k_c1` (`depth=8192`, `gen=128`, `conc=1`, `context=12288` native / `Cache(max_num_tokens=40960)` F16 K/V ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=12288` native / `max_batch_size=4` ref, `ignore_eos=true` / `stop_conditions=[]`).
- **Disjoint reference windows:** ExLlamaV3 `v1.6.6` uses disjoint prompt offsets per cell (`8k_c1`, `1k_c1`, `1k_c2`, `1k_c4`) and per block so automatic prefix caching never carries across cells.
- **Interleaved ABBA (swap mode):** `A -> B` on even blocks (`0`, `2`), `B -> A` on odd blocks (`1`, `3`); `sudo -n /usr/local/sbin/llmp-drop-caches` executed before every arm (`A` and `B`).
- **Gate evaluation:** `tools/parity_gate.py` (95% two-sided Student-t CI; no offsetting across phases, depths, or concurrencies).

## Summary Verdict

| Model | Host / Job ID | Blocks | `greedy_ok` | Cells `faster` | `slower` | `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `mistral-small-4-119b-exl3-2.03bpw` | `spark` / `track1-mistral4-2bpw-4` | 4 | `true` (4/4) | 1/9 (`1k_c1_decode`) | 1 (`1k_c4_wall`) | 7 | `NOT_QUALIFIED` | `kSlower` |
| `mistral-small-4-119b-exl3-3.03bpw` | `spark-b` / `track1-mistral4-34bpw-3` | 4 | `true` (4/4) | 6/9 | 1 (`1k_c4_wall`) | 2 (`8k_c1_prefill`, `1k_c4_decode`) | `NOT_QUALIFIED` | `kSlower` |
| `mistral-small-4-119b-exl3-4.03bpw` | `spark-b` / `track1-mistral4-34bpw-3` | 4 | `true` (4/4) | 6/9 | 1 (`1k_c4_wall`) | 2 (`8k_c1_prefill`, `1k_c4_decode`) | `NOT_QUALIFIED` | `kSlower` |

---

## 1. `mistral-small-4-119b-exl3-2.03bpw` (`spark`, `n=4`, `greedy_ok=true`)

- **Artifact:** `c69363808aaee0202d1483bf47f35440e1abd50bff0fa40ed28ddfb3ae5fcc9c`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@2a11afcd95023bbe7e840cfe9978e85d6526c6d1`

| Cell | Phase | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 `v1.6.6` (mean ± std) | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `2273.85 ± 13.79` `[2262.14..2289.39]` | `2278.34 ± 7.34` `[2271.19..2287.95]` | `0.9980×` `[0.9931, 1.0030]` | 0.0061 | `unresolved` |
| `8k_c1_decode` (tok/s) | decode | `56.16 ± 1.44` `[54.00..56.89]` | `54.02 ± 0.04` `[53.99..54.07]` | `1.0394×` `[0.9962, 1.0845]` | 0.0550 | `unresolved` |
| `8k_c1_wall` (s) | wall | `5.87 ± 0.07` `[5.81..5.97]` | `5.95 ± 0.01` `[5.93..5.96]` | `1.0139×` `[0.9958, 1.0324]` | 0.0239 | `unresolved` |
| `1k_c1_decode` (tok/s) | decode | `63.03 ± 0.39` `[62.46..63.32]` | `57.70 ± 0.06` `[57.62..57.76]` | **`1.0923×`** `[1.0800, 1.1048]` | 0.0166 | `faster` |
| `1k_c1_wall` (s) | wall | `2.68 ± 0.04` `[2.66..2.74]` | `2.72 ± 0.00` `[2.72..2.72]` | `1.0139×` `[0.9883, 1.0402]` | 0.0345 | `unresolved` |
| `1k_c2_decode` (tok/s) | decode | `88.79 ± 1.26` `[86.92..89.66]` | `87.87 ± 0.24` `[87.52..88.05]` | `1.0104×` `[0.9875, 1.0339]` | 0.0308 | `unresolved` |
| `1k_c2_wall` (s) | wall | `3.98 ± 0.05` `[3.95..4.06]` | `3.91 ± 0.01` `[3.90..3.93]` | `0.9824×` `[0.9616, 1.0036]` | 0.0284 | `unresolved` |
| `1k_c4_decode` (tok/s) | decode | `124.04 ± 2.23` `[120.84..125.91]` | `124.74 ± 0.93` `[123.42..125.56]` | `0.9943×` `[0.9607, 1.0290]` | 0.0517 | `unresolved` |
| `1k_c4_wall` (s) | wall | `6.34 ± 0.09` `[6.28..6.47]` | `6.10 ± 0.04` `[6.07..6.16]` | `0.9619×` `[0.9358, 0.9886]` | 0.0395 | `slower` |

---

## 2. `mistral-small-4-119b-exl3-3.03bpw` (`spark-b`, `n=4`, `greedy_ok=true`)

- **Artifact:** `40f14dee2157cbb9c13715a5f804380d2197d9e715fe3b0338a4fdaba0adf82a`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@0c2fc726b6be9359236c75eed71eda97ddc2a156`

| Cell | Phase | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 `v1.6.6` (mean ± std) | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `2158.65 ± 9.56` `[2149.04..2167.09]` | `2153.57 ± 7.52` `[2144.29..2162.36]` | `1.0024×` `[0.9934, 1.0114]` | 0.0122 | `unresolved` |
| `8k_c1_decode` (tok/s) | decode | `47.87 ± 0.17` `[47.63..48.01]` | `44.01 ± 0.10` `[43.87..44.10]` | **`1.0877×`** `[1.0851, 1.0904]` | 0.0039 | `faster` |
| `8k_c1_wall` (s) | wall | `6.45 ± 0.03` `[6.43..6.48]` | `6.69 ± 0.01` `[6.67..6.70]` | **`1.0375×`** `[1.0316, 1.0434]` | 0.0079 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `52.49 ± 0.20` `[52.25..52.70]` | `46.51 ± 0.03` `[46.49..46.55]` | **`1.1284×`** `[1.1215, 1.1353]` | 0.0091 | `faster` |
| `1k_c1_wall` (s) | wall | `3.11 ± 0.01` `[3.10..3.13]` | `3.29 ± 0.00` `[3.28..3.29]` | **`1.0567×`** `[1.0533, 1.0600]` | 0.0050 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `72.64 ± 0.31` `[72.32..72.94]` | `69.47 ± 0.25` `[69.25..69.82]` | **`1.0457×`** `[1.0395, 1.0520]` | 0.0085 | `faster` |
| `1k_c2_wall` (s) | wall | `4.69 ± 0.02` `[4.68..4.72]` | `4.76 ± 0.02` `[4.73..4.77]` | **`1.0131×`** `[1.0058, 1.0205]` | 0.0102 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `97.60 ± 0.40` `[97.14..98.10]` | `96.88 ± 0.55` `[96.41..97.64]` | `1.0075×` `[0.9953, 1.0199]` | 0.0188 | `unresolved` |
| `1k_c4_wall` (s) | wall | `7.62 ± 0.02` `[7.60..7.64]` | `7.43 ± 0.03` `[7.39..7.46]` | `0.9750×` `[0.9671, 0.9830]` | 0.0114 | `slower` |

---

## 3. `mistral-small-4-119b-exl3-4.03bpw` (`spark-b`, `n=4`, `greedy_ok=true`)

- **Artifact:** `b322f5150775538ddd9b4a356b294830195b5f4cdf41344f2450cfaf0b1a6e93`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/Mistral-Small-4-119B-2603-exl3@1aabb209e7961258acea420e9e62b45c5bb80351`

| Cell | Phase | Native (`llmp-runtime`, mean ± std) | ExLlamaV3 `v1.6.6` (mean ± std) | Ratio (95% CI) | Spread | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | `2089.39 ± 11.24` `[2078.69..2100.80]` | `2080.26 ± 13.35` `[2063.55..2093.37]` | `1.0044×` `[0.9881, 1.0210]` | 0.0251 | `unresolved` |
| `8k_c1_decode` (tok/s) | decode | `44.25 ± 0.09` `[44.12..44.32]` | `41.67 ± 0.03` `[41.64..41.70]` | **`1.0619×`** `[1.0590, 1.0649]` | 0.0041 | `faster` |
| `8k_c1_wall` (s) | wall | `6.79 ± 0.02` `[6.77..6.81]` | `6.99 ± 0.03` `[6.96..7.02]` | **`1.0287×`** `[1.0190, 1.0385]` | 0.0148 | `faster` |
| `1k_c1_decode` (tok/s) | decode | `48.39 ± 0.19` `[48.18..48.59]` | `43.84 ± 0.02` `[43.82..43.85]` | **`1.1038×`** `[1.0964, 1.1114]` | 0.0101 | `faster` |
| `1k_c1_wall` (s) | wall | `3.36 ± 0.00` `[3.35..3.36]` | `3.49 ± 0.00` `[3.49..3.49]` | **`1.0393×`** `[1.0361, 1.0425]` | 0.0047 | `faster` |
| `1k_c2_decode` (tok/s) | decode | `66.14 ± 0.18` `[65.92..66.37]` | `63.58 ± 0.14` `[63.38..63.70]` | **`1.0404×`** `[1.0352, 1.0455]` | 0.0065 | `faster` |
| `1k_c2_wall` (s) | wall | `5.10 ± 0.01` `[5.08..5.11]` | `5.15 ± 0.01` `[5.15..5.16]` | **`1.0101×`** `[1.0074, 1.0129]` | 0.0037 | `faster` |
| `1k_c4_decode` (tok/s) | decode | `87.41 ± 0.46` `[86.95..87.83]` | `86.33 ± 0.91` `[84.97..86.89]` | `1.0126×` `[0.9895, 1.0363]` | 0.0317 | `unresolved` |
| `1k_c4_wall` (s) | wall | `8.34 ± 0.03` `[8.30..8.38]` | `8.18 ± 0.07` `[8.14..8.28]` | `0.9808×` `[0.9655, 0.9964]` | 0.0214 | `slower` |

---

## Delta vs Prior Baseline ([F8-EXL3-SPEED](../m35-f8-exl3-speed/README.md))

- `8k_c1_prefill` improved from `0.979–0.982×` to `0.9980–1.0044×` (`unresolved` near `1.000×`).
- Single-stream and `C2` decode improved substantially (`8k_c1_decode`: `1.007–1.045× -> 1.0394–1.0877×`; `1k_c1_decode`: `1.024–1.069× -> 1.0923–1.1284×`; `1k_c2_decode`: `0.991–1.025× -> 1.0104–1.0457×`).
- All three bit rates remain `kSlower` in `src/runtime/approvals.cc` because `1k_c4_wall` is reproducibly slower (`0.9619×`, `0.9750×`, `0.9808×`), `8k_c1_prefill` and `1k_c4_decode` are `unresolved` on all three rates, and `2.03 bpw` `8k_c1_decode`/`1k_c2_decode` are `unresolved`.
