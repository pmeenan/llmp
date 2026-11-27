<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2L/2M/2O Qualification: `muse-glimmer-30b-q4_k_m` & `gemma-4-26b-a4b-it-exl3-4.10bpw`

- **Date:** 2026-11-27
- **Commit:** `b5e452b3` (`main`, including Track 2L `VecQMmaKernel` + PDL chain, Track 2M 3-stage `D=512`/`D=256` Split-K attention, Track 2O `0015-llmp-moe-coop-gb10-wide-l2-barrier.patch`)
- **Host:** `spark` (NVIDIA DGX Spark, GB10 `sm_121`)
- **Jobs:** `t1-muse-g426-b5e452b3` (`muse-glimmer-30b-q4_k_m`), `t1-g426-b5e452b3` (`gemma-4-26b-a4b-it-exl3-4.10bpw`)
- **Policy:** D-142 (`--equiv-bound 0.01`, `n=4` interleaved blocks, `>= 1.000×` or 1% standard parity bound with `ci_high >= 1.000` and 95% one-sided LB `>= 0.990×`; `greedy_ok` diagnostic-only per `5ca35d57`).

## 1. `muse-glimmer-30b-q4_k_m` vs `llama.cpp v1.0.0` (`QUALIFIED`)

- **Mode:** `dual`, `split_phases=true`, `blocks=4/4`, `greedy_ok=true`, `cache_n_violations=0`
- **Verdict:** **`QUALIFIED`** (`7 faster`, `1 parity`, `0 slower`, `0 unresolved`)

| Cell | Required | Status | Ratio | 95% CI | 1-Sided 95% LB | llmp mean | ref mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `prefill_8k` | yes | `faster` | `1.1009×` | `[1.0964, 1.1053]` | `1.0976×` | `1120.06 tok/s` | `1017.44 tok/s` |
| `decode_8k` | yes | `faster` | `1.0172×` | `[1.0148, 1.0196]` | `1.0155×` | `12.79 tok/s` | `12.57 tok/s` |
| `c1_decode` | yes | `faster` | `1.0296×` | `[1.0251, 1.0342]` | `1.0263×` | `12.88 tok/s` | `12.51 tok/s` |
| `c2_decode` | yes | `parity` | `1.0038×` | `[0.9897, 1.0180]` | `0.9934×` | `26.20 tok/s` | `26.10 tok/s` |
| `c4_decode` | yes | `faster` | `1.0457×` | `[1.0291, 1.0625]` | `1.0334×` | `51.95 tok/s` | `49.69 tok/s` |
| `c1_wall_tok_s` | no | `faster` | `1.0424×` | `[1.0383, 1.0465]` | `1.0393×` | `11.89 tok/s` | `11.40 tok/s` |
| `c2_wall_tok_s` | no | `faster` | `1.0267×` | `[1.0178, 1.0357]` | `1.0201×` | `22.23 tok/s` | `21.66 tok/s` |
| `c4_wall_tok_s` | no | `faster` | `1.0706×` | `[1.0635, 1.0778]` | `1.0653×` | `38.17 tok/s` | `35.66 tok/s` |

## 2. `gemma-4-26b-a4b-it-exl3-4.10bpw` vs `ExLlamaV3 v1.6.6` (`QUALIFIED`)

- **Mode:** `abba` (`--equiv-bound 0.01`, `--ignore-eos`), `blocks=4/4`
- **Verdict:** **`QUALIFIED`** (`9/9 faster`, `0 slower`, `0 unresolved`)

| Cell | Required | Status | Ratio | 95% CI | 1-Sided 95% LB |
| --- | --- | --- | --- | --- | --- |
| `8k_c1_prefill` | yes | `faster` | `2.1013×` | `[1.9020, 2.3214]` | `1.9520×` |
| `8k_c1_decode` | yes | `faster` | `1.1070×` | `[1.0962, 1.1179]` | `1.0990×` |
| `8k_c1_wall` | no | `faster` | `1.6851×` | `[1.5671, 1.8120]` | `1.5970×` |
| `1k_c1_decode` | yes | `faster` | `1.1971×` | `[1.1740, 1.2206]` | `1.1800×` |
| `1k_c1_wall` | no | `faster` | `1.6827×` | `[1.6086, 1.7602]` | `1.6276×` |
| `1k_c2_decode` | yes | `faster` | `1.0361×` | `[1.0269, 1.0453]` | `1.0293×` |
| `1k_c2_wall` | no | `faster` | `1.7605×` | `[1.6728, 1.8528]` | `1.6952×` |
| `1k_c4_decode` | yes | `faster` | `1.0227×` | `[1.0093, 1.0364]` | `1.0128×` |
| `1k_c4_wall` | no | `faster` | `2.1837×` | `[2.0923, 2.2791]` | `2.1157×` |
