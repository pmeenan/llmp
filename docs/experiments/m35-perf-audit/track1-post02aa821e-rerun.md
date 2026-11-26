<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1 Post-`02aa821e` D-142 Quick Rerun (`gemma-3-4b-it-qat-q4_0`, `gemma-4-31b-it-exl3-2.00bpw`, `gemma-4-12b-it-q4_k_m`)

Date: 2026-11-26  
HEAD SHA: `02aa821e` (post-`58ccfaaa` / `a44e4f08` / `c95db3ce`, `--equiv-bound 0.01`, `greedy_ok` diagnostic-only)  
Candidate binary: `main` `02aa821e` `cross` AArch64 `/tmp/llmp-main/02aa821e/llmp-runtime` (`sha256` `cc34c2f766a8583da7c810c42cd8b74fec1177d5141a51fe9270393311a19973`)

## Summary Verdict

| Model | Reference | Job ID (Host) | Blocks | `greedy_ok` | `cache_n_violations` | Result | D-142 Verdict (`--equiv-bound 0.01`) | `approvals.cc` Status |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| `gemma-3-4b-it-qat-q4_0` | `llama.cpp v1.0.0` | `t1-02aa821e-sparkb` (`spark-b`) | 5/5 | `true` | 0 | 8/8 `faster` | **`QUALIFIED`** | `kQualified` (was `kUnresolved`) |
| `gemma-4-31b-it-exl3-2.00bpw` | `ExLlamaV3 v1.6.6` | `t1-02aa821e-sparkb-exl3` (`spark-b`) | 4/4 | `true` | 0 | 8/9 `faster`, 1 `unresolved` (`8k_c1_decode`) | `NOT_QUALIFIED` | `kUnresolved` (was `kSlower`) |
| `gemma-4-12b-it-q4_k_m` | `llama.cpp v1.0.0` | `t1-02aa821e-spark` (`spark`) | 1/4 | `false` (diag) | 0 | `early_stop_block1` (`c4_decode` `0.9263× < 0.96×`) | `NOT_QUALIFIED` | `kUnresolved` (unchanged) |

---

## 1. `gemma-3-4b-it-qat-q4_0` vs `llama.cpp v1.0.0` — **`QUALIFIED`** (`n=5/5`)

- **Job:** `spark-b` (`spark-56f5`), `--gpu` exclusive `t1-02aa821e-sparkb` (ticket `4509`, log `/home/pmeenan/.local/share/llmp/jobs/t1-02aa821e-sparkb/log`).
- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25` (`2.35 GiB`).
- **Protocol:** `tools/fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96 --ignore-eos --equiv-bound 0.01`.
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`, `early_stopped=false`.

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `prefill_8k` | prefill | 6715.73 ± 54.44 | 6443.44 ± 50.80 | **1.0423×** | [1.0325, 1.0521] | 1.0348× | 0.0210 | `faster` |
| `decode_8k` | decode | 496.18 ± 60.41 | 69.43 ± 0.55 | **7.1048×** | [6.3813, 7.9103] | 6.5424× | 1.4982 | `faster` |
| `c1_decode` | decode | 132.06 ± 1.04 | 69.94 ± 0.60 | **1.8882×** | [1.8682, 1.9084] | 1.8728× | 0.0382 | `faster` |
| `c2_decode` | decode | 165.12 ± 18.04 | 119.95 ± 1.29 | **1.3691×** | [1.2606, 1.4869] | 1.2850× | 0.2268 | `faster` |
| `c4_decode` | decode | 209.58 ± 6.10 | 198.37 ± 2.51 | **1.0562×** | [1.0186, 1.0951] | 1.0272× | 0.0776 | `faster` |
| `c1_wall_tok_s` | wall | 114.29 ± 0.76 | 63.18 ± 0.47 | **1.8091×** | [1.7959, 1.8223] | 1.7989× | 0.0237 | `faster` |
| `c2_wall_tok_s` | wall | 136.60 ± 12.39 | 101.82 ± 0.75 | **1.3366×** | [1.2490, 1.4304] | 1.2689× | 0.1853 | `faster` |
| `c4_wall_tok_s` | wall | 168.01 ± 4.38 | 152.56 ± 1.27 | **1.1009×** | [1.0702, 1.1325] | 1.0773× | 0.0650 | `faster` |

*Note on `decode_8k`:* `llmp`'s `gen_long=256` request hit the runtime's prefix cache from the immediately preceding `gen=128` request, inflating `decode_slope_tok_s`; on the un-cached `decode_tok_s` (`127 / (gen_wall_s - prefill_s)`), `llmp` is `95.18–100.43 tok/s` across all 10 arms vs `llama.cpp`'s `68.37–70.97 tok/s` (~`1.42×` faster).

---

## 2. `gemma-4-31b-it-exl3-2.00bpw` vs `ExLlamaV3 v1.6.6` — `NOT_QUALIFIED` (`8/9 faster`, `1 unresolved`, `n=4`)

- **Job:** `spark-b` (`spark-56f5`), `--gpu` exclusive `t1-02aa821e-sparkb-exl3` (ticket `4510`, log `/home/pmeenan/.local/share/llmp/jobs/t1-02aa821e-sparkb-exl3/log`).
- **Artifact:** `d1d8b9d52f1b2b7cacbec2dabf9c0a7ccd874a22eb9db1d6a96af9e740b8e640`.
- **Protocol:** `n=4` interleaved ABBA blocks with `sudo -n /usr/local/sbin/llmp-drop-caches` before every arm, evaluated with `tools/parity_gate.py --equiv-bound 0.01`, `greedy_ok=true` (4/4).

| Cell | Phase | Metric | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | 1-sided 95% LB | Spread | Status |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `8k_c1_prefill` | prefill | throughput | 963.31 ± 2.59 | 390.83 ± 14.28 | **2.4661×** | [2.3220, 2.6191] | 2.3587× | 0.1963 | `faster` |
| `8k_c1_decode` | decode | throughput | 18.82 ± 0.05 | 19.03 ± 0.17 | `0.9885×` | [0.9715, 1.0059] | 0.9759× | 0.0232 | `unresolved` |
| `8k_c1_wall` | wall | latency | 15.25 ± 0.02 | 27.65 ± 0.77 | **1.8125×** | [1.7337, 1.8948] | 1.7539× | 0.1099 | `faster` |
| `1k_c1_decode` | decode | throughput | 20.45 ± 0.08 | 20.01 ± 0.01 | **1.0217×** | [1.0163, 1.0271] | 1.0177× | 0.0067 | `faster` |
| `1k_c1_wall` | wall | latency | 8.80 ± 0.02 | 12.99 ± 0.43 | **1.4757×** | [1.4016, 1.5538] | 1.4205× | 0.0951 | `faster` |
| `1k_c2_decode` | decode | throughput | 37.51 ± 0.12 | 34.47 ± 0.19 | **1.0883×** | [1.0742, 1.1025] | 1.0779× | 0.0190 | `faster` |
| `1k_c2_wall` | wall | latency | 10.56 ± 0.02 | 15.90 ± 0.39 | **1.5045×** | [1.4436, 1.5681] | 1.4592× | 0.0868 | `faster` |
| `1k_c4_decode` | decode | throughput | 64.78 ± 0.21 | 59.01 ± 0.09 | **1.0978×** | [1.0917, 1.1038] | 1.0933× | 0.0077 | `faster` |
| `1k_c4_wall` | wall | latency | 13.63 ± 0.02 | 15.56 ± 0.07 | **1.1413×** | [1.1317, 1.1509] | 1.1342× | 0.0137 | `faster` |

`8k_c1_decode` moved from `0.9871× slower` (`track1-g4-exl3-sweep3`) to `0.9885×` `[0.9715, 1.0059]` `unresolved` (1-sided 95% LB `0.9759× < 0.9900×`; block ratios `[0.9868, 0.9813, 1.0044, 0.9818]`).

---

## 3. `gemma-4-12b-it-q4_k_m` vs `llama.cpp v1.0.0` — `NOT_QUALIFIED (early_stop_block1)`

- **Job:** `spark` (`spark-c4e2`), `--gpu` exclusive `t1-02aa821e-spark` (ticket `4622`, log `/home/pmeenan/.local/share/llmp/jobs/t1-02aa821e-spark/log`).
- **Artifact:** `af98d2ebd4fbec8ba1bf89c206cd183891554a54f5861a998ba50d96acc06aea` (`6.63 GiB`).
- **Controls:** `mode=dual`, `split_phases=true`, `cache_n_violations=0`, diagnostic `greedy_ok=false` (`batch_b1_llmp_1 c4`, `batch_b1_llmp_4 c2/c4`).
- **Result:** Speed phase (`4/4` blocks) `prefill_8k` `1.1190×` `[1.1073, 1.1309]` `faster`, `decode_8k` `2.9559×` `[2.8008, 3.1196]` `faster`. Batch phase early-stopped after Block 1: `c1_decode` `1.5727×`, `c2_decode` `1.5138×`, `c4_decode` `0.9263×` (`76.10` vs `82.15 tok/s` `< 0.9600×` fail-fast), `c4_wall_tok_s` `1.0177×`. Needs Track 2 C4 decode diagnosis (`Q4_K` 4-row path on Gemma 4 12B).
