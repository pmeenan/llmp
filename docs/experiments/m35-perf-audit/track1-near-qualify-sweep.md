<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Near-Qualify D-142 Sweep (`6dc2dc93`)

**Date:** 2026-11-26  
**Host:** `spark-b` (`spark-56f5`, NVIDIA DGX Spark GB10, `sm_121`)  
**Candidate:** `llmp-runtime` (`cross` build on `main` `6dc2dc93`, binary SHA-256 `9fd304c39e02417545e8b816a549eb4de575513bfdd105abf5fe6fcae8c3e68f`)  
**References:**
- `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`, `-np 1` for `speed` when split, `-np 4` for `batch`)
- `ExLlamaV3 v1.6.6` (`llmp-exl3-reference:20261103@sha256:31246ea7c9a84dde43af18e58864c1a560a68baf25f8f4ef6acde6d1c9e2345a`, `Cache(max_num_tokens=40960)`, `max_batch_size=1` at 8K, `max_batch_size=4` at 1K)

## Jobs & Provenance

| Model | `spark-job` ID | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | `parity_gate.py` Verdict | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| `kimi-linear-48b-a3b-instruct-q8_0` | `track1-near-qualify-2` | `/home/pmeenan/.local/share/llmp/jobs/track1-near-qualify-2/log` | `5/5` | **`true`** | `0` | **`8 / 0 / 0`** | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `gemma-4-31b-it-exl3-4.00bpw` | `track1-near-qualify-3` | `/home/pmeenan/.local/share/llmp/jobs/track1-near-qualify-3/log` | `7/7` | **`true`** | n/a | **`9 / 0 / 0`** | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `gemma-4-31b-it-exl3-3.00bpw` | `track1-near-qualify-3` | `/home/pmeenan/.local/share/llmp/jobs/track1-near-qualify-3/log` | `6/7` | **`true`** | n/a | **`9 / 0 / 0`** | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |

- Note on `gemma-4-31b-it-exl3-3.00bpw`: `track1-near-qualify-3` completed 6 full interleaved ABBA blocks (`b0..b5`) and `A(nat)` of `b6` before hitting the `--timeout 7200` wall limit during `B(ref)` of `b6`. All 6 completed blocks (`n=6`, 3 `A->B` + 3 `B->A`) pass `tools/parity_gate.py` with `9/9 faster` and `greedy_ok=true`.

---

## 1. `kimi-linear-48b-a3b-instruct-q8_0` — **`QUALIFIED`** (`8/8 faster`, `n=5`)

- **Protocol:** `tools/fast_abba.py --mode swap --split-phases auto --blocks 5 --context 16384 --batch-context 4096 --slots 4 --ref-context 36864 --ref-batch-context 6144 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0`
- **Artifact:** `57050f35628147d13448707926b6eda13df9b039018cb2dc4cb75bb8dd63ac07`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF@228dbe476e5a02091624a19068f4c962caa8a1c5/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0/moonshotai_Kimi-Linear-48B-A3B-Instruct-Q8_0-00001-of-00002.gguf`
- **Controls:** `greedy_ok=true`, `cache_n_violations=0`

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 2673.23 ± 6.33 | 1279.99 ± 7.20 | **2.0885×** | [2.0750, 2.1021] | 0.0277 | `faster` |
| `decode_8k` | decode | 58.44 ± 0.36 | 54.42 ± 1.46 | **1.0741×** | [1.0636, 1.0847] | 0.0237 | `faster` |
| `c1_decode` | decode | 57.85 ± 0.19 | 54.37 ± 0.90 | **1.0642×** | [1.0522, 1.0762] | 0.0245 | `faster` |
| `c2_decode` | decode | 76.75 ± 0.24 | 69.53 ± 0.94 | **1.1039×** | [1.0953, 1.1125] | 0.0173 | `faster` |
| `c4_decode` | decode | 91.64 ± 0.21 | 85.54 ± 1.19 | **1.0713×** | [1.0566, 1.0862] | 0.0331 | `faster` |
| `c1_wall_tok_s` | wall | 46.28 ± 0.11 | 40.44 ± 0.50 | **1.1445×** | [1.1352, 1.1540] | 0.0204 | `faster` |
| `c2_wall_tok_s` | wall | 58.10 ± 0.16 | 48.22 ± 0.47 | **1.2048×** | [1.1982, 1.2114] | 0.0113 | `faster` |
| `c4_wall_tok_s` | wall | 66.17 ± 0.11 | 55.39 ± 0.53 | **1.1948×** | [1.1835, 1.2062] | 0.0237 | `faster` |

---

## 2. `gemma-4-31b-it-exl3-4.00bpw` — **`QUALIFIED`** (`9/9 faster`, `n=7`)

- **Protocol:** `8k_c1` (`depth=8192`, `gen=128`, `context=12288` native / `Cache(40960)` ref, 1 warmup + 1 measured) and `1k_c1/c2/c4` (`prompt=1024`, `gen=128`, `slots=4`, `context=8192` native / `max_batch_size=4` ref), `g431.i32`, `llmp-drop-caches` before every arm.
- **Artifact:** `1ec9e596c117d62129a7cf6189221adfa19d3a868d57845d0f8a4f8a84dd244b`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-31b-it-exl3@13e18523c7f3114b020544e4e5639e56c71d0c3a`
- **Controls:** `greedy_ok=true` (7/7)

| Cell | Phase | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | 950.19 ± 2.95 | 384.69 ± 16.61 | **2.4720×** | [2.3767, 2.5711] | 0.2681 | `faster` |
| `8k_c1_decode` (tok/s) | decode | 12.39 ± 0.02 | 12.30 ± 0.07 | **1.0073×** | [1.0014, 1.0133] | 0.0188 | `faster` |
| `8k_c1_wall` (s) | wall | 18.87 ± 0.02 | 31.65 ± 0.92 | **1.6768×** | [1.6320, 1.7228] | 0.1304 | `faster` |
| `1k_c1_decode` (tok/s) | decode | 13.08 ± 0.02 | 12.71 ± 0.07 | **1.0290×** | [1.0226, 1.0354] | 0.0204 | `faster` |
| `1k_c1_wall` (s) | wall | 12.42 ± 0.02 | 16.46 ± 0.26 | **1.3252×** | [1.3051, 1.3455] | 0.0655 | `faster` |
| `1k_c2_decode` (tok/s) | decode | 24.72 ± 0.03 | 23.86 ± 0.12 | **1.0361×** | [1.0306, 1.0416] | 0.0178 | `faster` |
| `1k_c2_wall` (s) | wall | 14.21 ± 0.01 | 24.07 ± 0.41 | **1.6934×** | [1.6665, 1.7208] | 0.0704 | `faster` |
| `1k_c4_decode` (tok/s) | decode | 44.63 ± 0.04 | 44.04 ± 0.28 | **1.0133×** | [1.0079, 1.0188] | 0.0150 | `faster` |
| `1k_c4_wall` (s) | wall | 17.29 ± 0.01 | 18.77 ± 0.08 | **1.0854×** | [1.0812, 1.0897] | 0.0127 | `faster` |

---

## 3. `gemma-4-31b-it-exl3-3.00bpw` — **`QUALIFIED`** (`9/9 faster`, `n=6`)

- **Protocol:** Same as `4.00bpw`; `n=6` completed interleaved ABBA blocks (`b0..b5`, 3 `A->B` + 3 `B->A`).
- **Artifact:** `bd9085cb31aa5f2638eb346ca5e1c7ddaa38f80bb6d47fe6ba0a101eaaca574e`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/turboderp/gemma-4-31b-it-exl3@5b4652179c3b1ffc88d108e9181151f94f0bbb46`
- **Controls:** `greedy_ok=true` (6/6)

| Cell | Phase | `llmp` mean ± std | `ExLlamaV3 v1.6.6` mean ± std | Ratio | 95% CI | Spread | Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `8k_c1_prefill` (tok/s) | prefill | 954.84 ± 3.25 | 381.75 ± 21.13 | **2.5045×** | [2.3556, 2.6629] | 0.4032 | `faster` |
| `8k_c1_decode` (tok/s) | decode | 15.03 ± 0.03 | 12.93 ± 0.01 | **1.1624×** | [1.1591, 1.1657] | 0.0081 | `faster` |
| `8k_c1_wall` (s) | wall | 17.03 ± 0.02 | 31.34 ± 1.26 | **1.8392×** | [1.7634, 1.9182] | 0.2017 | `faster` |
| `1k_c1_decode` (tok/s) | decode | 16.05 ± 0.01 | 13.39 ± 0.01 | **1.1990×** | [1.1971, 1.2008] | 0.0043 | `faster` |
| `1k_c1_wall` (s) | wall | 10.56 ± 0.01 | 15.93 ± 0.25 | **1.5080×** | [1.4829, 1.5335] | 0.0636 | `faster` |
| `1k_c2_decode` (tok/s) | decode | 29.82 ± 0.05 | 25.93 ± 0.24 | **1.1502×** | [1.1390, 1.1615] | 0.0289 | `faster` |
| `1k_c2_wall` (s) | wall | 12.38 ± 0.02 | 23.08 ± 0.35 | **1.8635×** | [1.8338, 1.8936] | 0.0804 | `faster` |
| `1k_c4_decode` (tok/s) | decode | 52.88 ± 0.08 | 52.38 ± 0.41 | **1.0096×** | [1.0009, 1.0183] | 0.0218 | `faster` |
| `1k_c4_wall` (s) | wall | 15.45 ± 0.02 | 16.88 ± 0.11 | **1.0929×** | [1.0856, 1.1003] | 0.0159 | `faster` |
