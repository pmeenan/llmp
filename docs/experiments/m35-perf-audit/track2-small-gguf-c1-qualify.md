<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 Small Dense GGUF C1/8K Decode: `Q8BlockRowKernel` & 5-Block D-142 Qualification

Date: 2026-11-25  
Host: `spark` (`spark-c4e2`), `--gpu` exclusive job `track2-q8c1-qual` (ticket `4518`, `--owner q8c1-qual`, `--timeout 3600`, start `06:44:46`, end `07:32:50`, `rc 0`)  
Log path: `/home/pmeenan/.local/share/llmp/jobs/track2-q8c1-qual/log`  
Candidate: `llmp-runtime` (workstation `cross` build on `c0a76da8` + `Q8BlockRowKernel` in `src/kernels/decode/decode_q8_0.cu`)  
Reference: `llama.cpp v1.0.0` (`ghcr.io/ggml-org/llama.cpp@sha256:e3e22a380bb7f30b32c0b4cabff9a4980840fb2d73ad36da3b34478fed4128a2`, `-ngl 999 -fa on -ctk f16 -ctv f16`)

## Root Cause (`nsys` + `llmp_vecq_bench`)

1. **`nsys` profiling (`q8c1-nsys1` on `spark`):**
   - `phi35-mini-instruct-q8_0` (`C1`, 1024 prompt + 128 decode): **82.0%** of total GPU time (`2.284 s` / `2.78 s`) was in `VectorKernel<Q8_0Blocks, 1, Q8VectorPdlSchedule, ...>` achieving only `215–225 GB/s` on GB10 (LPDDR5X peak 273 GB/s).
   - `gemma-4-e4b-it-q8_0` (`8K`, 8192 prompt + 64 decode): **48%** of decode time (`769.8 ms`) was in `VectorKernel<Q8_0Blocks, 1>` (`211.8 GB/s` on `down_proj`, `224.5 GB/s` on `lm_head`).
2. **Isolated kernel microbenchmark (`llmp_vecq_bench --i16`, `q8c1-micro-base` vs `q8c1-micro-opt3` on `spark`):**
   - Baseline `VectorKernel<Q8_0Blocks>` used 1 warp per output row (8 warps/block across 8 rows -> wave tails at `N=2560..4096`), quarter-rate `I2F` int8→float conversions (16 per segment), 16 per-element `d * q` multiplies, 6 scalar loads per 16B segment, and no in-loop L2 prefetch — running 3–8% slower than `UpstreamMmvq` (`llama.cpp`).
   - Shared replacement **`Q8BlockRowKernel<Cols, Pdl>`** (`src/kernels/decode/decode_q8_0.cu`, zero per-model branches, 100% F32 activations, bit-exact row-invariant across `rows = 1..16`):
     - 1 block (4 warps = 128 threads) per output row, 4 threads per `block_q8_0` → 32 contiguous blocks (`1,088 B`) per coalesced burst and zero wave tails.
     - Full-rate `PRMT` + `FADD` magic-bias (`0x4B000000U`, `8388736.0f`) int8→F32 decode eliminating quarter-rate `I2F`.
     - Factored per-block scale (`fmaf(cur_d, s, acc[t])` once per 8 elements instead of 8 `FMUL`s).
     - Double-buffered packed `uint2`, predicated tail load (`LoadQ8HalfBlock`), PDL, and GB10 (`__CUDA_ARCH__ == 1210`) in-loop `prefetch.global.L2`.
   - Microbenchmark result (`2560x10240`, `q8c1-micro-opt3` vs `q8c1-micro-base`):
     - `cols=1`: `124.24 us -> 118.58 us` (**+4.8%**, `1.019×` faster than `UpstreamMmvq` `120.80 us`)
     - `cols=2`: `124.74 us -> 119.68 us` (**+4.2%**, `1.031×` faster than `UpstreamMmvq` `123.41 us`)
     - `cols=3`: `129.88 us -> 120.10 us` (**+8.1%**, `1.066×` faster than `UpstreamMmvq` `128.08 us`)
     - `cols=4`: `131.35 us -> 122.74 us` (**+7.0%**, `1.014×` faster than `UpstreamMmvq` `124.47 us`)

## Protocol & Controls (D-142)

- **Runner:** `tools/fast_abba.py --mode dual --split-phases auto --blocks 5 --repeats 1 --gen 128 --gen-long 256 --slots 4 --fail-fast 0.96`. Page cache dropped before the job by `spark-job --gpu` (`Cached 2.9G -> 0.2G`).
- **Prompts & lengths:** Exact GGUF token IDs (`llama-tokenize --ids --no-bos --no-parse-special --no-escape` on `m3-reference-corpus.txt`, 16,384 IDs per model), `depth=8192` (`7936` for `gemma-2-2b-it-q8_0`, `max_context=8192`), `prompt=1024`, `gen=128`, `gen-long=256`, `cells=1,2,4`.
- **Controls:** `cache_n_violations = 0` and `greedy_ok = true` on all 4 models across all 5 blocks.

## Summary Verdict

| Model | `spark-job` ID (Host, Status) | Log Path | `blocks` | `greedy_ok` | `cache_n_violations` | `faster` / `slower` / `unresolved` | Blocking Cells (D-142) | D-142 Qualification | `approvals.cc` |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- | --- | --- |
| `phi35-mini-instruct-q8_0` | `track2-q8c1-qual` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track2-q8c1-qual/log` | `5/5` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kSlower` → **`kQualified`** |
| `gemma-4-e4b-it-q8_0` | `track2-q8c1-qual` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track2-q8c1-qual/log` | `5/5` | **`true`** | `0` | **`8 / 0 / 0`** | none | **`QUALIFIED`** | `kUnresolved` → **`kQualified`** |
| `gemma-2-2b-it-q8_0` | `track2-q8c1-qual` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track2-q8c1-qual/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `decode_7936` (`1.0365×` `[0.9992, 1.0751]`, `unresolved`) | **`NOT_QUALIFIED`** | `kUnresolved` |
| `gemma-3-4b-it-qat-q4_0` | `track2-q8c1-qual` (`spark`, `rc 0`) | `/home/pmeenan/.local/share/llmp/jobs/track2-q8c1-qual/log` | `5/5` | **`true`** | `0` | `7 / 0 / 1` | `c4_decode` (`1.0160×` `[0.9776, 1.0560]`, `unresolved`) | **`NOT_QUALIFIED`** | `kUnresolved` |

---

## 1. `phi35-mini-instruct-q8_0` — **`QUALIFIED`** (`8/8 faster`)

- **Artifact:** `4f47e455caf572075471729934375caf9b187b153440a280ca4fc78fa7f14665`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3/Phi-3.5-mini-instruct-Q8_0.gguf` (`3.78 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 4808.83 ± 25.77 | 3517.24 ± 212.71 | **1.3697×** | [1.2875, 1.4571] | 0.1607 | `faster` |
| `decode_8k` | decode | 31.50 ± 0.08 | 29.55 ± 0.05 | **1.0662×** | [1.0628, 1.0696] | 0.0065 | `faster` |
| `c1_decode` | decode | 52.89 ± 0.07 | 49.25 ± 0.64 | **1.0741×** | [1.0629, 1.0855] | 0.0256 | `faster` |
| `c2_decode` | decode | 94.74 ± 0.28 | 86.35 ± 0.60 | **1.0971×** | [1.0915, 1.1028] | 0.0120 | `faster` |
| `c4_decode` | decode | 151.04 ± 0.38 | 138.58 ± 1.54 | **1.0900×** | [1.0787, 1.1014] | 0.0252 | `faster` |
| `c1_wall_tok_s` | wall | 49.17 ± 0.07 | 46.50 ± 0.34 | **1.0575×** | [1.0516, 1.0634] | 0.0113 | `faster` |
| `c2_wall_tok_s` | wall | 83.12 ± 0.22 | 78.29 ± 0.50 | **1.0617×** | [1.0561, 1.0673] | 0.0119 | `faster` |
| `c4_wall_tok_s` | wall | 123.24 ± 0.21 | 118.45 ± 0.71 | **1.0405×** | [1.0350, 1.0459] | 0.0103 | `faster` |

---

## 2. `gemma-4-e4b-it-q8_0` — **`QUALIFIED`** (`8/8 faster`)

- **Artifact:** `84a194338fa50cb3d592a585007368b2fd1df50b37f7783269f8bd040e78c327`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3/gemma-4-E4B-it-Q8_0.gguf` (`7.63 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 8091.32 ± 31.31 | 7846.15 ± 48.60 | **1.0313×** | [1.0225, 1.0401] | 0.0172 | `faster` |
| `decode_8k` | decode | 40.22 ± 0.16 | 38.88 ± 0.60 | **1.0345×** | [1.0169, 1.0525] | 0.0393 | `faster` |
| `c1_decode` | decode | 41.67 ± 0.03 | 40.11 ± 0.53 | **1.0392×** | [1.0233, 1.0553] | 0.0272 | `faster` |
| `c2_decode` | decode | 82.93 ± 0.08 | 75.66 ± 1.14 | **1.0961×** | [1.0815, 1.1109] | 0.0304 | `faster` |
| `c4_decode` | decode | 151.86 ± 1.36 | 131.34 ± 2.55 | **1.1564×** | [1.1480, 1.1648] | 0.0177 | `faster` |
| `c1_wall_tok_s` | wall | 39.80 ± 0.02 | 37.62 ± 0.47 | **1.0580×** | [1.0426, 1.0737] | 0.0260 | `faster` |
| `c2_wall_tok_s` | wall | 75.52 ± 0.33 | 67.29 ± 0.94 | **1.1224×** | [1.1078, 1.1371] | 0.0281 | `faster` |
| `c4_wall_tok_s` | wall | 130.23 ± 0.24 | 107.89 ± 1.19 | **1.2071×** | [1.1998, 1.2144] | 0.0164 | `faster` |

---

## 3. `gemma-2-2b-it-q8_0` — **`NOT_QUALIFIED`** (`7/8 faster`, `decode_7936` `unresolved`)

- **Artifact:** `d80f1ad808b10fd3a55009352832fce22752b91956cccbab1c1070ec59d6481a`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/bartowski/gemma-2-2b-it-GGUF@855f67caed130e1befc571b52bd181be2e858883/gemma-2-2b-it-Q8_0.gguf` (`2.59 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_7936` | prefill | 11037.74 ± 162.63 | 8362.90 ± 225.59 | **1.3202×** | [1.2832, 1.3582] | 0.0765 | `faster` |
| `decode_7936` | decode | 63.01 ± 0.64 | 60.82 ± 1.91 | **1.0365×** | [0.9992, 1.0751] | 0.0639 | `unresolved` |
| `c1_decode` | decode | 75.46 ± 0.11 | 67.54 ± 0.86 | **1.1174×** | [1.1017, 1.1334] | 0.0305 | `faster` |
| `c2_decode` | decode | 148.32 ± 0.47 | 116.40 ± 1.47 | **1.2744×** | [1.2615, 1.2873] | 0.0220 | `faster` |
| `c4_decode` | decode | 242.33 ± 11.24 | 186.55 ± 8.02 | **1.2989×** | [1.2125, 1.3913] | 0.1986 | `faster` |
| `c1_wall_tok_s` | wall | 71.94 ± 0.05 | 63.60 ± 0.76 | **1.1312×** | [1.1165, 1.1460] | 0.0292 | `faster` |
| `c2_wall_tok_s` | wall | 132.32 ± 0.94 | 105.32 ± 0.99 | **1.2563×** | [1.2425, 1.2704] | 0.0289 | `faster` |
| `c4_wall_tok_s` | wall | 205.67 ± 9.90 | 157.45 ± 6.80 | **1.3061×** | [1.2135, 1.4057] | 0.2130 | `faster` |

---

## 4. `gemma-3-4b-it-qat-q4_0` — **`NOT_QUALIFIED`** (`7/8 faster`, `c4_decode` `unresolved`)

- **Artifact:** `c159ad66b16edfe5acbe73eb1129656373824ce34ff5ffc2b5f7c9d8681efa25`
- **Checkpoint:** `/mnt/llm/checkpoints/hf/ggml-org/gemma-3-4b-it-qat-GGUF@bbcac0d065076c47042838c0675c602411b0dd4c/gemma-3-4b-it-qat-Q4_0.gguf` (`2.35 GiB`)

| Cell | Phase | `llmp` mean ± std (tok/s) | `llama.cpp v1.0.0` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 6694.55 ± 12.61 | 6408.61 ± 59.40 | **1.0447×** | [1.0362, 1.0532] | 0.0161 | `faster` |
| `decode_8k` | decode | 193.38 ± 6.99 | 72.03 ± 1.13 | **2.6834×** | [2.6483, 2.7191] | 0.0724 | `faster` |
| `c1_decode` | decode | 90.61 ± 1.00 | 72.02 ± 1.74 | **1.2584×** | [1.2282, 1.2894] | 0.0549 | `faster` |
| `c2_decode` | decode | 152.96 ± 4.51 | 123.58 ± 3.72 | **1.2378×** | [1.2094, 1.2668] | 0.0565 | `faster` |
| `c4_decode` | decode | 206.86 ± 9.76 | 203.42 ± 3.81 | **1.0160×** | [0.9776, 1.0560] | 0.0843 | `unresolved` |
| `c1_wall_tok_s` | wall | 81.96 ± 0.82 | 64.88 ± 1.50 | **1.2635×** | [1.2335, 1.2942] | 0.0566 | `faster` |
| `c2_wall_tok_s` | wall | 128.22 ± 3.54 | 104.49 ± 2.39 | **1.2270×** | [1.2045, 1.2499] | 0.0425 | `faster` |
| `c4_wall_tok_s` | wall | 166.19 ± 6.53 | 155.84 ± 2.27 | **1.0658×** | [1.0324, 1.1002] | 0.0714 | `faster` |
