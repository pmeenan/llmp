<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# EXL3 Prefill F16-Intermediate GLU Quality Gate (D-126)

Date: 2026-12-04
Host: `spark` (NVIDIA GB10, `sm_121a`, 48 SMs, CUDA 13.0, NVIDIA 580.178.04)
Scope: `NumericalChange::kF16ProductResult` (`product.f16_result`) on `ffn.glu` (`gate`, `up`) for `Encoding::kExl3Trellis` at prefill row counts (`rows_per_owner <= 4096`, `owners <= 4`, `generalize_scope = true`).

## Method

Compared candidate `llmp-runtime` (`f16_trellis_glu` enabled for prefill rows `> 16`, so EXL3 `ReconGemm` writes `gate` and `up` in `F16` directly into `GeGluToF16Vec8Kernel` / `SwiGluToF16Vec8Kernel`, matching ExLlamaV3's native F16 gate/up -> GLU -> F16 down path) against baseline `627f69ce` (`gate` and `up` written in `F32` during prefill).

- Configuration: `context = 4096`, `prefill_chunk = 2048`, `max_slots = 1`, `kv_cache_encoding = "f16"`, `temperature = 0`.
- Prompt scoring: `/v1/completions` with `echo = true`, `logprobs = 1`, `prompt_logprobs = 1`, `return_tokens_as_token_ids = true` over a multi-paragraph technical prompt (`> 2100` tokens, exercising a full `2048`-token prefill chunk).
- Greedy continuation: 64-token greedy rollout (`max_tokens = 64`, `temperature = 0`, `ignore_eos = true`) from the same prompt.
- Job: `w30a-exl3-qgate3` (`spark-job --gpu-functional --mem 24G`).

## Results

| Model | Artifact ID | Scored Prefill Tokens (`chunk=2048`) | Mean `|ΔNLL|` | P95 `|ΔNLL|` | Max `|ΔNLL|` | Base PPL | Cand PPL | ΔPPL | Prefill Argmax Match | Greedy 64-tok Exact Match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma-4-31b-it-exl3-4.00bpw` | `1ec9e596c117d621` | 2162 | `0.039101` | `0.146334` | `22.209907` (pos 372: base `22.3974`, cand `0.1875`) | `9.789252` | `9.749450` | `-0.039802` (`-0.4066%`) | `2148 / 2162` (`99.352%`) | **True** (`first_diff=None`) |
| `qwen3.8-27b-exl3-4.0bpw` | `132ed6a07837672c` | 2202 | `0.027075` | `0.106872` | `4.605153` (pos 2157: base `11.8440`, cand `7.2388`) | `188.500983` | `188.356649` | `-0.144335` (`-0.0766%`) | `2190 / 2202` (`99.455%`) | **True** (`first_diff=None`) |

## Matched ABBA Speedup (`w30a-abba-v3`, `A1 -> B1 -> B2 -> A2`, `--gpu`)

- `gemma-4-31b-it-exl3-4.00bpw`: prefill `876.08 -> 913.00 tok/s` (`1.0421x`, `+4.21%`), decode `13.86 -> 13.93 tok/s` (`1.0047x`), 64-tok greedy exact match: **True**.
- `qwen3.8-27b-exl3-4.0bpw`: prefill `1092.49 -> 1159.12 tok/s` (`1.0610x`, `+6.10%`), decode `16.08 -> 16.90 tok/s` (`1.0509x`), 64-tok greedy exact match: **True**.

## Verdict

PASS — Both GeGLU (`gemma-4-31b-it-exl3-4.00bpw`) and SwiGLU (`qwen3.8-27b-exl3-4.0bpw`) EXL3 prefill paths achieve `> 99.35%` per-position argmax agreement, negative (improved) PPL delta (`-0.41%` and `-0.08%`), and `100%` 64-token greedy continuation match at `prefill_chunk = 2048`. Qualified for `rows_per_owner = 4096` on GB10 (`sm_121`).
