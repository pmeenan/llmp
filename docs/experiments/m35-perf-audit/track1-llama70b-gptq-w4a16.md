<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 1: Llama 3.3 70B `kAffine` Act-Order Siblings (`llama-3.3-70b-instruct-gptq` & `llama-3.3-70b-instruct-w4a16`) D-142 Re-Qualification

Date: 2026-11-25  
Host: `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121a`)  
Candidate: workstation `cross` build of `llmp-runtime` at `706879cb` (includes `b74daf8c`, `b4ac6cda`, and `706879cb`)  
Job: `track1-llama70b-qualify-6` (`--gpu --timeout 14400`, log `/home/pmeenan/.local/share/llmp/jobs/track1-llama70b-qualify-6/log`)

## Summary

Re-tested the two act-order (`Layout::kPermutedSplit`) Llama 3.3 70B `Encoding::kAffine` siblings against `vLLM 0.1.dev20073+g8e685d198` (`vllm/vllm-openai:qwen38-flash-next`, `fc120ece0a38`, per [RE-072](../../rough-edges.md#re-072-vllm-refuses-act-order-gptq-and-compressed-tensors-checkpoints-since-54809--2026-11-13-status-worked-around-slice-f11) — `llmp-vllm-reference:20261103` (`vLLM v0.33.0`) exits at load on `desc_act: true` GPTQ and `actorder: group` compressed-tensors checkpoints).

Both models passed correctness and coverage controls (`greedy_ok=true`, `cache_n_violations=0`) and beat vLLM on `prefill_8k` (`1.0896×` GPTQ, `1.0978×` W4A16), but **triggered `--fail-fast 0.96` on Block 1** in `c1_decode` (`0.9508×` / `0.9506×`) and `c4_decode` (`0.9586×` / `0.9577×`):

- `llama-3.3-70b-instruct-gptq`: **`NOT_QUALIFIED (early_stop_block1)`** (`parity_gate.py`: `NOT_QUALIFIED`) → remains `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.
- `llama-3.3-70b-instruct-w4a16`: **`NOT_QUALIFIED (early_stop_block1)`** (`parity_gate.py`: `NOT_QUALIFIED`) → remains `PerformanceStatus::kSlower` in `src/runtime/approvals.cc`.

Unlike `llama-3.3-70b-instruct-awq` (`Layout::kSplit`, `c1_decode` `5.92 tok/s`, `c4_decode` `22.55 tok/s`), GPTQ and W4A16 dispatch `affine.permuted_split` (input gather + permuted decode), running `5.56 tok/s` at C1 and `21.49–21.52 tok/s` at C4.

---

## Protocol

- **Command:** `tools/fast_abba.py --mode swap --blocks 3 --repeats 1 --gen 128 --gen-long 256 --fail-fast 0.96 --slots 4 --cells 1,2,4 --prompt 1024 --depths 8192 --context 16384 --vllm-gpu-util 0.65`
- **Page cache drop:** `sudo -n /usr/local/sbin/llmp-drop-caches` before every arm (`fast_abba.py` default) and before job start (`spark-job --gpu`).
- **IDs:** `corpus-1facc957.md` (`m3-reference-corpus.txt`) tokenized with `Llama-3.3-70B-Instruct-GPTQ` (`add_special_tokens=False`, `195,849` int32 IDs, SHA-256 `5b0d73759aec2625dc04d18a23cea766e18ef1b244d6a20b65e2ca4744eb00d0`).

---

## 1. `llama-3.3-70b-instruct-gptq`

- **Artifact:** `b1e4f09504a944d6ce496b5d932ecee2500ba63b401253c7bed2fde07b7e6c07` (`37.08 GiB`)
- **Reference:** `vLLM 0.1.dev20073` (`vllm/vllm-openai:qwen38-flash-next`, `fc120ece0a38`) on `/mnt/llm/checkpoints/hf/shuyuej/Llama-3.3-70B-Instruct-GPTQ@3a7f7f7d46e362291821aaefb0a38b632f1190a8`
- **Controls:** `blocks=1/3` (`early_stopped=true`), `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reasons:** `c1_decode Block 1 ratio 0.9508x < fail_fast 0.9600x`; `c4_decode Block 1 ratio 0.9586x < fail_fast 0.9600x`
- **Verdict:** **`NOT_QUALIFIED (early_stop_block1)`** (`gate_verdict`: `NOT_QUALIFIED`; all cells `unresolved` because only 1 paired block completed)

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM 0.1.dev20073` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 415.10 ± 10.24 | 380.91 ± 0.61 | **1.0896×** | - (1 block) | 0.0000 | `unresolved` |
| `decode_8k` | decode | 5.35 ± 0.06 | 5.52 ± 0.01 | **0.9690×** | - (1 block) | 0.0000 | `unresolved` |
| `c1_decode` | decode | 5.56 ± 0.00 | 5.85 ± 0.00 | **0.9508×** | - (1 block) | 0.0000 | `unresolved` |
| `c2_decode` | decode | 11.08 ± 0.01 | 11.53 ± 0.00 | **0.9607×** | - (1 block) | 0.0000 | `unresolved` |
| `c4_decode` | decode | 21.49 ± 0.02 | 22.42 ± 0.02 | **0.9586×** | - (1 block) | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 4.96 ± 0.00 | 5.27 ± 0.00 | **0.9418×** | - (1 block) | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 8.90 ± 0.00 | 9.42 ± 0.00 | **0.9451×** | - (1 block) | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 14.52 ± 0.01 | 15.54 ± 0.02 | **0.9340×** | - (1 block) | 0.0000 | `unresolved` |

---

## 2. `llama-3.3-70b-instruct-w4a16`

- **Artifact:** `3b4e4a8a8df0eb7022053ef0a87d2cd371243853b69b143defab17a31f0f54f0` (`37.08 GiB`)
- **Reference:** `vLLM 0.1.dev20073` (`vllm/vllm-openai:qwen38-flash-next`, `fc120ece0a38`) on `/mnt/llm/checkpoints/hf/RedHatAI/Llama-3.3-70B-Instruct-quantized.w4a16@da23851b92f5ea8023d6c70f790feb8e05269812`
- **Controls:** `blocks=1/3` (`early_stopped=true`), `greedy_ok=true`, `cache_n_violations=0`
- **Early-stop reasons:** `c1_decode Block 1 ratio 0.9506x < fail_fast 0.9600x`; `c4_decode Block 1 ratio 0.9577x < fail_fast 0.9600x`
- **Verdict:** **`NOT_QUALIFIED (early_stop_block1)`** (`gate_verdict`: `NOT_QUALIFIED`; all cells `unresolved` because only 1 paired block completed)

| Cell | Phase | `llmp` mean ± std (tok/s) | `vLLM 0.1.dev20073` mean ± std (tok/s) | Ratio (`llmp/ref`) | 95% CI | Spread | `parity_gate.py` Status |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `prefill_8k` | prefill | 421.23 ± 1.19 | 383.69 ± 0.73 | **1.0978×** | - (1 block) | 0.0000 | `unresolved` |
| `decode_8k` | decode | 5.31 ± 0.00 | 5.51 ± 0.03 | **0.9641×** | - (1 block) | 0.0000 | `unresolved` |
| `c1_decode` | decode | 5.56 ± 0.00 | 5.85 ± 0.00 | **0.9506×** | - (1 block) | 0.0000 | `unresolved` |
| `c2_decode` | decode | 11.06 ± 0.00 | 11.51 ± 0.05 | **0.9611×** | - (1 block) | 0.0000 | `unresolved` |
| `c4_decode` | decode | 21.52 ± 0.02 | 22.47 ± 0.01 | **0.9577×** | - (1 block) | 0.0000 | `unresolved` |
| `c1_wall_tok_s` | wall | 4.96 ± 0.01 | 5.27 ± 0.00 | **0.9412×** | - (1 block) | 0.0000 | `unresolved` |
| `c2_wall_tok_s` | wall | 8.89 ± 0.01 | 9.42 ± 0.04 | **0.9443×** | - (1 block) | 0.0000 | `unresolved` |
| `c4_wall_tok_s` | wall | 14.50 ± 0.03 | 15.61 ± 0.00 | **0.9293×** | - (1 block) | 0.0000 | `unresolved` |
